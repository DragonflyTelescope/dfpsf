import numpy as np
import pytest

from dfpsf.benchmark import DEMOS, Benchmark, BenchmarkConfig, CommonTargetHomogenization, CrossConvolutionMethod, ExplicitReference, MatchContext, PhotutilsMethod, PyPHERMethod, TikhonovMethod
from dfpsf.benchmark.methods import diffusion_width, normalize_psf
from dfpsf.benchmark.metrics import encircled_energy, radial_profile, reduced_chi2, rms_residual
from dfpsf.benchmark.presets import LOADERS
from dfpsf.benchmark.synthetic import crossed_ellipticity, gaussian_psf, gaussian_to_gaussian


def test_packaged_demos_are_well_formed():
    """The demos are defined in demos.toml; the code only reads them, so the
    file itself is what needs guarding."""
    assert set(DEMOS) == {"demo1", "demo2", "demo3"}
    for name, spec in DEMOS.items():
        assert spec.loader in LOADERS
        assert [method.name for method in spec.methods(include_baselines=False)] == ["double_kernel"]
        assert {method.name for method in spec.methods()} > {"double_kernel", "photutils", "tikhonov"}
    dfpsf, cross = DEMOS["demo2"].methods()[0], DEMOS["demo2"].methods()[-2]
    assert (dfpsf.cen, dfpsf.sig_max, dfpsf.n_steps) == (9, 8.0, 10_000)
    assert cross.kernel_shape == 21


def test_profiles_and_chi2_are_well_defined():
    psf = gaussian_psf(31, 2)
    radius, profile = radial_profile(psf)
    energy_radius, energy = encircled_energy(psf)
    assert len(radius) == len(profile)
    assert energy[-1] == pytest.approx(1.0)
    assert reduced_chi2(psf, psf, np.ones_like(psf)) == 0


def test_photutils_benchmark_writes_report(tmp_path):
    case = gaussian_to_gaussian(31, 1.5, 2.5)
    reference = gaussian_psf(31, 3.5)
    run = Benchmark(case.source_psf, case.target_psf,
        [PhotutilsMethod(), CommonTargetHomogenization(PhotutilsMethod(), ExplicitReference(reference))],
        BenchmarkConfig(output_dir=tmp_path)).run()
    output = run.write_report()
    assert set(run.metrics.method) == {"photutils", "photutils_common_target"}
    assert (output / "metrics.csv").exists()
    assert (output / "figures" / "psfs.pdf").exists()


def test_common_target_benchmark_uses_reference_psf(tmp_path):
    case = gaussian_to_gaussian(31, 1.5, 2.5)
    reference = gaussian_psf(31, 3.5)
    run = Benchmark(
        case.source_psf,
        case.target_psf,
        [PhotutilsMethod()],
        BenchmarkConfig(output_dir=tmp_path),
        reference_psf=reference,
    ).run()
    output = run.write_report()
    assert run.reference_psf is not None
    assert set(run.metrics.comparison_mode) == {"common_resolution"}
    assert {"source_reference_rms", "target_reference_rms"}.issubset(run.metrics.columns)
    assert (output / "reference_psf.npy").exists()
    assert (output / "figures" / "psfs.pdf").exists()


def test_photutils_window_keeps_the_matched_psf_physical():
    """The unwindowed Fourier ratio rings hard enough to lose all the flux."""
    case = gaussian_to_gaussian(31, 1.5, 2.5)
    reference = gaussian_psf(31, 3.5)
    result = PhotutilsMethod().match(case.target_psf, reference, context=MatchContext())
    assert result.matched_source.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ringing"):
        PhotutilsMethod(window=None).match(case.target_psf, reference, context=MatchContext())


def test_tikhonov_blurs_the_narrower_psf_rather_than_sharpening():
    """The positivity constraint means the kernel can only blur, so matching a
    broad source onto a narrow target has to run in reverse."""
    source, target = gaussian_psf(31, 2.5), gaussian_psf(31, 1.5)  # source broader than target
    result = TikhonovMethod().match(source, target, context=MatchContext())
    assert result.metadata["matched_direction"] == "reverse"
    assert result.target_kernel.min() >= 0
    assert np.allclose(result.matched_source, normalize_psf(source))
    assert rms_residual(result.matched_source, result.matched_target) < rms_residual(source, target)


def test_tikhonov_matches_forward_when_the_target_is_broader():
    case = gaussian_to_gaussian(31, 1.5, 2.5)
    result = TikhonovMethod().match(case.source_psf, case.target_psf, context=MatchContext())
    assert result.metadata["matched_direction"] == "forward"
    assert result.source_kernel.min() >= 0
    assert result.source_kernel.sum() == pytest.approx(1.0)
    assert rms_residual(result.matched_source, result.matched_target) < 1e-3


def test_cross_convolution_solves_two_flux_conserving_kernels():
    case = gaussian_to_gaussian(31, 1.5, 2.5)
    result = CrossConvolutionMethod(kernel_shape=15).match(case.source_psf, case.target_psf, context=MatchContext())
    assert result.source_kernel.shape == (15, 15)
    assert result.target_kernel.shape == (15, 15)
    assert result.source_kernel.sum() == pytest.approx(1.0)
    assert result.target_kernel.sum() == pytest.approx(1.0)
    assert np.isfinite(result.matched_source).all() and np.isfinite(result.matched_target).all()
    assert rms_residual(result.matched_source, result.matched_target) < 1e-4


def test_cross_convolution_beats_one_sided_matching_on_crossed_psfs():
    """Neither crossed-elliptical PSF is a blurred version of the other, so the
    two-sided solution should reach a common plane a one-sided kernel cannot."""
    case = crossed_ellipticity(31)
    context = MatchContext()
    cross = CrossConvolutionMethod().match(case.source_psf, case.target_psf, context=context)
    photutils = PhotutilsMethod().match(case.source_psf, case.target_psf, context=context)
    assert rms_residual(cross.matched_source, cross.matched_target) < rms_residual(
        photutils.matched_source, photutils.matched_target
    )


def test_cross_convolution_penalty_keeps_kernels_compact():
    """Without the RMS-width penalty the kernels ring and diffuse, which lowers
    the difference image at the cost of the photometry the paper cares about."""
    case = crossed_ellipticity(31)
    context = MatchContext()
    penalized = CrossConvolutionMethod().match(case.source_psf, case.target_psf, context=context)
    unpenalized = CrossConvolutionMethod(lambda_value=0.0).match(case.source_psf, case.target_psf, context=context)
    assert diffusion_width(penalized.source_kernel) < 0.5 * diffusion_width(unpenalized.source_kernel)
    assert penalized.metadata["source_diffusion_width"] < 1.0
    assert penalized.metadata["target_diffusion_width"] < 1.0
    assert abs(unpenalized.source_kernel.min()) > 5 * abs(penalized.source_kernel.min())


def test_cross_convolution_runs_inside_a_benchmark(tmp_path):
    case = crossed_ellipticity(31)
    run = Benchmark(case.source_psf, case.target_psf, [PhotutilsMethod(), CrossConvolutionMethod(kernel_shape=9)],
        BenchmarkConfig(output_dir=tmp_path)).run()
    output = run.write_report()
    assert set(run.metrics.method) == {"photutils", "cross_convolution"}
    assert (output / "kernels" / "cross_convolution_target.npy").exists()
    assert (output / "figures" / "psfs.pdf").exists()


def test_pypher_matches_a_broader_gaussian():
    case = gaussian_to_gaussian(31, 1.5, 2.5)
    result = PyPHERMethod().match(case.source_psf, case.target_psf, context=MatchContext())
    assert result.matched_source.shape == case.target_psf.shape
    assert np.isfinite(result.matched_source).all()
