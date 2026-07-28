"""Convenience presets for common benchmark workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from dfpsf.create_epsf import create_epsf

from .benchmark import Benchmark, BenchmarkConfig, BenchmarkRun
from .methods import CrossConvolutionMethod, DoubleKernelMethod, LsstDeltaFunctionMethod, PhotutilsMethod, PyPHERMethod, TikhonovMethod
from .models import MatchingMethod


def _prepare_epsf(psf: np.ndarray) -> np.ndarray:
    psf = psf[1:-1, 1:-1] - psf[1:-1, 1:-1].min()
    return psf


def load_demo1_psfs(data_dir: str | Path = "demo/data") -> tuple[np.ndarray, np.ndarray]:
    """Load and prepare the real PSFs used by the demo1 notebook."""
    data_path = Path(data_dir)
    image1 = fits.getdata(data_path / "oiii_cut.fits")
    image2 = fits.getdata(data_path / "cont_cut.fits")
    psf1, _ = create_epsf(image1, maxiters=30)
    psf2, _ = create_epsf(image2, maxiters=30)
    return _prepare_epsf(np.asarray(psf1)), _prepare_epsf(np.asarray(psf2))


def _prepare_psf_model(psf: np.ndarray) -> np.ndarray:
    """Floor and background-subtract a tabulated PSF model, as demo2 does."""
    psf = np.maximum(np.asarray(psf, dtype=float), 1e-8)
    return psf - psf.min()


def _centre_crop(psf: np.ndarray, size: int) -> np.ndarray:
    """Return the central ``size x size`` region of a square PSF stamp."""
    if size % 2 == 0:
        raise ValueError("stamp_size must be odd so the PSF stays centred")
    if psf.shape[0] != psf.shape[1]:
        raise ValueError("centre cropping expects a square PSF stamp")
    if size > psf.shape[0]:
        raise ValueError(f"stamp_size {size} exceeds the {psf.shape[0]} px stamp")
    half = size // 2
    centre = psf.shape[0] // 2
    return psf[centre - half : centre + half + 1, centre - half : centre + half + 1]


#: Default demo2 stamp size.  The 87 x 87 models are mostly dead space: the
#: Dragonfly g model carries 99.9% of its flux inside r < 20 px and is zero
#: (occasionally slightly negative) beyond r ~= 32, so the outer annulus only
#: adds noise and FFT cost.  61 x 61 keeps the whole of Dragonfly's real support
#: and 96.6% of the WISE W3 flux, which is what bounds the crop -- WISE's
#: diffraction spikes and halo do fill the stamp, and they are the part the
#: encircled-energy comparison cares about.
DEMO2_STAMP_SIZE = 61


def load_demo2_psfs(
    data_dir: str | Path = "demo/data/demo2",
    stamp_size: int | None = DEMO2_STAMP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the Dragonfly g-band and WISE W3 PSF models used by the demo2 notebook.

    Unlike demo1 these are tabulated PSF models rather than images, so no ePSF
    extraction is needed; they carry diffraction spikes and elevated backgrounds
    that no Gaussian-basis method is expected to reproduce.

    Parameters
    ----------
    stamp_size:
        Odd side length of the centre crop applied to both models.  Cropping
        happens *after* the floor-and-background-subtract step so the background
        pedestal is still estimated from the full stamp; only the field of view
        changes.  Pass ``None`` to keep the native 87 x 87 stamps.
    """
    data_path = Path(data_dir)
    dragonfly = fits.getdata(data_path / "PSF-model-bullseye-dragonfly-g.fits")
    wise = fits.getdata(data_path / "wise-w3-psf-wpro-09x09-05x05-resampled.fits")
    source = _prepare_psf_model(np.asarray(dragonfly))
    target = _prepare_psf_model(np.asarray(wise))
    if stamp_size is not None:
        source, target = _centre_crop(source, stamp_size), _centre_crop(target, stamp_size)
    return source, target


#: Sigma ceiling for demo2, in pixels.  Dragonfly g has an RMS radius of 1.96 px
#: and WISE W3 one of 5.42 px, so the kernel must supply a blur of
#: sqrt(5.42^2 - 1.96^2) = 5.05 px.  dfpsf's default 2.0 px ceiling makes that
#: impossible and the fit compensates with a flat additive pedestal instead;
#: 8.0 leaves headroom above the required width.  demo1 needs no blur at all
#: (its source is the broader PSF), so it keeps the default.
DEMO2_SIG_MAX = 8.0


def paper_demo2_methods() -> list[MatchingMethod]:
    """Return the dfpsf configuration used in the demo2 notebook."""
    return [DoubleKernelMethod(n_steps=10_000, use_multimodal=True, n_components=2, cen=9,
                               sig_max=DEMO2_SIG_MAX)]


def benchmark_demo2_methods(include_baselines: bool = True) -> list[MatchingMethod]:
    """Return the demo2 paper method plus optional baseline matchers."""
    methods: list[MatchingMethod] = paper_demo2_methods()
    if include_baselines:
        methods.extend(
            [
                PhotutilsMethod(),
                PyPHERMethod(),
                LsstDeltaFunctionMethod(kernel_shape=21, lambda_value=1e-4),
                CrossConvolutionMethod(kernel_shape=21),
                TikhonovMethod(),
            ]
        )
    return methods


def demo2_benchmark(
    data_dir: str | Path = "demo/data/demo2",
    output_dir: str | Path = "results/demo2_comparison",
    seed: int = 42,
    include_baselines: bool = True,
    stamp_size: int | None = DEMO2_STAMP_SIZE,
) -> Benchmark:
    """Build the Dragonfly-vs-WISE benchmark."""
    source_psf, target_psf = load_demo2_psfs(data_dir, stamp_size=stamp_size)
    return Benchmark(
        source_psf,
        target_psf,
        methods=benchmark_demo2_methods(include_baselines=include_baselines),
        config=BenchmarkConfig(output_dir=output_dir, seed=seed),
    )


def run_demo2_comparison(
    data_dir: str | Path = "demo/data/demo2",
    output_dir: str | Path = "results/demo2_comparison",
    seed: int = 42,
    include_baselines: bool = True,
    stamp_size: int | None = DEMO2_STAMP_SIZE,
) -> BenchmarkRun:
    """Run the demo2 comparison benchmark and write its report."""
    run = demo2_benchmark(data_dir=data_dir, output_dir=output_dir, seed=seed,
                          include_baselines=include_baselines, stamp_size=stamp_size).run()
    run.write_report()
    return run


#: Sampling of the published demo3 PSF models, in arcsec/pixel.
#: The HST library is 4x supersampled relative to the 0.05"/px ACS/WFC detector;
#: the IRAC high-dynamic-range extended PRF is on 0.2 IRAC pixels.
DEMO3_HST_PSF_SCALE = 0.05 / 4
DEMO3_IRAC_PSF_SCALE = 0.24
#: Common grid for demo3.  IRAC's own sampling, so its model is used untouched
#: and only the (much finer) HST model is resampled.
DEMO3_COMMON_SCALE = DEMO3_IRAC_PSF_SCALE
#: Common stamp size in pixels; 121 px at 0.24"/px spans 29", capturing ~97.5%
#: of the IRAC curve of growth while keeping the fits tractable.
DEMO3_STAMP_SIZE = 121


def _area_rebin_matrix(n_in: int, scale_in: float, n_out: int, scale_out: float) -> np.ndarray:
    """Return the ``n_out x n_in`` matrix that area-averages one axis onto a coarser grid.

    Entry ``(j, i)`` is the length of the overlap between output cell ``j`` and
    input cell ``i``, so ``W @ row`` integrates the input over each output cell.
    Both grids are taken to be centred on the same point, which keeps a centred
    PSF centred.  Unlike an interpolating zoom this conserves flux exactly, which
    matters because the encircled-energy metric is precisely a statement about
    how flux is distributed in radius.
    """
    in_edges = (np.arange(n_in + 1) - n_in / 2) * scale_in
    out_edges = (np.arange(n_out + 1) - n_out / 2) * scale_out
    lower = np.maximum(out_edges[:-1, None], in_edges[None, :-1])
    upper = np.minimum(out_edges[1:, None], in_edges[None, 1:])
    return np.clip(upper - lower, 0.0, None)


def rebin_psf(psf: np.ndarray, scale_in: float, scale_out: float, n_out: int) -> np.ndarray:
    """Resample a centred PSF onto a coarser, concentric grid, conserving flux."""
    psf = np.asarray(psf, dtype=float)
    weights = _area_rebin_matrix(psf.shape[0], scale_in, n_out, scale_out)
    return weights @ psf @ weights.T


def load_demo3_psfs(
    data_dir: str | Path = "demo/data/demo3",
    stamp_size: int = DEMO3_STAMP_SIZE,
    hst_grid_position: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the published HST ACS/WFC F814W and Spitzer IRAC 3.6um PSF models.

    Both are instrument PSF models rather than ePSFs extracted from images, as
    in demo2, so the pair is free of the field contamination that makes an M51
    mosaic a poor place to measure a PSF.  Together they exercise the matcher
    across a 16x resolution gap between two space-based instruments.

    The HST model (Anderson's STDPSF library, 9x10 positions across the WFC
    field, 4x supersampled) is averaged over grid positions unless
    ``hst_grid_position`` selects one, then area-rebinned onto IRAC's 0.24"/px
    sampling.  It spans only 1.26" but encircles 100% of its flux within that
    radius, so the surrounding stamp is zero-padded; note this discards the
    ACS scattered-light halo, which the STDPSF library does not model.
    """
    data_path = Path(data_dir)
    hst_cube = np.asarray(fits.getdata(data_path / "STDPSF_ACSWFC_F814W_SM4.fits"), dtype=float)
    irac = np.asarray(
        fits.getdata(data_path / "IRAC.EXTPRF.5X.070704" / "IRAC.1.EXTPRF.5X.070704.fits"), dtype=float
    )

    hst = hst_cube[hst_grid_position] if hst_grid_position is not None else hst_cube.mean(axis=0)
    source = rebin_psf(np.maximum(hst, 0.0), DEMO3_HST_PSF_SCALE, DEMO3_COMMON_SCALE, stamp_size)
    target = rebin_psf(np.maximum(irac, 0.0), DEMO3_IRAC_PSF_SCALE, DEMO3_COMMON_SCALE, stamp_size)
    return source, target


#: Sigma ceiling for demo3, in pixels.  The HST model has an RMS radius of
#: 0.37 px on the common grid against IRAC's 8.84 px, so the kernel must supply
#: a blur of sqrt(8.84^2 - 0.37^2) = 8.83 px -- far above dfpsf's 2.0 px default
#: and above demo2's 8.0.  15.0 leaves headroom.
DEMO3_SIG_MAX = 15.0
#: Half-width of the Gaussian kernel grid for demo3.  A sigma of ~8.8 px needs a
#: grid several sigma across; cen=30 gives a 61 x 61 kernel, +/-3.4 sigma, which
#: truncates ~0.3% of the Gaussian (absorbed by the kernel's renormalization).
DEMO3_CEN = 30


def paper_demo3_methods() -> list[MatchingMethod]:
    """Return the dfpsf configuration used for the HST-vs-IRAC demo."""
    return [DoubleKernelMethod(n_steps=10_000, use_multimodal=True, n_components=2,
                               cen=DEMO3_CEN, sig_max=DEMO3_SIG_MAX)]


def benchmark_demo3_methods(include_baselines: bool = True) -> list[MatchingMethod]:
    """Return the demo3 method plus optional baseline matchers."""
    methods: list[MatchingMethod] = paper_demo3_methods()
    if include_baselines:
        methods.extend(
            [
                PhotutilsMethod(),
                PyPHERMethod(),
                LsstDeltaFunctionMethod(kernel_shape=21, lambda_value=1e-4),
                CrossConvolutionMethod(kernel_shape=21),
                TikhonovMethod(),
            ]
        )
    return methods


def demo3_benchmark(
    data_dir: str | Path = "demo/data/demo3",
    output_dir: str | Path = "results/demo3_comparison",
    seed: int = 42,
    include_baselines: bool = True,
    stamp_size: int = DEMO3_STAMP_SIZE,
) -> Benchmark:
    """Build the HST-ACS/WFC-vs-Spitzer-IRAC benchmark."""
    source_psf, target_psf = load_demo3_psfs(data_dir, stamp_size=stamp_size)
    return Benchmark(
        source_psf,
        target_psf,
        methods=benchmark_demo3_methods(include_baselines=include_baselines),
        config=BenchmarkConfig(output_dir=output_dir, seed=seed),
    )


def run_demo3_comparison(
    data_dir: str | Path = "demo/data/demo3",
    output_dir: str | Path = "results/demo3_comparison",
    seed: int = 42,
    include_baselines: bool = True,
    stamp_size: int = DEMO3_STAMP_SIZE,
) -> BenchmarkRun:
    """Run the demo3 comparison benchmark and write its report."""
    run = demo3_benchmark(data_dir=data_dir, output_dir=output_dir, seed=seed,
                          include_baselines=include_baselines, stamp_size=stamp_size).run()
    run.write_report()
    return run


def paper_demo1_methods() -> list[MatchingMethod]:
    """Return the exact dfpsf configuration used in the manuscript demo."""
    return [DoubleKernelMethod(n_steps=10_000, use_multimodal=True, n_components=2)]


def benchmark_demo1_methods(include_baselines: bool = True) -> list[MatchingMethod]:
    """Return the demo1 paper method plus optional baseline matchers."""
    methods: list[MatchingMethod] = paper_demo1_methods()
    if include_baselines:
        methods.extend(
            [
                PhotutilsMethod(),
                PyPHERMethod(),
                LsstDeltaFunctionMethod(kernel_shape=21, lambda_value=1e-4),
                CrossConvolutionMethod(),
                TikhonovMethod(),
            ]
        )
    return methods


def paper_demo1_benchmark(
    data_dir: str | Path = "demo/data",
    output_dir: str | Path = "results/demo1",
    seed: int = 42,
) -> Benchmark:
    """Build the exact manuscript-style benchmark."""
    source_psf, target_psf = load_demo1_psfs(data_dir)
    return Benchmark(
        source_psf,
        target_psf,
        methods=paper_demo1_methods(),
        config=BenchmarkConfig(output_dir=output_dir, seed=seed),
    )


def demo1_benchmark(
    data_dir: str | Path = "demo/data",
    output_dir: str | Path = "results/demo1",
    seed: int = 42,
    include_baselines: bool = True,
) -> Benchmark:
    """Build the benchmark used for dfpsf-vs-baseline comparisons."""
    source_psf, target_psf = load_demo1_psfs(data_dir)
    return Benchmark(
        source_psf,
        target_psf,
        methods=benchmark_demo1_methods(include_baselines=include_baselines),
        config=BenchmarkConfig(output_dir=output_dir, seed=seed),
    )


def run_paper_demo1(
    data_dir: str | Path = "demo/data",
    output_dir: str | Path = "results/demo1",
    seed: int = 42,
) -> BenchmarkRun:
    """Run the paper preset and write its report."""
    run = paper_demo1_benchmark(data_dir=data_dir, output_dir=output_dir, seed=seed).run()
    run.write_report()
    return run


def run_demo1_comparison(
    data_dir: str | Path = "demo/data",
    output_dir: str | Path = "results/demo1_comparison",
    seed: int = 42,
    include_baselines: bool = True,
) -> BenchmarkRun:
    """Run the demo1 comparison benchmark and write its report."""
    run = demo1_benchmark(data_dir=data_dir, output_dir=output_dir, seed=seed, include_baselines=include_baselines).run()
    run.write_report()
    return run
