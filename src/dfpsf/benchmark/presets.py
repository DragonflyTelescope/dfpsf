"""Reproducible presets for the demo benchmarks.

Each demo is a table in :mod:`demos.toml <dfpsf.benchmark>`'s ``demos.toml``:
where its PSFs live, how they are prepared, and the dfpsf configuration the
manuscript quotes.  Run one with :func:`run_demo`; add one by editing the TOML.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from .benchmark import Benchmark, BenchmarkConfig, BenchmarkRun
from .methods import CrossConvolutionMethod, DoubleKernelMethod, LsstDeltaFunctionMethod, PhotutilsMethod, PyPHERMethod, TikhonovMethod
from .models import MatchingMethod

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 fallback
    import tomli as tomllib

PSFPair = tuple[np.ndarray, np.ndarray]

#: The packaged demo definitions.  Pass another path to :func:`load_demos`.
DEMOS_FILE = Path(__file__).with_name("demos.toml")


def _centre_crop(psf: np.ndarray, size: int) -> np.ndarray:
    """Return the central ``size x size`` region of a square PSF stamp."""
    if size % 2 == 0:
        raise ValueError("stamp_size must be odd so the PSF stays centred")
    if psf.shape[0] != psf.shape[1]:
        raise ValueError("centre cropping expects a square PSF stamp")
    if size > psf.shape[0]:
        raise ValueError(f"stamp_size {size} exceeds the {psf.shape[0]} px stamp")
    half, centre = size // 2, psf.shape[0] // 2
    return psf[centre - half : centre + half + 1, centre - half : centre + half + 1]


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


def _load_epsf(images: PSFPair, stamp_size: int | None, options: dict[str, Any]) -> PSFPair:
    """Extract ePSFs from a pair of images, as the demo1 notebook does."""
    from dfpsf.create_epsf import create_epsf

    def prepare(image: np.ndarray) -> np.ndarray:
        psf, _ = create_epsf(image, maxiters=30)
        psf = np.asarray(psf)[1:-1, 1:-1]
        return psf - psf.min()

    return prepare(images[0]), prepare(images[1])


def _load_tabulated(models: PSFPair, stamp_size: int | None, options: dict[str, Any]) -> PSFPair:
    """Prepare tabulated instrument PSF models sharing one grid.

    No ePSF step is needed, but these models carry diffraction spikes and
    elevated backgrounds that no Gaussian-basis method is expected to reproduce.
    The background pedestal is estimated from the full stamp, before any crop.
    """

    def prepare(psf: np.ndarray) -> np.ndarray:
        psf = np.maximum(psf, 1e-8)
        psf = psf - psf.min()
        return psf if stamp_size is None else _centre_crop(psf, stamp_size)

    return prepare(models[0]), prepare(models[1])


def _load_rebinned(models: PSFPair, stamp_size: int | None, options: dict[str, Any]) -> PSFPair:
    """Resample two instrument models of differing sampling onto a common grid.

    Position-dependent PSF libraries arrive as a cube of grid positions (HST's
    STDPSF is 9x10 across the WFC field) and are averaged over them.  A model
    narrower than the common stamp is zero-padded out to it.
    """

    def prepare(psf: np.ndarray, scale: float) -> np.ndarray:
        psf = psf.mean(axis=0) if psf.ndim == 3 else psf
        return rebin_psf(np.maximum(psf, 0.0), scale, options["target_scale"], stamp_size)

    return prepare(models[0], options["source_scale"]), prepare(models[1], options["target_scale"])


LOADERS = {"epsf": _load_epsf, "tabulated": _load_tabulated, "rebinned": _load_rebinned}

#: The dfpsf configuration shared by every demo; a demo's ``[<name>.dfpsf]``
#: table overrides these.
DFPSF_DEFAULTS = {"n_steps": 10_000, "use_multimodal": True, "n_components": 2}


@dataclass(frozen=True)
class DemoSpec:
    """One demo benchmark, as described by a table in ``demos.toml``."""

    name: str
    data_dir: str
    loader: str
    source: str
    target: str
    #: Overrides for the shared dfpsf configuration.
    dfpsf: dict[str, Any] = field(default_factory=dict)
    #: Loader-specific settings.
    options: dict[str, Any] = field(default_factory=dict)
    stamp_size: int | None = None
    cross_kernel_shape: int = 9

    def psfs(self, data_dir: str | Path | None = None, stamp_size: int | None = None) -> PSFPair:
        """Load and prepare this demo's source and target PSFs."""
        path = Path(data_dir or self.data_dir)
        models = tuple(np.asarray(fits.getdata(path / name), dtype=float) for name in (self.source, self.target))
        return LOADERS[self.loader](models, self.stamp_size if stamp_size is None else stamp_size, self.options)

    def methods(self, include_baselines: bool = True) -> list[MatchingMethod]:
        """Return the dfpsf configuration, optionally followed by the baselines."""
        methods: list[MatchingMethod] = [DoubleKernelMethod(**{**DFPSF_DEFAULTS, **self.dfpsf})]
        if include_baselines:
            methods += [PhotutilsMethod(), PyPHERMethod(),
                        LsstDeltaFunctionMethod(kernel_shape=21, lambda_value=1e-4),
                        CrossConvolutionMethod(kernel_shape=self.cross_kernel_shape),
                        TikhonovMethod()]
        return methods


def load_demos(path: str | Path = DEMOS_FILE) -> dict[str, DemoSpec]:
    """Read demo definitions from a TOML file."""
    tables = tomllib.loads(Path(path).read_text())
    demos = {name: DemoSpec(name=name, **table) for name, table in tables.items()}
    for spec in demos.values():
        if spec.loader not in LOADERS:
            raise ValueError(f"{spec.name}: unknown loader {spec.loader!r}; expected one of {sorted(LOADERS)}")
    return demos


DEMOS = load_demos()


def demo_benchmark(
    demo: str | DemoSpec,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    seed: int = 42,
    include_baselines: bool = True,
    stamp_size: int | None = None,
) -> Benchmark:
    """Build the benchmark for one demo, without running it."""
    spec = demo if isinstance(demo, DemoSpec) else DEMOS[demo]
    source_psf, target_psf = spec.psfs(data_dir, stamp_size)
    return Benchmark(
        source_psf,
        target_psf,
        methods=spec.methods(include_baselines),
        config=BenchmarkConfig(output_dir=output_dir or f"results/{spec.name}", seed=seed),
    )


def run_demo(demo: str | DemoSpec, **kwargs: Any) -> BenchmarkRun:
    """Run one demo benchmark and write its report.

    Pass ``include_baselines=False`` for the dfpsf-only, manuscript-style run;
    the remaining keywords are those of :func:`demo_benchmark`.
    """
    run = demo_benchmark(demo, **kwargs).run()
    run.write_report()
    return run
