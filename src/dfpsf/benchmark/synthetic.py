"""Deterministic synthetic PSF cases for benchmark and regression testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve

from .methods import normalize_psf


@dataclass(frozen=True)
class SyntheticTruth:
    source_kernel: NDArray[np.floating] | None = None
    target_kernel: NDArray[np.floating] | None = None
    common_psf: NDArray[np.floating] | None = None


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    source_psf: NDArray[np.floating]
    target_psf: NDArray[np.floating]
    truth: SyntheticTruth | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def gaussian_psf(size: int = 51, sigma: float = 2.0, axis_ratio: float = 1.0, angle_deg: float = 0.0) -> NDArray[np.floating]:
    """Return a normalized, centred elliptical Gaussian PSF."""
    y, x = np.indices((size, size), dtype=float)
    x, y = x - (size - 1) / 2, y - (size - 1) / 2
    angle = np.deg2rad(angle_deg)
    xp, yp = x * np.cos(angle) + y * np.sin(angle), -x * np.sin(angle) + y * np.cos(angle)
    image = np.exp(-0.5 * ((xp / sigma) ** 2 + (yp / (sigma * axis_ratio)) ** 2))
    return normalize_psf(image)


def moffat_psf(size: int = 51, fwhm: float = 4.0, beta: float = 3.5) -> NDArray[np.floating]:
    y, x = np.indices((size, size), dtype=float)
    radius2 = (x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    return normalize_psf((1 + radius2 / alpha**2) ** (-beta))


def gaussian_to_gaussian(size: int = 51, source_sigma: float = 1.5, target_sigma: float = 2.5) -> SyntheticCase:
    source, target = gaussian_psf(size, source_sigma), gaussian_psf(size, target_sigma)
    kernel = gaussian_psf(size, np.sqrt(target_sigma**2 - source_sigma**2))
    return SyntheticCase("gaussian_to_gaussian", source, target, SyntheticTruth(source_kernel=kernel, common_psf=target),
                         {"source_sigma": source_sigma, "target_sigma": target_sigma})


def gaussian_to_moffat(size: int = 51) -> SyntheticCase:
    return SyntheticCase("gaussian_to_moffat", gaussian_psf(size, 1.8), moffat_psf(size, 5.0, 3.5), None)


def crossed_ellipticity(size: int = 51) -> SyntheticCase:
    """A deliberately non-nested pair requiring a common-resolution comparison."""
    return SyntheticCase("crossed_ellipticity", gaussian_psf(size, 2.0, 0.55, 0), gaussian_psf(size, 2.0, 0.55, 90), None,
                         {"comparison_mode": "common_resolution"})


def exponential_halo(size: int = 51, core_sigma: float = 1.5, halo_scale: float = 9.0, halo_fraction: float = 0.1) -> SyntheticCase:
    core = gaussian_psf(size, core_sigma)
    y, x = np.indices((size, size), dtype=float)
    radius = np.hypot(x - (size - 1) / 2, y - (size - 1) / 2)
    halo = normalize_psf(np.exp(-radius / halo_scale))
    target = normalize_psf((1 - halo_fraction) * core + halo_fraction * halo)
    return SyntheticCase("exponential_halo", core, target, None, {"halo_scale": halo_scale, "halo_fraction": halo_fraction})


def standard_suite(size: int = 51) -> tuple[SyntheticCase, ...]:
    return (gaussian_to_gaussian(size), gaussian_to_moffat(size), crossed_ellipticity(size), exponential_halo(size))
