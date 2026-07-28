"""Reusable quantitative metrics for PSF matching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import MatchContext, PSFMatchResult


def _arrays(actual: ArrayLike, expected: ArrayLike, mask: NDArray[np.bool_] | None = None) -> tuple[np.ndarray, np.ndarray]:
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        raise ValueError("Metric arrays must have the same shape")
    valid = np.isfinite(actual) & np.isfinite(expected)
    if mask is not None:
        valid &= ~mask
    if not valid.any():
        raise ValueError("No valid pixels remain for metric calculation")
    return actual[valid], expected[valid]


def rms_residual(actual: ArrayLike, expected: ArrayLike, mask: NDArray[np.bool_] | None = None) -> float:
    actual, expected = _arrays(actual, expected, mask)
    return float(np.sqrt(np.mean((actual - expected) ** 2)))


def mae(actual: ArrayLike, expected: ArrayLike, mask: NDArray[np.bool_] | None = None) -> float:
    actual, expected = _arrays(actual, expected, mask)
    return float(np.mean(np.abs(actual - expected)))


def reduced_chi2(actual: ArrayLike, expected: ArrayLike, variance: ArrayLike, mask: NDArray[np.bool_] | None = None) -> float:
    actual, expected, variance = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), np.asarray(variance, dtype=float)
    if actual.shape != expected.shape or variance.shape != actual.shape:
        raise ValueError("Variance must have the same shape as metric arrays")
    valid = np.isfinite(actual) & np.isfinite(expected) & np.isfinite(variance) & (variance > 0)
    if mask is not None:
        valid &= ~mask
    if not valid.any():
        return float("nan")
    return float(np.mean((actual[valid] - expected[valid]) ** 2 / variance[valid]))


def radial_profile(image: ArrayLike, center: tuple[float, float] | None = None, bins: ArrayLike | None = None) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image, dtype=float)
    y, x = np.indices(image.shape)
    center = center or ((image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2)
    radius = np.hypot(x - center[0], y - center[1])
    if bins is None:
        bins = np.arange(0, np.ceil(radius.max()) + 1)
    bins = np.asarray(bins, dtype=float)
    which = np.digitize(radius.ravel(), bins) - 1
    values = image.ravel()
    profile = np.array([np.nanmean(values[which == index]) if np.any(which == index) else np.nan for index in range(len(bins) - 1)])
    return 0.5 * (bins[:-1] + bins[1:]), profile


def radial_profile_residual(actual: ArrayLike, expected: ArrayLike, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
    radii, actual_profile = radial_profile(actual, **kwargs)
    _, expected_profile = radial_profile(expected, **kwargs)
    return radii, actual_profile - expected_profile


def encircled_energy(image: ArrayLike, center: tuple[float, float] | None = None, radii: ArrayLike | None = None) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image, dtype=float)
    y, x = np.indices(image.shape)
    center = center or ((image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2)
    distance = np.hypot(x - center[0], y - center[1])
    if radii is None:
        radii = np.arange(0, np.ceil(distance.max()) + 1)
    radii = np.asarray(radii, dtype=float)
    total = image.sum()
    if total <= 0:
        raise ValueError("Encircled energy requires positive total flux")
    return radii, np.array([image[distance <= radius].sum() / total for radius in radii])


def fourier_residual(actual: ArrayLike, expected: ArrayLike) -> NDArray[np.floating]:
    actual_ft = np.fft.fftshift(np.fft.fft2(actual))
    expected_ft = np.fft.fftshift(np.fft.fft2(expected))
    scale = np.max(np.abs(expected_ft))
    return np.abs(actual_ft - expected_ft) / (scale if scale else 1.0)


def encircled_energy_mismatch(actual: ArrayLike, expected: ArrayLike, center: tuple[float, float] | None = None) -> float:
    """Return the largest curve-of-growth difference between two PSFs.

    Pixel RMS is dominated by the bright core, so a method can score well on it
    while redistributing flux between core and wings.  That redistribution is
    what biases aperture photometry, and it shows up here.
    """
    radii, actual_energy = encircled_energy(actual, center)
    _, expected_energy = encircled_energy(expected, center, radii)
    return float(np.nanmax(np.abs(actual_energy - expected_energy)))


def wing_error(actual: ArrayLike, expected: ArrayLike, inner_radius: float, outer_radius: float, center: tuple[float, float] | None = None) -> float:
    image = np.asarray(actual)
    y, x = np.indices(image.shape)
    center = center or ((image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2)
    radius = np.hypot(x - center[0], y - center[1])
    annulus = (radius >= inner_radius) & (radius <= outer_radius)
    return mae(np.asarray(actual)[annulus], np.asarray(expected)[annulus])


def flux_conservation(actual: ArrayLike, expected: ArrayLike) -> float:
    expected_flux = np.asarray(expected, dtype=float).sum()
    if expected_flux == 0:
        raise ValueError("Expected flux is zero")
    return float(np.asarray(actual, dtype=float).sum() / expected_flux)


def _reference_metrics(actual: ArrayLike, reference: ArrayLike, mask: NDArray[np.bool_] | None = None) -> dict[str, float]:
    return {
        "reference_rms": rms_residual(actual, reference, mask),
        "reference_mae": mae(actual, reference, mask),
        "reference_flux_ratio": flux_conservation(actual, reference),
    }


def result_metrics(result: PSFMatchResult, context: MatchContext = MatchContext(), wing_annulus: tuple[float, float] | None = None) -> dict[str, float]:
    """Compute standard common-plane metrics for one result."""
    source, target = result.matched_source, result.matched_target
    metrics = {
        "common_plane_rms": rms_residual(source, target, context.mask),
        "common_plane_mae": mae(source, target, context.mask),
        "common_plane_flux_ratio": flux_conservation(source, target),
        "common_plane_encircled_energy_mismatch": encircled_energy_mismatch(source, target, context.center),
        "runtime_s": result.runtime_s,
    }
    if context.variance is not None:
        metrics["common_plane_reduced_chi2"] = reduced_chi2(source, target, context.variance, context.mask)
    metrics["agreement_rms"] = metrics["common_plane_rms"]
    metrics["agreement_mae"] = metrics["common_plane_mae"]
    metrics["agreement_flux_ratio"] = metrics["common_plane_flux_ratio"]
    if result.reference_psf is not None:
        metrics.update({f"source_{key}": value for key, value in _reference_metrics(source, result.reference_psf, context.mask).items()})
        metrics.update({f"target_{key}": value for key, value in _reference_metrics(target, result.reference_psf, context.mask).items()})
        metrics["reference_rms_mean"] = 0.5 * (metrics["source_reference_rms"] + metrics["target_reference_rms"])
        metrics["reference_mae_mean"] = 0.5 * (metrics["source_reference_mae"] + metrics["target_reference_mae"])
    if wing_annulus is not None:
        metrics["common_plane_wing_mae"] = wing_error(source, target, *wing_annulus, center=context.center)
    return metrics
