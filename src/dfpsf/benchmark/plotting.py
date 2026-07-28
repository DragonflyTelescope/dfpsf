"""Publication-oriented plotting helpers for benchmark results."""

from __future__ import annotations

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

from .metrics import encircled_energy, fourier_residual, radial_profile, radial_profile_residual
from .models import PSFMatchResult


def _save(fig: plt.Figure, path: str | None) -> plt.Figure:
    if path:
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return fig


def _comparison_target(result: PSFMatchResult) -> np.ndarray:
    return np.asarray(result.matched_target, dtype=float)


def _method_label(result: PSFMatchResult) -> str:
    return str(result.metadata.get("display_name", result.method))


def _residual_norm(residuals: dict[str, np.ndarray]) -> colors.SymLogNorm:
    """Return one symmetric-log norm shared by every residual panel.

    Residual amplitudes differ by more than an order of magnitude between
    methods, so a shared linear scale saturates the worst method and flattens
    the best ones into a uniform block.  A symmetric log scale keeps the single
    common scale the comparison needs while resolving the small residuals; the
    linear region is set from the typical residual so noise near zero does not
    bloom.
    """
    stacked = np.abs(np.concatenate([np.asarray(value, dtype=float).ravel() for value in residuals.values()])) if residuals else np.array([1.0])
    limit = float(np.nanmax(stacked)) or 1.0
    # Two decades of log below the worst residual, then linear through zero: enough
    # range to separate the best methods without a tick pile-up around zero.
    return colors.SymLogNorm(linthresh=limit / 100, linscale=0.5, vmin=-limit, vmax=limit, base=10)


def plot_psfs(
    source: np.ndarray,
    target: np.ndarray,
    results: dict[str, PSFMatchResult],
    path: str | None = None,
) -> plt.Figure:
    images = [np.asarray(source, dtype=float), np.asarray(target, dtype=float)]
    residuals = {}
    for item in results.values():
        matched_source = np.asarray(item.matched_source, dtype=float)
        matched_target = np.asarray(item.matched_target, dtype=float)
        images.append(matched_source)
        images.append(matched_target)
        residuals[item.method] = matched_source - matched_target
    intensity_max = max(np.nanmax(image) for image in images)
    residual_norm = _residual_norm(residuals)
    fig, axes = plt.subplots(len(results), 5, figsize=(15, 3.2 * max(1, len(results))), constrained_layout=True)
    if len(results) == 1:
        axes = np.asarray([axes])
    residual_image = None
    for row, (name, result) in enumerate(results.items()):
        row_axes = np.atleast_1d(axes[row])
        comparison_target = np.asarray(result.matched_target, dtype=float)
        residual = residuals[name]
        panels = [
            ("Source", source, cmc.lipari, None),
            ("Original target", target, cmc.lipari, None),
            ("Matched source", result.matched_source, cmc.lipari, None),
            ("Matched target", comparison_target, cmc.lipari, None),
            ("Residual", residual, cmc.roma, residual_norm),
        ]
        for col, (axis, (title, image, cmap, norm)) in enumerate(zip(row_axes, panels)):
            drawn = axis.imshow(image, origin="lower", cmap=cmap, norm=norm,
                                **({} if norm is not None else {"vmin": 0, "vmax": intensity_max}))
            axis.set(xticks=[], yticks=[])
            if row == 0:
                axis.set_title(title)
            # Each method has its own residual, so label every row rather than the first.
            if col == len(panels) - 1:
                axis.set_xlabel(f"RMS={np.sqrt(np.mean(residual**2)):.3g}")
                residual_image = drawn
            if col == 0:
                axis.set_ylabel(_method_label(result), rotation=90, labelpad=12, fontsize="large", fontweight="bold")
    if residual_image is not None:
        bar = fig.colorbar(residual_image, ax=list(np.atleast_2d(axes)[:, -1]), fraction=0.06, aspect=40, shrink=0.95)
        bar.set_label("Residual (symlog, shared scale)")
    fig.suptitle("PSF matching summary", y=1.02)
    return _save(fig, path)


def plot_comparison_summary(
    source: np.ndarray,
    target: np.ndarray,
    results: dict[str, PSFMatchResult],
    path: str | None = None,
) -> plt.Figure:
    return plot_psfs(source, target, results, path)


def plot_residuals(results: dict[str, PSFMatchResult], path: str | None = None) -> plt.Figure:
    residuals = {name: item.matched_source - _comparison_target(item) for name, item in results.items()}
    norm = _residual_norm(residuals)
    fig, axes = plt.subplots(1, max(1, len(residuals)), figsize=(3 * max(1, len(residuals)), 3), constrained_layout=True)
    drawn = None
    for axis, (name, image) in zip(np.atleast_1d(axes), residuals.items()):
        result = results[name]
        drawn = axis.imshow(image, origin="lower", cmap=cmc.roma, norm=norm)
        axis.set(title=_method_label(result), xticks=[], yticks=[])
        axis.set_xlabel(f"RMS={np.sqrt(np.mean(image**2)):.3g}")
    if drawn is not None:
        fig.colorbar(drawn, ax=np.atleast_1d(axes), fraction=0.05).set_label("Residual (symlog, shared scale)")
    return _save(fig, path)


def plot_radial_profiles(target: np.ndarray, results: dict[str, PSFMatchResult], path: str | None = None, target_label: str = "target") -> plt.Figure:
    fig, axis = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    radius, profile = radial_profile(target)
    axis.semilogy(radius, profile, color="black", label=target_label)
    for name, result in results.items():
        radius, profile = radial_profile(result.matched_source)
        axis.semilogy(radius, profile, label=f"{name} source")
        radius, profile = radial_profile(result.matched_target)
        axis.semilogy(radius, profile, linestyle="--", label=f"{name} target")
    axis.set(xlabel="Radius [pixels]", ylabel="Normalized intensity")
    axis.legend()
    return _save(fig, path)


def plot_radial_residuals(results: dict[str, PSFMatchResult], path: str | None = None) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    for name, result in results.items():
        radius, residual = radial_profile_residual(result.matched_source, _comparison_target(result))
        axis.plot(radius, residual, label=_method_label(result))
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(xlabel="Radius [pixels]", ylabel="Radial residual")
    axis.legend()
    return _save(fig, path)


def plot_encircled_energy(target: np.ndarray, results: dict[str, PSFMatchResult], path: str | None = None, target_label: str = "target") -> plt.Figure:
    fig, axis = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    radius, energy = encircled_energy(target)
    axis.plot(radius, energy, color="black", label=target_label)
    for name, result in results.items():
        radius, energy = encircled_energy(result.matched_source)
        axis.plot(radius, energy, label=f"{name} source")
        radius, energy = encircled_energy(result.matched_target)
        axis.plot(radius, energy, linestyle="--", label=f"{name} target")
    axis.set(xlabel="Radius [pixels]", ylabel="Encircled energy", ylim=(0, 1.05))
    axis.legend()
    return _save(fig, path)


def plot_fourier_residuals(results: dict[str, PSFMatchResult], path: str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, max(1, len(results)), figsize=(3 * max(1, len(results)), 3), constrained_layout=True)
    for axis, (name, result) in zip(np.atleast_1d(axes), results.items()):
        label = _method_label(result)
        axis.imshow(np.log10(fourier_residual(result.matched_source, _comparison_target(result)) + 1e-12), origin="lower", cmap="magma")
        axis.set(title=label, xticks=[], yticks=[])
    return _save(fig, path)
