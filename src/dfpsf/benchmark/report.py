"""Persistent, reproducible benchmark artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .plotting import (
    plot_comparison_summary,
    plot_encircled_energy,
    plot_fourier_residuals,
    plot_psfs,
    plot_radial_profiles,
    plot_radial_residuals,
    plot_residuals,
)

if TYPE_CHECKING:
    from .benchmark import BenchmarkRun


def write_report(run: "BenchmarkRun", output_dir: str | Path) -> Path:
    """Write arrays, tables, figures, and a reproducibility manifest."""
    output = Path(output_dir)
    kernels, matched, figures = output / "kernels", output / "matched_psfs", output / "figures"
    for directory in (kernels, matched, figures):
        directory.mkdir(parents=True, exist_ok=True)
    run.metrics.to_csv(output / "metrics.csv", index=False)
    if run.reference_psf is not None:
        np.save(output / "reference_psf.npy", run.reference_psf)
    for name, result in run.results.items():
        if result.source_kernel is not None:
            np.save(kernels / f"{name}_source.npy", result.source_kernel)
        if result.target_kernel is not None:
            np.save(kernels / f"{name}_target.npy", result.target_kernel)
        np.save(matched / f"{name}_source.npy", result.matched_source)
        np.save(matched / f"{name}_target.npy", result.matched_target)
    plot_comparison_summary(run.source_psf, run.target_psf, run.results, str(figures / "comparison_summary.pdf"))
    plot_psfs(run.source_psf, run.target_psf, run.results, str(figures / "psfs.pdf"))
    plot_residuals(run.results, str(figures / "residuals.pdf"))
    comparison = run.target_psf if run.reference_psf is None else run.reference_psf
    comparison_label = "target" if run.reference_psf is None else "reference"
    plot_radial_profiles(comparison, run.results, str(figures / "radial_profiles.pdf"), target_label=comparison_label)
    plot_radial_residuals(run.results, str(figures / "radial_residuals.pdf"))
    plot_encircled_energy(comparison, run.results, str(figures / "encircled_energy.pdf"), target_label=comparison_label)
    plot_fourier_residuals(run.results, str(figures / "fourier.pdf"))
    manifest = {
        "methods": list(run.results),
        "method_labels": {name: str(result.metadata.get("display_name", name)) for name, result in run.results.items()},
        "config": asdict(run.config),
        "shape": list(run.source_psf.shape),
    }
    manifest["comparison_mode"] = run.comparison_mode
    (output / "summary.json").write_text(json.dumps(run.summary(), indent=2, default=str) + "\n")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return output
