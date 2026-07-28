"""Benchmark orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import pandas as pd
from numpy.typing import ArrayLike

from .methods import normalize_psf
from .metrics import result_metrics
from .models import MatchContext, MatchingMethod, PSFMatchResult


@dataclass(frozen=True)
class BenchmarkConfig:
    output_dir: str | Path | None = None
    seed: int | None = 42
    wing_annulus: tuple[float, float] | None = None


@dataclass
class BenchmarkRun:
    source_psf: object
    target_psf: object
    reference_psf: object | None
    results: dict[str, PSFMatchResult]
    metrics: pd.DataFrame
    config: BenchmarkConfig

    def write_report(self, output_dir: str | Path | None = None) -> Path:
        from .report import write_report
        destination = output_dir or self.config.output_dir
        if destination is None:
            raise ValueError("Specify output_dir in BenchmarkConfig or write_report()")
        return write_report(self, destination)

    @property
    def comparison_mode(self) -> str:
        return "common_resolution" if self.reference_psf is not None else "common_plane"

    def summary(self) -> dict[str, object]:
        summary: dict[str, object] = {"methods": self.metrics.to_dict(orient="records")}
        summary["comparison_mode"] = self.comparison_mode
        return summary


@dataclass
class Benchmark:
    source_psf: ArrayLike
    target_psf: ArrayLike
    methods: Sequence[MatchingMethod]
    config: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    reference_psf: ArrayLike | None = None
    context: MatchContext = field(default_factory=MatchContext)

    def run(self) -> BenchmarkRun:
        from .reference import CommonTargetHomogenization, ExplicitReference

        source, target = normalize_psf(self.source_psf), normalize_psf(self.target_psf)
        reference = normalize_psf(self.reference_psf) if self.reference_psf is not None else None
        # With a reference PSF, every method homogenizes both inputs onto it instead
        # of matching the source onto the target.
        methods = self.methods if reference is None else [
            CommonTargetHomogenization(method, ExplicitReference(reference)) for method in self.methods
        ]
        context = MatchContext(center=self.context.center, pixel_scale=self.context.pixel_scale,
            seed=self.config.seed if self.context.seed is None else self.context.seed,
            mask=self.context.mask, variance=self.context.variance)
        results: dict[str, PSFMatchResult] = {}
        rows: list[dict[str, object]] = []
        for method in methods:
            result = method.match(source, target, context=context)
            if result.method in results:
                raise ValueError(f"Duplicate benchmark method name: {result.method}")
            results[result.method] = result
            rows.append({"method": result.method, "comparison_mode": result.comparison_mode, **result_metrics(result, context, self.config.wing_annulus)})
        return BenchmarkRun(source, target, reference, results, pd.DataFrame(rows), self.config)
