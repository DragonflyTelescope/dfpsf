"""Common-reference strategies for matching non-nested PSFs."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from .methods import normalize_psf
from .models import Array, MatchContext, MatchingMethod, PSFMatchResult


@dataclass(frozen=True)
class ExplicitReference:
    """A scientifically chosen PSF to which both inputs are homogenized."""

    psf: ArrayLike

    def make(self, shape: tuple[int, int]) -> Array:
        reference = normalize_psf(self.psf)
        if reference.shape != shape:
            raise ValueError("The reference PSF must have the same shape as the input PSFs")
        return reference


@dataclass
class CommonTargetHomogenization:
    """Apply a directional method twice to reach one shared reference PSF."""

    base_method: MatchingMethod
    reference: ExplicitReference
    name: str | None = None

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = f"{self.base_method.name}_common_target"

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape:
            raise ValueError("Common-target matching requires equal-shaped PSF stamps")
        reference = self.reference.make(source.shape)
        start = perf_counter()
        source_result = self.base_method.match(source, reference, context=context)
        target_result = self.base_method.match(target, reference, context=context)
        return PSFMatchResult(self.name, source_result.source_kernel, target_result.source_kernel,
            source_result.matched_source, target_result.matched_source, perf_counter() - start,
            {"base_method": self.base_method.name, "reference": "explicit"},
            source_result.warnings + target_result.warnings, reference, "common_resolution", reference)
