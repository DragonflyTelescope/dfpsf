"""Public data models for PSF-matching benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.floating]


@dataclass(frozen=True)
class MatchContext:
    """Shared assumptions supplied to every matching method."""

    center: tuple[float, float] | None = None
    pixel_scale: float | None = None
    seed: int | None = None
    mask: NDArray[np.bool_] | None = None
    variance: Array | None = None


@dataclass
class PSFMatchResult:
    """The two PSFs brought into a common comparison plane by one method."""

    method: str
    source_kernel: Array | None
    target_kernel: Array | None
    matched_source: Array
    matched_target: Array
    runtime_s: float
    metadata: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    reference_psf: Array | None = None
    comparison_mode: str = "common_plane"
    comparison_target: Array | None = None

    @property
    def matched_psf(self) -> Array:
        """Convenience alias for the transformed source PSF."""
        return self.matched_source


class MatchingMethod(Protocol):
    """Protocol implemented by all benchmark matching methods."""

    name: str

    def match(
        self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext
    ) -> PSFMatchResult: ...
