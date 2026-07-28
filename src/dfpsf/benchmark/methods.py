"""Adapters that give PSF matching implementations a common interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import fftconvolve

from .models import Array, MatchContext, PSFMatchResult


def normalize_psf(psf: ArrayLike) -> Array:
    array = np.asarray(psf, dtype=float)
    if array.ndim != 2:
        raise ValueError("PSFs must be two-dimensional arrays")
    flux = array.sum()
    if not np.isfinite(flux) or flux <= 0:
        raise ValueError("PSFs must have finite, positive total flux")
    return array / flux


def convolve_psf(psf: ArrayLike, kernel: ArrayLike) -> Array:
    """Convolve and renormalize a PSF, retaining the input shape."""
    result = fftconvolve(np.asarray(psf, dtype=float), np.asarray(kernel, dtype=float), mode="same")
    if not np.isfinite(result.sum()) or result.sum() <= 0:
        raise ValueError("Convolution produced a PSF without positive flux; the matching kernel is likely ringing")
    return normalize_psf(result)


def _split_cosine_bell(alpha: float, beta: float) -> Any:
    """Return photutils' split cosine bell window, imported lazily."""
    from photutils.psf.matching import SplitCosineBellWindow

    return SplitCosineBellWindow(alpha=alpha, beta=beta)


def _window_description(window: Any) -> str | None:
    """Describe a photutils window without leaking a memory address into reports."""
    if window is None:
        return None
    parameters = {key: value for key, value in vars(window).items() if not key.startswith("_")}
    arguments = ", ".join(f"{key}={value}" for key, value in sorted(parameters.items()))
    return f"{type(window).__name__}({arguments})"


def identity_kernel(shape: tuple[int, int]) -> Array:
    kernel = np.zeros(shape, dtype=float)
    kernel[shape[0] // 2, shape[1] // 2] = 1.0
    return kernel


def _shift_image(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift an image by integer pixels with zero padding."""
    shifted = np.zeros_like(image, dtype=float)
    y0_src = max(0, -dy)
    y1_src = min(image.shape[0], image.shape[0] - dy) if dy >= 0 else image.shape[0]
    y0_dst = max(0, dy)
    y1_dst = y0_dst + (y1_src - y0_src)
    x0_src = max(0, -dx)
    x1_src = min(image.shape[1], image.shape[1] - dx) if dx >= 0 else image.shape[1]
    x0_dst = max(0, dx)
    x1_dst = x0_dst + (x1_src - x0_src)
    shifted[y0_dst:y1_dst, x0_dst:x1_dst] = image[y0_src:y1_src, x0_src:x1_src]
    return shifted


def _laplacian_penalty(kernel_shape: tuple[int, int]) -> np.ndarray:
    """Return a finite-difference Laplacian penalty matrix for a 2D kernel."""
    ny, nx = kernel_shape
    size = ny * nx
    penalty = np.zeros((size, size), dtype=float)

    def index(y: int, x: int) -> int:
        return y * nx + x

    for y in range(ny):
        for x in range(nx):
            row = index(y, x)
            penalty[row, row] = -4.0
            if y > 0:
                penalty[row, index(y - 1, x)] = 1.0
            if y < ny - 1:
                penalty[row, index(y + 1, x)] = 1.0
            if x > 0:
                penalty[row, index(y, x - 1)] = 1.0
            if x < nx - 1:
                penalty[row, index(y, x + 1)] = 1.0
    return penalty


def _forward_difference_penalty(kernel_shape: tuple[int, int]) -> np.ndarray:
    """Return a first-derivative finite-difference penalty matrix for a 2D kernel."""
    ny, nx = kernel_shape
    size = ny * nx
    penalty = np.zeros((size, size), dtype=float)

    def index(y: int, x: int) -> int:
        return y * nx + x

    for y in range(ny):
        for x in range(nx):
            row = index(y, x)
            penalty[row, row] = -2.0
            if y < ny - 1:
                penalty[row, index(y + 1, x)] += 1.0
            if x < nx - 1:
                penalty[row, index(y, x + 1)] += 1.0
    return penalty


def _radial_penalty_weights(kernel_shape: tuple[int, int]) -> np.ndarray:
    """Return the (u^2 + v^2)^2 kernel-diffusion weights of Yuan & Akerlof (2008)."""
    ny, nx = kernel_shape
    v, u = np.indices((ny, nx), dtype=float)
    u -= nx // 2
    v -= ny // 2
    return ((u**2 + v**2) ** 2).reshape(-1)


def _second_moment(image: ArrayLike) -> float:
    """Return the flux-weighted RMS radius of a PSF about the stamp centre."""
    image = np.asarray(image, dtype=float)
    y, x = np.indices(image.shape, dtype=float)
    x -= (image.shape[1] - 1) / 2
    y -= (image.shape[0] - 1) / 2
    return float(np.sqrt(np.sum(image * (x**2 + y**2)) / image.sum() / 2))


def diffusion_width(kernel: ArrayLike) -> float:
    """Return σ_K = sqrt(Σ K² r⁴ / 2π), the kernel diffusion width of Yuan & Akerlof (2008).

    The paper prefers this to the naive ``Σ K r²`` because it penalizes positive
    and negative kernel lobes alike, so a ringing kernel cannot masquerade as a
    compact one.
    """
    kernel = np.asarray(kernel, dtype=float)
    return float(np.sqrt(np.sum(kernel.reshape(-1) ** 2 * _radial_penalty_weights(kernel.shape)) / (2 * np.pi)))


def _odd_kernel_shape(kernel_shape: tuple[int, int] | int, image_shape: tuple[int, int]) -> tuple[int, int]:
    """Coerce a requested kernel size to an odd shape that fits inside the stamp."""
    if isinstance(kernel_shape, int):
        ky = kx = int(kernel_shape) + (int(kernel_shape) % 2 == 0)
    else:
        ky, kx = kernel_shape
        if ky % 2 == 0 or kx % 2 == 0:
            raise ValueError("kernel_shape must be odd in both dimensions")
    ky, kx = min(ky, image_shape[0]), min(kx, image_shape[1])
    if ky % 2 == 0:
        ky -= 1
    if kx % 2 == 0:
        kx -= 1
    return ky, kx


def _build_convolution_system(source: np.ndarray, kernel_shape: tuple[int, int]) -> np.ndarray:
    """Build the design matrix that maps kernel pixels to the convolved image."""
    ny, nx = kernel_shape
    center_y, center_x = ny // 2, nx // 2
    columns = []
    for ky in range(ny):
        for kx in range(nx):
            columns.append(_shift_image(source, ky - center_y, kx - center_x).reshape(-1))
    return np.stack(columns, axis=1)


@dataclass
class PhotutilsMethod:
    """Fourier-ratio PSF matching from :mod:`photutils`.

    The Fourier ratio of two PSFs diverges where the source transform falls to
    zero, so :func:`~photutils.psf.matching.create_matching_kernel` is only
    usable with a low-pass window; unwindowed kernels ring badly enough to drive
    the matched PSF to negative total flux.  The default here is the split
    cosine bell recommended in the photutils documentation.  Pass ``window=None``
    to recover the raw, unregularized Fourier ratio.
    """

    window: Any = field(default_factory=lambda: _split_cosine_bell(alpha=0.4, beta=0.3))
    name: str = "photutils"

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        from photutils.psf.matching import create_matching_kernel

        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape:
            raise ValueError("Photutils matching requires source and target PSFs with the same shape")
        start = perf_counter()
        kernel = np.asarray(create_matching_kernel(source, target, window=self.window), dtype=float)
        matched = convolve_psf(source, kernel)
        return PSFMatchResult(self.name, kernel, identity_kernel(target.shape), matched, target,
                              perf_counter() - start, {"window": _window_description(self.window)})


@dataclass
class DoubleKernelMethod:
    """Adapter for dfpsf's two-kernel Langevin optimizer."""

    n_steps: int = 1_000
    use_multimodal: bool = False
    n_components: int = 2
    device: str = "cpu"
    cen: int | None = None
    sig_max: float | None = None
    # Weight on the flat additive offset, relative to the image-match loss.  The
    # offset is a degree of freedom no baseline matcher has; 0.0 leaves it free.
    offset_penalty_scale: float = 0.0
    # Per-pixel residual weighting: "uniform" (plain MSE, core-dominated) or
    # "poisson" (1/PSF, so a given relative error costs the same at every radius).
    weighting: str = "uniform"
    weight_floor: float = 1e-2
    # Weight on the Gaussian-width penalty; 0.0 removes the unconditional sigma^2 term.
    size_penalty_scale: float = 0.1
    # Lower bound on component axis ratio; 1/q_min is the max elongation.  The
    # 0.3 default caps components at 3.3:1, too round for diffraction spikes.
    q_min: float = 0.3
    name: str = "double_kernel"

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        import torch
        from dfpsf.doubleKernel.matchingPSF import optimize_psf_langevin
        from dfpsf.utils import convolve, twodgauss, twodgauss_multimodal

        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape or source.shape[0] != source.shape[1]:
            raise ValueError("Double Kernel benchmarking currently requires equal, square PSF stamps")
        # ``cen`` is the half-width of the Gaussian kernel grid; default to the stamp.
        cen = source.shape[0] // 2 if self.cen is None else int(self.cen)
        start = perf_counter()
        params, loss = optimize_psf_langevin(source, target, cen=cen, n_steps=self.n_steps,
            use_multimodal=self.use_multimodal, n_components=self.n_components, device=self.device,
            verbose=False, seed=context.seed, record_diagnostics=False, sig_max=self.sig_max,
            offset_penalty_scale=self.offset_penalty_scale, weighting=self.weighting,
            weight_floor=self.weight_floor, size_penalty_scale=self.size_penalty_scale, q_min=self.q_min)
        params = params.detach()
        sig_max = 2.0 if self.sig_max is None else float(self.sig_max)
        if self.use_multimodal:
            width = 5 * self.n_components
            first = params[2:2 + width].view(self.n_components, 5).T
            weights1 = params[2 + width:2 + width + self.n_components]
            second_start = 2 + width + self.n_components
            second = params[second_start:second_start + width].view(self.n_components, 5).T
            weights2 = params[second_start + width:second_start + width + self.n_components]
            kernel1 = twodgauss_multimodal(*first, weights1, cen, device=self.device, sig_max=sig_max)
            kernel2 = twodgauss_multimodal(*second, weights2, cen, device=self.device, sig_max=sig_max)
            scale, offset = params[0], params[1]
        else:
            scale, offset, dx, dy, sig1, q1, pa1, sig2, q2, pa2 = params
            kernel1 = twodgauss(dx, dy, sig1, q1, pa1, cen, device=self.device, sig_max=sig_max)
            kernel2 = twodgauss(torch.tensor(0., device=self.device), torch.tensor(0., device=self.device), sig2, q2, pa2, cen, device=self.device, sig_max=sig_max)
        source_t = torch.as_tensor(source, dtype=torch.float32, device=self.device)
        target_t = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        matched_source = (scale * convolve(source_t, kernel1) + offset).detach().cpu().numpy()
        matched_target = convolve(target_t, kernel2).detach().cpu().numpy()
        offset_value = float(offset.detach().cpu())
        return PSFMatchResult(self.name, kernel1.detach().cpu().numpy(), kernel2.detach().cpu().numpy(),
            normalize_psf(matched_source), normalize_psf(matched_target), perf_counter() - start,
            {"loss": float(loss), "n_steps": self.n_steps, "use_multimodal": self.use_multimodal,
             "cen": cen, "n_components": self.n_components, "sig_max": sig_max,
             "offset_penalty_scale": self.offset_penalty_scale, "weighting": self.weighting,
             "weight_floor": self.weight_floor, "size_penalty_scale": self.size_penalty_scale,
             "q_min": self.q_min,
             "fitted_q_source": [float(v) for v in (first[3] if self.use_multimodal else [q1])],
             "fitted_q_target": [float(v) for v in (second[3] if self.use_multimodal else [q2])],
             "fitted_pa_source": [float(v) for v in (first[4] if self.use_multimodal else [pa1])],
             "fitted_sigmas_source": [float(v) for v in (first[2] if self.use_multimodal else [sig1])],
             "fitted_sigmas_target": [float(v) for v in (second[2] if self.use_multimodal else [sig2])],
             "fitted_scale": float(scale.detach().cpu()), "fitted_offset": offset_value,
             "offset_flux_fraction": offset_value * source.size / max(matched_source.sum(), 1e-30)})


@dataclass
class PyPHERMethod:
    """PyPHER's regularized Fourier PSF-homogenization method.

    PyPHER's command-line tool is FITS-oriented, but its public numerical
    ``homogenization_kernel`` function accepts in-memory arrays.  Using it
    directly keeps benchmark runs free of temporary files and pixel-scale
    header requirements (the benchmark already requires common sampling).
    """

    reg_fact: float = 1e-4
    clip: bool = True
    name: str = "pypher"

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        try:
            from pypher.pypher import homogenization_kernel
        except ImportError as exc:
            raise ImportError("PyPHER is optional; install dfpsf[pypher] to use PyPHERMethod") from exc
        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape:
            raise ValueError("PyPHER matching requires source and target PSFs with the same shape")
        start = perf_counter()
        kernel, _ = homogenization_kernel(target, source, reg_fact=self.reg_fact, clip=self.clip)
        kernel = np.asarray(kernel, dtype=float)
        kernel_sum = kernel.sum()
        if not np.isfinite(kernel_sum) or np.isclose(kernel_sum, 0):
            raise ValueError("PyPHER produced a kernel with zero or non-finite total flux")
        kernel /= kernel_sum
        matched = convolve_psf(source, kernel)
        return PSFMatchResult(self.name, kernel, identity_kernel(target.shape), matched, target,
                              perf_counter() - start,
                              {"reg_fact": self.reg_fact, "clip": self.clip})


@dataclass
class LsstDeltaFunctionMethod:
    """Local LSST-style delta-function PSF matching baseline.

    This mirrors the documented LSST `delta-function` kernel basis with
    regularization enabled. It remains one-sided, i.e. it solves for a kernel
    K such that source ⊗ K ≈ target.
    """

    kernel_shape: tuple[int, int] | int = 21
    lambda_value: float = 1e-4
    lambda_type: str = "absolute"
    regularization_type: str = "centralDifference"
    kernel_basis_set: str = "delta-function"
    use_regularization: bool = True
    use_pca_for_spatial_kernel: bool = True
    ridge: float = 1e-6
    name: str = "lsst_delta_function"
    display_name: str = "LSST delta-function"

    def _kernel_shape(self, image_shape: tuple[int, int]) -> tuple[int, int]:
        return _odd_kernel_shape(self.kernel_shape, image_shape)

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape:
            raise ValueError("LSST delta-function matching requires source and target PSFs with the same shape")
        kernel_shape = self._kernel_shape(source.shape)
        start = perf_counter()
        design = _build_convolution_system(source, kernel_shape)
        response = target.reshape(-1)
        if self.use_regularization:
            if self.regularization_type == "centralDifference":
                penalty_matrix = _laplacian_penalty(kernel_shape)
            elif self.regularization_type == "forwardDifference":
                penalty_matrix = _forward_difference_penalty(kernel_shape)
            else:
                raise ValueError("regularization_type must be 'centralDifference' or 'forwardDifference'")
            regularization = self.lambda_value * (penalty_matrix.T @ penalty_matrix)
        else:
            regularization = 0.0
        normal = design.T @ design + regularization + self.ridge * np.eye(design.shape[1])
        rhs = design.T @ response
        kernel = np.linalg.solve(normal, rhs).reshape(kernel_shape)
        kernel_sum = kernel.sum()
        if not np.isfinite(kernel_sum) or np.isclose(kernel_sum, 0):
            raise ValueError("LSST delta-function method produced a kernel with invalid total flux")
        kernel = kernel / kernel_sum
        matched = convolve_psf(source, kernel)
        metadata = {
            "display_name": self.display_name,
            "lambda_value": self.lambda_value,
            "lambda_type": self.lambda_type,
            "regularization_type": self.regularization_type,
            "kernel_basis_set": self.kernel_basis_set,
            "use_regularization": self.use_regularization,
            "use_pca_for_spatial_kernel": self.use_pca_for_spatial_kernel,
            "ridge": self.ridge,
            "kernel_shape": kernel_shape,
        }
        return PSFMatchResult(self.name, kernel, identity_kernel(target.shape), matched, target, perf_counter() - start, metadata)


def estimate_kernel_tikhonov(
    y: ArrayLike,
    x: ArrayLike,
    lambda_reg: float = 1e-3,
    eps: float = 1e-8,
    crop: tuple[int, int] | None = None,
    reg_type: str = "laplacian",
) -> Array:
    """Estimate the kernel taking ``x`` to ``y`` by Tikhonov-regularized division.

    Solves ``H = Y conj(X) / (|X|² + λ|L|² + ε)`` in the Fourier domain, where
    ``L`` is a discrete Laplacian (``reg_type="laplacian"``, penalizing rapid
    kernel variation) or the identity (``reg_type="identity"``, plain L2).  The
    recovered kernel is centred, optionally cropped, clipped to be non-negative,
    and rescaled to carry the flux ratio ``Σy / Σx``.

    Parameters
    ----------
    y, x:
        Observed (blurred) and sharp/reference images, equal in shape.
    lambda_reg:
        Regularization strength; larger values give smoother kernels.
    eps:
        Floor added to the denominator to keep the division finite.
    crop:
        ``(wy, wx)`` half-widths, retaining a ``(2wy + 1, 2wx + 1)`` kernel
        around the centre.  ``None`` keeps the full image-sized kernel.
    reg_type:
        ``"laplacian"`` or ``"identity"``.
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    if y.shape != x.shape:
        raise ValueError("Tikhonov kernel estimation requires equal-shaped images")
    fourier_y, fourier_x = np.fft.fft2(y), np.fft.fft2(x)

    if reg_type == "laplacian":
        # Laplacian operator for smoothness (penalizes rapid changes)
        reg_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
        reg_padded = np.zeros_like(y)
        cy, cx = np.array(reg_padded.shape) // 2
        ky, kx = reg_kernel.shape
        reg_padded[cy - ky // 2 : cy - ky // 2 + ky, cx - kx // 2 : cx - kx // 2 + kx] = reg_kernel
        regularizer = np.fft.fft2(reg_padded)
    elif reg_type == "identity":
        regularizer = np.ones_like(fourier_x)
    else:
        raise ValueError("reg_type must be 'laplacian' or 'identity'")

    estimate = (fourier_y * np.conj(fourier_x)) / (
        np.abs(fourier_x) ** 2 + lambda_reg * np.abs(regularizer) ** 2 + eps
    )
    kernel = np.fft.fftshift(np.fft.ifft2(estimate).real)

    if crop is not None:
        cy, cx = np.array(kernel.shape) // 2
        wy, wx = crop
        kernel = kernel[cy - wy : cy + wy + 1, cx - wx : cx + wx + 1]

    # Enforce positivity and flux conservation.
    kernel = np.maximum(kernel, 0)
    flux_ratio = y.sum() / x.sum() if x.sum() > 0 else 1.0
    if kernel.sum() > 0:
        kernel = kernel / kernel.sum() * flux_ratio
    return kernel


@dataclass
class TikhonovMethod:
    """Tikhonov-regularized inverse-filter PSF matching.

    One-sided, like photutils and PyPHER: it solves for a single kernel relating
    the two PSFs.  Where photutils controls the divergence of the Fourier ratio
    with a low-pass window and PyPHER with a Wiener-style term, this penalizes
    the curvature of the kernel itself and then imposes positivity, so the
    kernel is a physically realizable blur rather than a ringing filter.

    That positivity constraint makes the method directional: it can only blur,
    never sharpen.  Asked to carry a broad PSF onto a narrower one it has no
    valid solution and returns a further blur, which leaves the pair worse
    matched than they started.  ``direction="auto"`` therefore applies the
    estimator to whichever PSF is narrower, blurring it up to the broader one,
    and reports the choice as ``matched_direction`` in the metadata.  Force the
    behaviour with ``"forward"`` (source onto target) or ``"reverse"`` (target
    onto source).

    See :func:`estimate_kernel_tikhonov` for the remaining parameters.
    """

    lambda_reg: float = 1e-3
    eps: float = 1e-8
    crop: tuple[int, int] | None = None
    reg_type: str = "laplacian"
    direction: str = "auto"
    name: str = "tikhonov"
    display_name: str = "Tikhonov"

    def _direction(self, source: Array, target: Array) -> str:
        if self.direction in ("forward", "reverse"):
            return self.direction
        if self.direction != "auto":
            raise ValueError("direction must be 'auto', 'forward', or 'reverse'")
        return "reverse" if _second_moment(target) < _second_moment(source) else "forward"

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape:
            raise ValueError("Tikhonov matching requires source and target PSFs with the same shape")
        direction = self._direction(source, target)
        start = perf_counter()
        blurred, sharp = (source, target) if direction == "reverse" else (target, source)
        kernel = estimate_kernel_tikhonov(blurred, sharp, lambda_reg=self.lambda_reg, eps=self.eps,
                                          crop=self.crop, reg_type=self.reg_type)
        if not np.isfinite(kernel).all() or kernel.sum() <= 0:
            raise ValueError("Tikhonov kernel estimation produced an unusable kernel")
        metadata = {
            "display_name": self.display_name,
            "lambda_reg": self.lambda_reg,
            "eps": self.eps,
            "reg_type": self.reg_type,
            "kernel_shape": kernel.shape,
            "matched_direction": direction,
            "diffusion_width": diffusion_width(kernel),
        }
        if direction == "reverse":
            return PSFMatchResult(self.name, identity_kernel(source.shape), kernel, source,
                                  convolve_psf(target, kernel), perf_counter() - start, metadata)
        return PSFMatchResult(self.name, kernel, identity_kernel(target.shape), convolve_psf(source, kernel),
                              target, perf_counter() - start, metadata)


@dataclass
class CrossConvolutionMethod:
    """Cross-convolution PSF matching of Yuan & Akerlof (2008), arXiv:0801.0336.

    Like dfpsf's double-kernel optimizer this method is genuinely two-sided: it
    solves for *both* kernels at once so that ``source ⊗ K_s ≈ target ⊗ K_t``
    (their Eq. 3), rather than pushing the source onto the target.  Two
    degeneracies come with that extra freedom, and the paper fixes both:

    * an overall scale, removed by requiring flux-conserving kernels,
      ``ΣK = 1`` (Eq. 4), imposed here on both kernels via Lagrange multipliers;
    * a common blur applied to both sides, which leaves the difference image
      untouched while destroying signal-to-noise.  This is suppressed by the
      RMS-width penalty of their Eq. 6, minimizing
      ``Σ D(x, y)² + λ Σ (u² + v²)² [K_s(u, v)² + K_t(u, v)²]``.

    The kernels use the pixel (delta-function) basis rather than the paper's
    25 bicubic B-splines; that reduction is a speed optimization for full
    2k × 2k frames and is unnecessary for PSF stamps.

    The penalty is not optional book-keeping: with a weak λ the pixel-basis
    solution buys a smaller difference image by giving both kernels large
    negative lobes, sharpening rather than matching the PSFs.  That solution has
    a tiny residual and no photometric meaning, so ``diffusion_width``
    (``σ_K = sqrt(Σ K² r⁴ / 2π)``, the paper's own estimator) and the kernel
    minima are reported in the metadata of every result: a σ_K of order a pixel
    or a strongly negative kernel means the fit has run away.

    Parameters
    ----------
    kernel_shape:
        Side length (or explicit odd shape) of both kernels. The paper uses
        9 × 9 for undersampled ROTSE-III frames.
    lambda_value:
        Absolute penalty weight λ.  Left as ``None``, λ is set from
        ``lambda_rel`` so that it is invariant to PSF normalization and stamp
        size, since the paper's Eq. 7 scaling is expressed in units (image
        pixel variance, stellar PSF width) a normalized PSF stamp does not have.
    lambda_rel:
        Dimensionless penalty strength — the paper's ``λ'``, "a constant of
        order unity" — applied as a multiple of the ratio between the mean
        diagonal of the least-squares normal matrix and the mean diffusion
        weight.  Kernels start ringing below roughly 0.3.
    """

    kernel_shape: tuple[int, int] | int = 9
    lambda_value: float | None = None
    lambda_rel: float = 1.0
    name: str = "cross_convolution"
    display_name: str = "Cross-convolution"

    def match(self, source_psf: ArrayLike, target_psf: ArrayLike, *, context: MatchContext) -> PSFMatchResult:
        source, target = normalize_psf(source_psf), normalize_psf(target_psf)
        if source.shape != target.shape:
            raise ValueError("Cross-convolution matching requires source and target PSFs with the same shape")
        kernel_shape = _odd_kernel_shape(self.kernel_shape, source.shape)
        n_coefficients = kernel_shape[0] * kernel_shape[1]
        start = perf_counter()
        # D(x, y) = source ⊗ K_s - target ⊗ K_t, linear in the stacked kernel pixels.
        design = np.concatenate(
            [_build_convolution_system(source, kernel_shape), -_build_convolution_system(target, kernel_shape)], axis=1
        )
        normal = design.T @ design
        weights = np.tile(_radial_penalty_weights(kernel_shape), 2)
        if self.lambda_value is None:
            penalty_weight = self.lambda_rel * np.mean(np.diag(normal)) / np.mean(weights)
        else:
            penalty_weight = self.lambda_value
        normal = normal + np.diag(penalty_weight * weights)
        # Flux conservation of each kernel, imposed with Lagrange multipliers.
        constraints = np.zeros((2, 2 * n_coefficients))
        constraints[0, :n_coefficients] = 1.0
        constraints[1, n_coefficients:] = 1.0
        system = np.block([[normal, constraints.T], [constraints, np.zeros((2, 2))]])
        rhs = np.concatenate([np.zeros(2 * n_coefficients), np.ones(2)])
        try:
            solution = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            solution, *_ = np.linalg.lstsq(system, rhs, rcond=None)
        coefficients = solution[: 2 * n_coefficients]
        if not np.isfinite(coefficients).all():
            raise ValueError("Cross-convolution produced non-finite kernels")
        source_kernel = coefficients[:n_coefficients].reshape(kernel_shape)
        target_kernel = coefficients[n_coefficients:].reshape(kernel_shape)
        residual = float(np.sqrt(np.mean((design @ coefficients) ** 2)))
        metadata = {
            "display_name": self.display_name,
            "kernel_shape": kernel_shape,
            "lambda_value": float(penalty_weight),
            "lambda_rel": self.lambda_rel,
            "difference_rms": residual,
            "source_diffusion_width": diffusion_width(source_kernel),
            "target_diffusion_width": diffusion_width(target_kernel),
            "source_kernel_min": float(source_kernel.min()),
            "target_kernel_min": float(target_kernel.min()),
        }
        return PSFMatchResult(self.name, source_kernel, target_kernel, convolve_psf(source, source_kernel),
                              convolve_psf(target, target_kernel), perf_counter() - start, metadata)


BeckerRegularizedMethod = LsstDeltaFunctionMethod
