import torch
from dfpsf.lossTracker import LossTracker
from dfpsf.utils import twodgauss_multimodal, twodgauss, convolve


def total_variation(kernel):
    """
    Total variation of the kernel calculation. This is a proxy for smoothness

    Parameters
    ----------
    kernel: torch.tensor
        Computed kernel

    Returns
    -------
    tv: torch.tensor
        Calculated total variation
    """
    tv_h = torch.sum(torch.abs(kernel[:, :-1] - kernel[:, 1:]))
    tv_v = torch.sum(torch.abs(kernel[:-1, :] - kernel[1:, :]))
    tv_d1 = torch.sum(torch.abs(kernel[:-1, :-1] - kernel[1:, 1:]))
    tv_d2 = torch.sum(torch.abs(kernel[1:, :-1] - kernel[:-1, 1:]))
    return tv_h + tv_v + 0.5 * (tv_d1 + tv_d2)


def l2_norm_penalty(dx_list, dy_list):
    """
    Calculate an L2 norm penalty for the dx and dy parameters.

    Parameters
    ----------
    dx_list: list
        List of dx parameters for each component
    dy_list: list
        List of dy parameters for each component

    Returns
    -------
    penalty: float
        L2 norm penalty
    """
    dx_mean = torch.mean(torch.tensor(dx_list))
    dy_mean = torch.mean(torch.tensor(dy_list))
    penalty = torch.sum((torch.tensor(dx_list) - dx_mean) ** 2) + torch.sum(
        (torch.tensor(dy_list) - dy_mean) ** 2
    )
    return penalty


def size_penalty(sig_k1, sig_k2, threshold=None, alpha=1.0):
    """
    Threshold-based penalty for sigma values with automatic threshold scaling.

    Parameters
    ----------
    sig_k1: torch.tensor
        Kernel size 1 (torch.tensor)
    sig_k2: torch.tensor
        Kernel size 2 (torch.tensor)
    threshold: float
        Size threshold for sigmas (if None, uses adaptive threshold)
    alpha: float
        Controls how aggressively penalty grows (reduced from default 2.0)

    Returns
    -------
    penalty: float
        Size penalty velue
    """
    # Calculate base size using only sigma values
    sigma_size = sig_k1**2 + sig_k2**2
    # If no threshold provided, use adaptive threshold based on sigmas
    if threshold is None:
        # Start with base threshold that scales with average sigma
        avg_sigma = (sig_k1 + sig_k2) / 2.0
        threshold = max(1.0, avg_sigma)
    excess = torch.relu(sigma_size - threshold)
    return sigma_size + torch.log1p(excess) * alpha


def loss_function(
    psf1: torch.Tensor,
    psf2: torch.Tensor,
    cen: int,
    params: torch.Tensor,
    loss_tracker: LossTracker = None,
    device: str | torch.device = "cpu",
    img_variance: torch.Tensor = 1,
    n_pixels: int = 1,
    use_multimodal: bool = False,
    n_components: int = 2,
    size_penalty_scale: float = 0.1,
    smoothness_penalty_scale: float = 0.2,
    l2_norm_penalty_scale: float = 0.05,
    offset_penalty_scale: float = 0.0,
    sig_max: float = 2.0,
    weighting: str = "uniform",
    weight_floor: float = 1e-2,
):
    """
    Calculate the loss function with the appropriate penalties: size penalty, smoothness penalty, and l2-norm penalty.
    The penalties are scaled dynamically to help guide the optimizer towards the best solution while prioritizing kernel smoothness and size.

    Parameters
    ----------
    psf1: torch.tensor
        PSF 1
    psf2: torch.tensor
        PSF 2
    cen: int
        Center of distribution
    params: torch.tensor
        Parameters of the kernels
    loss_tracker: dfpsf.tracker.LossTracker
        Tracker for loss function evaluation
    use_multimodal: bool
        Whether to use multimodal Gaussian
    n_components: int
        Number of components in multimodal Gaussian
    size_penalty_scale: float
        Weight on the Gaussian-width penalty, relative to the image-match loss.
        Set to 0 to remove it; note :func:`size_penalty` returns ``sigma_size``
        unconditionally, so this term grows as sigma squared and dominates the
        threshold term for wide components.
    smoothness_penalty_scale: float
        Weight on the kernel total-variation penalty, relative to the image-match loss.
    l2_norm_penalty_scale: float
        Weight on the component-centroid L2 penalty, relative to the image-match loss.
    offset_penalty_scale: float
        Weight on the additive-offset penalty, relative to the image-match loss.
        The penalty is the square of the flux fraction the offset carries,
        ``(o1 * n_pixels)**2``, so it is dimensionless and directly comparable
        across stamp sizes.  Zero by default, which reproduces the historical
        behaviour of leaving the offset unconstrained; the offset is a degree of
        freedom none of the baseline matchers have, and left free it can absorb
        a large fraction of the flux as a flat pedestal.
    weighting: str
        Per-pixel weighting of the image-match residual.  ``"uniform"`` (default)
        reproduces plain MSE, which implicitly assumes homoscedastic noise and is
        therefore dominated by the bright core.  ``"poisson"`` weights by
        ``1 / (PSF + floor)``, the photon-noise model in which variance scales
        with signal; this makes a given *relative* error cost the same at every
        radius, so the wings enter the fit instead of being swamped.  Note this
        is a noise model, not a curve-of-growth term -- the encircled-energy
        metric stays independent of what is optimized.
    weight_floor: float
        Floor added before inverting, as a fraction of the target PSF peak.
        Caps the weight dynamic range at ``1 / weight_floor``.
    sig_max: float
        Upper clamp on each Gaussian component's sigma, in pixels.  The blur a
        kernel can apply is capped at this value, so it must exceed
        ``sqrt(r_target^2 - r_source^2)`` for the pair being matched or the fit
        cannot reach the target width.

    Returns
    -------
    log_likelihood: float
        Log likelihood function evaluation
    """
    if use_multimodal:
        # Calculate parameter offset based on number of components
        param_offset = 5 * n_components  # Each component has dx, dy, sig, q, pa

        # Extract the basic parameters (scale and offset)
        s1, o1 = params[0], params[1]

        # Kernel 1
        k1_params = params[2 : 2 + param_offset].view(n_components, 5)
        dx1_list, dy1_list, sig1_list, q1_list, pa1_list = k1_params.T
        weight1_list = params[2 + param_offset : 2 + param_offset + n_components]

        # Kernel 2
        k2_params_start = 2 + param_offset + n_components
        k2_params = params[k2_params_start : k2_params_start + param_offset].view(
            n_components, 5
        )
        dx2_list, dy2_list, sig2_list, q2_list, pa2_list = k2_params.T
        weight2_list = params[
            k2_params_start + param_offset : k2_params_start
            + param_offset
            + n_components
        ]
        # Create multimodal Gaussian kernels
        kernel1 = twodgauss_multimodal(
            dx1_list,
            dy1_list,
            sig1_list,
            q1_list,
            pa1_list,
            weight1_list,
            cen,
            device=device,
            sig_max=sig_max,
        )
        kernel2 = twodgauss_multimodal(
            dx2_list,
            dy2_list,
            sig2_list,
            q2_list,
            pa2_list,
            weight2_list,
            cen,
            device=device,
            sig_max=sig_max,
        )

        # Apply size penalty to each component
        size_penalty_loss = 0
        for i in range(n_components):
            size_penalty_loss += size_penalty(sig1_list[i], sig2_list[i])
        l2_norm_penalty_loss = l2_norm_penalty(dx1_list, dy1_list) + l2_norm_penalty(
            dx2_list, dy2_list
        )
    else:
        # Unpack parameters for Gaussian profile (original behavior)
        s1, o1, dx1, dy1, sig_k1, q1, pa_k1, sig_k2, q2, pa_k2 = params

        # Create Gaussian kernels
        kernel1 = twodgauss(dx1, dy1, sig_k1, q1, pa_k1, cen, device=device, sig_max=sig_max)
        kernel2 = twodgauss(0, 0, sig_k2, q2, pa_k2, cen, device=device, sig_max=sig_max)
        size_penalty_loss = size_penalty(sig_k1, sig_k2)
        l2_norm_penalty_loss = l2_norm_penalty(dx1, dy1)

    # Add image matching term but with small weight
    conv1 = s1 * convolve(psf1, kernel1) + o1
    conv2 = convolve(psf2, kernel2)
    # Calculate residual
    weighted_residual = conv1 - conv2
    # Get all loss components
    if weighting == "poisson":
        floor = weight_floor * torch.max(psf2)
        weights = 1.0 / (torch.clamp(psf2, min=0.0) + floor)
        weights = weights / torch.mean(weights)
    elif weighting == "uniform":
        weights = 1.0
    else:
        raise ValueError("weighting must be 'uniform' or 'poisson'")
    image_match_loss = torch.sum(weights * weighted_residual**2) / (n_pixels * img_variance)
    smoothness_penalty = total_variation(kernel1) + total_variation(kernel2)
    # Flux fraction carried by the flat additive offset, squared.
    offset_penalty = (o1 * n_pixels) ** 2
    penalty_scale = image_match_loss.detach()  # Only take scalar value, no gradient
    total_loss = image_match_loss

    # if len(loss_tracker.history['image_match_loss']) > 2:
    #     if abs(loss_tracker.history['image_match_loss'][-1] - loss_tracker.history['image_match_loss'][-2]) < 1e-2:
    #         size_penalty_scale = min(size_penalty_scale * 2, 5.0)  # If image match loss has converged then double size penalty scale
    total_loss += size_penalty_loss * (size_penalty_scale * penalty_scale)
    total_loss += smoothness_penalty * (smoothness_penalty_scale * penalty_scale)
    total_loss += l2_norm_penalty_loss * (l2_norm_penalty_scale * penalty_scale)
    total_loss += offset_penalty * (offset_penalty_scale * penalty_scale)
    # Track losses if tracker is provided
    if loss_tracker is not None:
        loss_tracker.update(
            image_match_loss=image_match_loss,
            size_penalty_loss=size_penalty_loss * (size_penalty_scale * penalty_scale),
            smoothness_penalty_loss=smoothness_penalty
            * (smoothness_penalty_scale * penalty_scale),
            total_loss=total_loss,
            regularization=l2_norm_penalty_loss
            * (l2_norm_penalty_scale * penalty_scale),
        )

    return total_loss
