import torch
from psf_matching.utils import twodgauss_multimodal, twodgauss, convolve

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
    penalty = torch.sum((torch.tensor(dx_list) - dx_mean) ** 2) + torch.sum((torch.tensor(dy_list) - dy_mean) ** 2)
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
    sigma_size = sig_k1 ** 2 + sig_k2 ** 2
    # If no threshold provided, use adaptive threshold based on sigmas
    if threshold is None:
        # Start with base threshold that scales with average sigma
        avg_sigma = (sig_k1 + sig_k2) / 2.0
        threshold = max(1.0, avg_sigma)
    excess = torch.relu(sigma_size - threshold)
    return sigma_size + torch.log1p(excess) * alpha


def loss_function(psf1, psf2, cen, params, loss_tracker=None, noise_level1=torch.tensor(1e-3),
                  noise_level2=torch.tensor(1e-3), device='cpu', img_variance=1, n_pixels=1,
                  use_multimodal=False, n_components=2):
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
    noise_level1: torch.tensor
        Noise level of PSF 1
    noise_level2: torch.tensor
        Noise level of PSF 2
    use_multimodal: bool
        Whether to use multimodal Gaussian
    n_components: int
        Number of components in multimodal Gaussian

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

        # Extract parameters for kernel 1 (multimodal)
        k1_params = params[2:2 + param_offset]
        dx1_list = [k1_params[i * 5] for i in range(n_components)]
        dy1_list = [k1_params[i * 5 + 1] for i in range(n_components)]
        sig1_list = [k1_params[i * 5 + 2] for i in range(n_components)]
        q1_list = [k1_params[i * 5 + 3] for i in range(n_components)]
        pa1_list = [k1_params[i * 5 + 4] for i in range(n_components)]
        weight1_list = params[2 + param_offset:2 + param_offset + n_components]

        # Extract parameters for kernel 2 (multimodal)
        k2_params = params[2 + param_offset + n_components:2 + 2 * param_offset + n_components]
        dx2_list = [k2_params[i * 5] for i in range(n_components)]
        dy2_list = [k2_params[i * 5 + 1] for i in range(n_components)]
        sig2_list = [k2_params[i * 5 + 2] for i in range(n_components)]
        q2_list = [k2_params[i * 5 + 3] for i in range(n_components)]
        pa2_list = [k2_params[i * 5 + 4] for i in range(n_components)]
        weight2_list = params[2 + 2 * param_offset + n_components:2 + 2 * param_offset + 2 * n_components]

        # Create multimodal Gaussian kernels
        kernel1 = twodgauss_multimodal(dx1_list, dy1_list, sig1_list, q1_list, pa1_list,
                                       weight1_list, cen, device=device)
        kernel2 = twodgauss_multimodal(dx2_list, dy2_list, sig2_list, q2_list, pa2_list,
                                       weight2_list, cen, device=device)

        # Apply size penalty to each component
        size_penalty_loss = 0
        for i in range(n_components):
            size_penalty_loss += size_penalty(sig1_list[i], sig2_list[i])
        l2_norm_penalty_loss = l2_norm_penalty(dx1_list, dy1_list) + l2_norm_penalty(dx2_list, dy2_list)
    else:
        # Unpack parameters for Gaussian profile (original behavior)
        s1, o1, dx1, dy1, sig_k1, q1, pa_k1, sig_k2, q2, pa_k2 = params

        # Create Gaussian kernels
        kernel1 = twodgauss(dx1, dy1, sig_k1, q1, pa_k1, cen, device=device)
        kernel2 = twodgauss(0, 0, sig_k2, q2, pa_k2, cen, device=device)
        size_penalty_loss = size_penalty(sig_k1, sig_k2)
        l2_norm_penalty_loss = l2_norm_penalty(dx1, dy1)

    # Add image matching term but with small weight
    conv1 = s1 * convolve(psf1, kernel1) + o1
    conv2 = convolve(psf2, kernel2)
    # Calculate residual
    weighted_residual = (conv1 - conv2)
    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2) / (n_pixels * img_variance)
    smoothness_penalty = total_variation(kernel1) + total_variation(kernel2)
    penalty_scale = image_match_loss.detach()  # Only take scalar value, no gradient
    total_loss = image_match_loss

    size_penalty_scale = 0.1
    smoothness_penalty_scale = 0.2
    l2_norm_penalty_scale = 0.05
    # if len(loss_tracker.history['image_match_loss']) > 2:
    #     if abs(loss_tracker.history['image_match_loss'][-1] - loss_tracker.history['image_match_loss'][-2]) < 1e-2:
    #         size_penalty_scale = min(size_penalty_scale * 2, 5.0)  # If image match loss has converged then double size penalty scale
    total_loss += size_penalty_loss * (size_penalty_scale * penalty_scale)
    total_loss += smoothness_penalty * (smoothness_penalty_scale * penalty_scale)
    total_loss += l2_norm_penalty_loss * (l2_norm_penalty_scale * penalty_scale)
    # Track losses if tracker is provided
    if loss_tracker is not None:
        loss_tracker.update(
            image_match_loss= image_match_loss,
            size_penalty_loss= size_penalty_loss * (size_penalty_scale * penalty_scale),
            smoothness_penalty_loss = smoothness_penalty * (smoothness_penalty_scale * penalty_scale),
            total_loss=total_loss,
            regularization= l2_norm_penalty_loss * (l2_norm_penalty_scale * penalty_scale),
        )

    return total_loss