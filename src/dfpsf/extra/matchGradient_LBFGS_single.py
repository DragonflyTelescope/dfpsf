import numpy as np
import torch
from dfpsf.utils import convolve, twodgauss_np, twodgauss, get_device, deconvolve_psfs, torch_simple_fit_gaussian, fit_gaussian_to_psf



device = 'cpu'  # get_device()


def size_penalty(sig_k, threshold=1.0, alpha=2.0):
    """
    Threshold-based penalty for sigma values only.
    Grows exponentially when sigmas exceed the threshold.

    Args:
        sig_k: kernel size (torch.tensor)
        threshold: size threshold for sigmas (default: 1.0)
        alpha: controls how aggressively penalty grows above threshold (default: 2.0)
    """
    # Calculate base size using only sigma values
    sigma_size = sig_k ** 2

    # Calculate how much we exceed the threshold (if at all)
    excess = torch.relu(sigma_size - threshold)

    # Below threshold: return quadratic growth
    # Above threshold: add exponential penalty for excess
    return sigma_size + torch.exp(alpha * excess) - 1

def loss_function(psf1, psf2, cen, params, loss_tracker=None, device='cpu', img_variance=1, n_pixels=1,
                  use_multimodal=False, n_components=2):
    """
    Calculate the loss function with the appropriate penalties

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
        s, o = params[0], params[1]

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
        size_scale = 2e-2
        for i in range(n_components):
            size_penalty_loss += size_penalty(sig1_list[i], sig2_list[i])

    else:
        # Unpack parameters for Gaussian profile (original behavior)
        s, o, dx, dy, sig, q, pa = params

        # Create Gaussian kernels
        kernel1 = twodgauss(dx, dy, sig, q, pa, cen, device=device)
        size_penalty_loss = size_penalty(sig)

    # Add image matching term but with small weight
    conv1 = s * convolve(psf1, kernel1) + o

    # Calculate residual
    weighted_residual = (conv1 - psf2)

    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2) #/ (n_pixels * img_variance)


    size_scale = 2e-2

    total_loss = image_match_loss + size_scale * size_penalty_loss
    # print(f'image_match_loss: {image_match_loss}')
    # print(f'size_penalty_loss: {size_penalty_loss}')
    # print(f'total_loss: {total_loss}')

    return total_loss


def optimize(img1, img2, params_init, cen=3, num_steps=3):
    # Initialize parameters as before
    params_init = [float(p) for p in params_init]
    # Combine all parameters into a single tensor
    all_params = params_init
    params = torch.tensor(all_params, requires_grad=True, dtype=torch.float64)

    # Create LBFGS optimizermean
    optimizer = torch.optim.LBFGS([params],
                                  lr=0.1,  # Reduced from 1
                                  max_iter=5,  # Increased from 100
                                  max_eval=None,  # Remove max evaluations limit
                                  tolerance_grad=1e-9,  # More stringent from 1e-7
                                  tolerance_change=1e-11,  # More stringent from 1e-9
                                  history_size=100,  # Increased from 50
                                  line_search_fn='strong_wolfe'
                                  )

    best_loss = float('inf')
    best_params = all_params
    # Define closure function for LBFGS
    def closure():
        optimizer.zero_grad()
        # Unpack all parameters
        #dx, dy, sig, q, pa, s, o = params
        # Calculate loss
        loss = loss_function(img1, img2, cen, params)
        # Compute gradients
        loss.backward()
        #torch.nn.utils.clip_grad_norm_([params], max_norm=1.0)
        return loss

    # Optimization loop
    for step in range(num_steps):
        loss = optimizer.step(closure)

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_params = params.detach()

        if step % 10 == 0:
            print(f"Step {step}: Loss = {loss.item()}, Best = {best_loss}")

        # Check for convergence
        if step > 0 and abs(loss.item() - best_loss) < 1e-8:
            print('Converged!')
            break

    return best_params

def optimize_psf_LBFGS(psf1, psf2, cen=3):
    #k_init = deconvolve_psfs(psf1, psf2)
    dx, dy, sig, q, pa = torch_simple_fit_gaussian(psf2, cen, max_iter=3)
    # dx, dy, sig, q, pa = torch_simple_fit_gaussian(psf2, cen=cen, device=device)
    initial_pos = [1, 0, dx, dy, 10*sig, q, np.rad2deg(pa)]
    print(np.rad2deg(pa))
    optimal_params = optimize(img1=psf1, img2=psf2, params_init=initial_pos, cen=cen)
    return optimal_params

