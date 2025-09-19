import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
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

def loss_function(psf1, psf2, cen, dx, dy, sig, q, pa, s, o):
    # Image matching term with scale and offset
    kernel1 = twodgauss(dx, dy, sig, q, pa, cen, device=device)
    # Add image matching term but with small weight
    conv1 = s * convolve(psf1, kernel1) #+ o
    # Don't add noise term because it will just inject numerical instability
    weighted_residual = (conv1 - psf2)
    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2)
    total_loss = image_match_loss
    return total_loss


def optimize(img1, img2, params_init, cen=3, num_steps=3):
    # Initialize parameters as before
    params_init = [float(p) for p in params_init]
    # Combine all parameters into a single tensor
    all_params = params_init
    params = torch.tensor(all_params, requires_grad=True, dtype=torch.float64)

    # Create LBFGS optimizermean
    optimizer = torch.optim.LBFGS([params],
                                  lr=0.001,  # Reduced from 1
                                  max_iter=3,  # Increased from 100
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
        dx, dy, sig, q, pa, s, o = params
        # Calculate loss
        loss = loss_function(img1, img2, cen, dx, dy, sig, q, pa, s, o)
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
    initial_pos = [dx, dy, sig, q, pa, 1, 0]
    optimal_params = optimize(img1=psf1, img2=psf2, params_init=initial_pos, cen=cen)
    return optimal_params

