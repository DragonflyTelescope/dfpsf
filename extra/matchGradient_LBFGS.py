import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from psf_matching.utils import convolve, twodgauss_np, twodgauss, get_device, fit_gaussian_to_psf, fit_gaussian_simple



device = get_device()


def size_penalty(sig_k1, sig_k2, threshold=1.0, alpha=2.0):
    """
    Threshold-based penalty for sigma values only.
    Grows exponentially when sigmas exceed the threshold.

    Args:
        sig_k1: kernel size 1 (torch.tensor)
        sig_k2: kernel size 2 (torch.tensor)
        threshold: size threshold for sigmas (default: 1.0)
        alpha: controls how aggressively penalty grows above threshold (default: 2.0)
    """
    # Calculate base size using only sigma values
    sigma_size = sig_k1 ** 2 + sig_k2 ** 2

    # Calculate how much we exceed the threshold (if at all)
    excess = torch.relu(sigma_size - threshold)

    # Below threshold: return quadratic growth
    # Above threshold: add exponential penalty for excess
    return sigma_size + torch.exp(alpha * excess) - 1

def loss_function(psf1, psf2, cen, dx1, dy1, sig1, q1, pa1, sig2, q2, pa2, s1, o1, full=True):
    # Image matching term with scale and offset
    kernel1 = twodgauss(dx1, dy1, sig1, q1, pa1, cen, device=device)
    kernel2 = twodgauss(0, 0, sig2, q2, pa2, cen, device=device)
    # Add image matching term but with small weight
    conv1 = s1 * convolve(psf1, kernel1) + o1
    conv2 = convolve(psf2, kernel2)
    # Don't add noise term because it will just inject numerical instability
    weighted_residual = (conv1 - conv2)
    n_pixels = torch.numel(weighted_residual)
    img_variance = torch.var(psf2)  # using img2 as reference since it's unscaled
    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2)
    size_penalty_loss = size_penalty(sig1, sig2)
    size_scale = 1e-1
    print(f"image_match_loss: {image_match_loss:.4f}")
    print(f"size_penalty_loss: {size_scale * size_penalty_loss:.4f}")
    total_loss = image_match_loss + size_scale * size_penalty_loss
    return total_loss


def optimize(img1, img2, params_init, cen=3, num_steps=100):
    # Initialize parameters as before
    params_init = [float(p) for p in params_init]
    # Combine all parameters into a single tensor
    all_params = params_init
    params = torch.tensor(all_params, requires_grad=True, dtype=torch.float32)

    # Create LBFGS optimizer
    optimizer = torch.optim.LBFGS([params],
                                  lr=0.001,  # Reduced from 1
                                  max_iter=100,  # Increased from 100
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
        dx1, dy1, sig1, q1, pa1, sig2, q2, pa2, s1, o1 = params
        # Calculate loss
        loss = loss_function(img1, img2, cen, dx1, dy1, sig1, q1, pa1,
                              sig2, q2, pa2, s1, o1)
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
    dx1, dy1, sig1, q1, pa1 = fit_gaussian_simple(psf2, cen, device)
    # Fit Gaussian to PSF1 for kernel2
    _, _, sig2, q2, pa2 = fit_gaussian_simple(psf1, cen, device)
    initial_pos = [dx1, dy1, sig1, q1, pa1, sig2, q2, pa2, 1, 0]
    optimal_params = optimize(img1=psf1, img2=psf2, params_init=initial_pos, cen=cen)
    return optimal_params


def main():
    psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=3), dtype=torch.float64, device=device)
    psf2 = torch.tensor(twodgauss_np(0, 0, 1., 1, 0, cen=3), dtype=torch.float64, device=device)
    cen = 3
    dx1, dy1, sig1, q1, pa1 = fit_gaussian_to_psf(psf2, cen, device)
    # Fit Gaussian to PSF1 for kernel2
    _, _, sig2, q2, pa2 = fit_gaussian_to_psf(psf1, cen, device)
    initial_pos = dx1, dy1, sig1, q1, pa1, sig2, q2, pa2, 1, 0
    optimal_params = optimize(img1=psf1, img2=psf2, params_init=initial_pos, cen=cen)
    def apply_convolutions(img1, img2, optimal_params):
        dx1, dy1, sig1, q1, pa1, sig2, q2, pa2, s1, o1 = np.array(optimal_params.detach().clone())
        cen = 3
        kernel1 = twodgauss_np(dx1, dy1, sig1, q1, pa1, cen)
        conv1 = s1 * convolve2d(img1, kernel1, mode='same') + o1

        kernel2 = twodgauss_np(0, 0, sig2, q2, pa2, cen)
        conv2 = convolve2d(img2, kernel2, mode='same')
        residual = conv1 - conv2


        fig, axs = plt.subplots(nrows=1, ncols= 7, figsize=(15, 5))


        axs[0].imshow(img1, cmap='gray', origin='lower')
        axs[0].set_title('Original image 1')

        axs[1].imshow(img2, cmap='gray', origin='lower')
        axs[1].set_title('Original image 2')

        axs[2].imshow(conv1, cmap='viridis', origin='lower')
        axs[2].set_title('Convolution 1')

        axs[3].imshow(conv2, cmap='viridis', origin='lower')
        axs[3].set_title('Convolution 2')

        res = axs[4].imshow(residual, cmap='plasma', origin='lower')
        axs[4].set_title('Residual')


        axs[5].imshow(kernel1, cmap='viridis', origin='lower')
        axs[5].set_title('Kernel 1')

        axs[6].imshow(kernel2, cmap='viridis', origin='lower')
        axs[6].set_title('Kernel 2')

        plt.tight_layout(rect=[0, 0, 0.95, 1])  # Avoid clipping the colorbar
        plt.show()

    apply_convolutions(psf1.cpu().numpy(), psf2.cpu().numpy(), optimal_params)

if __name__ == '__main__':
    main()