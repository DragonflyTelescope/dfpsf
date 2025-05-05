import os
import torch
import numpy as np
import random
from psf_matching.lossTracker import LossTracker
from psf_matching.utils import get_device, twodgauss, twodgauss_np, convolve, fit_gaussian_to_psf, \
    fit_multimodal_gaussian_to_psf, twodmoffat, twodgauss_multimodal
import logging
logger = logging.getLogger(__name__)
# device = get_device()
EPSILON = 1e-8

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
    else:
        # Unpack parameters for Gaussian profile (original behavior)
        s1, o1, dx1, dy1, sig_k1, q1, pa_k1, sig_k2, q2, pa_k2 = params

        # Create Gaussian kernels
        kernel1 = twodgauss(dx1, dy1, sig_k1, q1, pa_k1, cen, device=device)
        kernel2 = twodgauss(0, 0, sig_k2, q2, pa_k2, cen, device=device)
        size_penalty_loss = size_penalty(sig_k1, sig_k2)

    # Add image matching term but with small weight
    conv1 = s1 * convolve(psf1, kernel1) + o1
    conv2 = convolve(psf2, kernel2)
    # Calculate residual
    weighted_residual = (conv1 - conv2)
    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2) / (n_pixels * img_variance)
    size_scale = 1e-1
    total_loss = image_match_loss #+ size_scale * size_penalty_loss
    smoothness_penalty = total_variation(kernel1) + total_variation(kernel2)
    smoothness_weight = 5e-2
    #total_loss += smoothness_weight * smoothness_penalty
    l2_norm_penalty_loss = l2_norm_penalty(dx1_list, dy1_list) + l2_norm_penalty(dx2_list, dy2_list)
    #l2_norm_weight = 5e-3
    #total_loss += l2_norm_weight * l2_norm_penalty_loss
    penalty_scale = image_match_loss.detach()  # Only take scalar value, no gradient
    total_loss = image_match_loss
    total_loss += size_penalty_loss * (0.1 * penalty_scale)
    total_loss += smoothness_penalty * (0.2 * penalty_scale)
    total_loss += l2_norm_penalty_loss * (0.05 * penalty_scale)
    # Track losses if tracker is provided
    if loss_tracker is not None:
        loss_tracker.update(
            image_match_loss=image_match_loss,
            size_penalty_loss=size_scale * size_penalty_loss,
            smoothness_penalty_loss = smoothness_weight * smoothness_penalty,
            total_loss=total_loss,
            regularization=torch.tensor(0.0, device=device),
        )

    return total_loss


class LangevinOptimizer:
    """
    Class for Langevin Dynamics optimizer

    """

    def __init__(self, img1, img2, im1_noise, im2_noise, cen, n_steps=10000, step_size=2e-3, temperature=1e-2,
                 noise_scale=1e-2, verbose=True, use_multimodal=True, n_components=2, device='cpu'):
        """
        Initialize the optimizer

        Parameters
        ----------
        img1: torch.tensor
            Image or initial psf
        img2: torch.tensor
            Image or initial psf
        im1_noise: float
            Noise level of PSF 1
        im2_noise: float
            Noise level of PSF 2
        cen: int
            Center of Gaussian distribution
        n_steps: int
            Number of steps
        step_size: int
            Step size (learning rate)
        temperature: float
            Langevin temperature
        noise_scale: float
            Noise level in Langevin Optimizer
        verbose: bool
            Boolean determining outputs (default True)
        """
        self.img1 = img1.to(device)
        self.img2 = img2.to(device)
        self.img1_noise = torch.tensor(im1_noise, device=device)
        self.img2_noise = torch.tensor(im2_noise, device=device)
        self.cen = cen
        self.device = device
        self.n_steps = n_steps
        self.step_size = step_size
        self.initial_temperature = temperature
        self.min_temperature = 1e-4  # minimum temperature for LD
        self.temperature = temperature
        self.noise_scale = noise_scale
        self.cycle_length = torch.tensor(500, device=device)  # Length of annealing cycle
        self.bias_factor = 1
        self.smoothing_factor = 0.9
        self.G_alpha = 0.9
        self.verbose = verbose
        self.tracker = None  # LossTracker(loss_path="./runs")
        #if not os.path.isdir("./runs"):
        #    os.mkdir("./runs")

        self.use_multimodal = use_multimodal
        self.n_components = n_components

        # Parameter bounds
        if self.use_multimodal:
            # Create parameter bounds for multimodal Gaussian
            self.bounds = {
                's1': (0.01, 10),
                'o1': (-1, 1),
            }

            # Add bounds for each component in kernel 1
            for i in range(n_components):
                self.bounds.update({
                    f'dx1_{i}': (-2.5, 2.5),
                    f'dy1_{i}': (-2.5, 2.5),
                    f'sig_k1_{i}': (0.1, 2.0),
                    f'q1_{i}': (0.3, 1.2),
                    f'pa_k1_{i}': (0.0, 360.0),
                    f'weight1_{i}': (0.01, 1.0),
                })

            # Add bounds for each component in kernel 2
            for i in range(n_components):
                self.bounds.update({
                    f'dx2_{i}': (-2.5, 2.5),
                    f'dy2_{i}': (-2.5, 2.5),
                    f'sig_k2_{i}': (0.1, 2.0),
                    f'q2_{i}': (0.3, 1.2),
                    f'pa_k2_{i}': (0.0, 360.0),
                    f'weight2_{i}': (0.01, 1.0),
                })
        else:
            self.bounds = {
                's1': (0.01, 10),
                'o1': (-1, 1),
                'dx1': (-2.5, 2.5),
                'dy1': (-2.5, 2.5),
                # Kernel 1
                'sig_k1': (0.1, 2.0),
                'q1': (0.3, 1.2),
                'pa_k1': (0.0, 360.0),
                # Kernel 2
                'sig_k2': (0.1, 2.0),
                'q2': (0.3, 1.2),
                'pa_k2': (0.0, 360.0)
            }

        # Precompute constant values
        self.img_variance = torch.var(self.img2)
        self.n_pixels = torch.numel(self.img1)

    def initialize_parameters(self):
        """
        Initialize the parameters to a simple Gaussian distribution with no ellipticity

        Returns
        -------
        parameters: torch.tensor
            Initialized parameters
        """

        if self.use_multimodal:
            # Fit multimodal Gaussian to PSFs for initialization
            dx1_list, dy1_list, sig1_list, q1_list, pa1_list, weight1_list = fit_multimodal_gaussian_to_psf(
                self.img2, self.cen, n_components=self.n_components, device=self.device)

            dx2_list, dy2_list, sig2_list, q2_list, pa2_list, weight2_list = fit_multimodal_gaussian_to_psf(
                self.img1, self.cen, n_components=self.n_components, device=self.device)

            # Combine all parameters into a flat list
            params_list = [1.0, 0.0]  # s1, o1

            # Add kernel 1 parameters
            for i in range(self.n_components):
                params_list.extend([dx1_list[i], dy1_list[i], sig1_list[i], q1_list[i], pa1_list[i]])

            # Add kernel 1 weights
            params_list.extend(weight1_list)

            # Add kernel 2 parameters
            for i in range(self.n_components):
                params_list.extend([dx2_list[i], dy2_list[i], sig2_list[i], q2_list[i], pa2_list[i]])

            # Add kernel 2 weights
            params_list.extend(weight2_list)

            # Convert to tensor
            params = torch.tensor(params_list, dtype=torch.float32, requires_grad=True, device=self.device)

            # Update bounds based on initial values (optional)
            for i in range(self.n_components):
                self.bounds[f'sig_k1_{i}'] = (self.bounds[f'sig_k1_{i}'][0], float(sig1_list[i] * 2))
                self.bounds[f'sig_k2_{i}'] = (self.bounds[f'sig_k2_{i}'][0], float(sig2_list[i] * 2))

            return params

        else:  # Normal single 2dgaussian
            # Fit Gaussian to PSF2 for kernel1
            _, _, sig1, q1, pa1 = fit_gaussian_to_psf(self.img2, self.cen, self.device)

            # Fit Gaussian to PSF1 for kernel2
            _, _, sig2, q2, pa2 = fit_gaussian_to_psf(self.img1, self.cen, self.device)
            params = torch.tensor([
                1, 0,  # s1, o1
                0, 0,  # dx, dy
                sig1, q1, pa1,
                sig2, q2, pa2
            ], dtype=torch.float32, requires_grad=True, device=self.device)

            # update bounds based off sigma values
            self.bounds['sig_k1'] = (self.bounds['sig_k1'][0], sig1)
            self.bounds['sig_k2'] = (self.bounds['sig_k2'][0], sig2)

        return params

    def apply_bounds(self, params):
        """
        Apply constraints:
        1. position angle must be within 360 degrees
        2. bounds defined in __init__ for each parameter

        Parameters
        ----------
        params: torch.tensor
            initial parameters

        Returns
        -------
        constrained parameters: torch.tensor

        """
        if self.use_multimodal:
            # Create parameter names list for multimodal Gaussian
            names = ['s1', 'o1']

            # Add names for kernel 1 parameters
            for i in range(self.n_components):
                names.extend([f'dx1_{i}', f'dy1_{i}', f'sig_k1_{i}', f'q1_{i}', f'pa_k1_{i}'])

            # Add names for kernel 1 weights
            for i in range(self.n_components):
                names.append(f'weight1_{i}')

            # Add names for kernel 2 parameters
            for i in range(self.n_components):
                names.extend([f'dx2_{i}', f'dy2_{i}', f'sig_k2_{i}', f'q2_{i}', f'pa_k2_{i}'])

            # Add names for kernel 2 weights
            for i in range(self.n_components):
                names.append(f'weight2_{i}')
        else:
            names = ['s1', 'o1', 'dx1', 'dy1',
                     'sig_k1', 'q1', 'pa_k1',
                     'sig_k2', 'q2', 'pa_k2']

        constrained_params = []
        for param, name in zip(params, names):
            if 'pa' in name:
                # Handle position angles differently
                constrained = (torch.atan2(torch.sin(param), torch.cos(param)) + np.pi) * 360 / np.pi
            elif 'weight' in name:
                # Sigmoid bound for weights
                lower, upper = self.bounds[name]
                range_size = upper - lower
                constrained = lower + range_size * torch.sigmoid(param)
            else:
                # Regular sigmoid bounds for other parameters
                lower, upper = self.bounds[name]
                range_size = upper - lower
                constrained = lower + range_size * torch.sigmoid(param)
            constrained_params.append(constrained)
        # Special handling for weights: normalize them to sum to 1 within each kernel
        if self.use_multimodal:
            # Get the indices for weights in each kernel
            weight1_start = 2 + 5 * self.n_components
            weight1_end = weight1_start + self.n_components
            weight2_start = 2 + 2 * 5 * self.n_components + self.n_components
            weight2_end = weight2_start + self.n_components

            # Normalize weights for kernel 1
            weight1_sum = sum(constrained_params[weight1_start:weight1_end])
            for i in range(weight1_start, weight1_end):
                constrained_params[i] = constrained_params[i] / weight1_sum

            # Normalize weights for kernel 2
            weight2_sum = sum(constrained_params[weight2_start:weight2_end])
            for i in range(weight2_start, weight2_end):
                constrained_params[i] = constrained_params[i] / weight2_sum
        params = torch.stack(constrained_params)
        return params

    def get_temperature(self, step, cycle_length=None):
        """
        Calculate temperature using cosine annealing for Langevin dynamics

        Parameters
        ----------
        step: int
            Current step
        cycle_length: int
            Length of cosine annealing cycle

        Returns
        -------
        temperature: float
            Current temperature
        """
        if cycle_length is None:
            cycle_length = self.cycle_length

        # Overall decay
        base_temp = self.initial_temperature * (0.99 ** (step // 100))
        # Add cyclic component
        cycle_step = step % cycle_length
        cos_factor = 0.5 * (1 + torch.cos(torch.pi * cycle_step / cycle_length))
        temp_range = base_temp - self.min_temperature

        return self.min_temperature + temp_range * cos_factor

    def optimize(self):
        """
        Run Langevin optimization using the Adam optimizer with early stopping and recovery.

        Returns
        -------
        best_params: torch.tensor
            List of best parameter values
        best_loss: float
            Best loss value
        """
        params = self.initialize_parameters()
        optimizer = torch.optim.Adam([params],
                                     lr=self.step_size,  # keep your current step size initially
                                     betas=(0.9, 0.999),  # default momentum parameters
                                     eps=1e-8)  # slightly larger eps for stability
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=8000,  # Same less aggressive settings
            T_mult=2,
            eta_min=1e-5
        )
        # Initialization
        best_loss = float('inf')
        best_params = None
        recovery_threshold = 1.5  # if loss is 50% higher than best, reset
        steps_since_best = 0
        max_steps_recovery = 100  # wait this many steps before trying recovery

        # **Early stopping parameters**
        patience = 2000  # Stop if no improvement
        min_delta = 1e-8  # Minimum required improvement in loss
        steps_since_improvement = 0  # Counter for early stopping
        G = torch.zeros_like(params)  # Accumulated squared gradients
        momentum = torch.zeros_like(params)  # Initialize Momentum

        # Go through number of steps
        for step in range(self.n_steps):
            optimizer.zero_grad()
            # Unpack both returns from apply_bounds
            constrained_params = self.apply_bounds(params)
            loss = loss_function(
                psf1=self.img1, psf2=self.img2, cen=self.cen,
                params=constrained_params,
                loss_tracker=self.tracker,
                noise_level1=self.img1_noise, noise_level2=self.img2_noise,
                device=self.device,
                img_variance=self.img_variance, n_pixels=self.n_pixels,
                use_multimodal=self.use_multimodal,
                n_components=self.n_components
            )
            if torch.isnan(loss):  # Check for NaN
                print(f"NaN loss at step {step}")
                print("Parameters:", constrained_params)
                break
            loss.backward()  # Back propogation
            torch.nn.utils.clip_grad_norm_([params], max_norm=1)  # Clip gradients
            self.temperature = self.get_temperature(step, self.cycle_length)

            # Momentum
            with torch.no_grad():
                G = self.G_alpha * G + (1 - self.G_alpha) * (params.grad ** 2)
                # Calculate precondition matrix (diagonal approximation)
                preconditioner = (1.0 / (torch.sqrt(G) + EPSILON)).to(device=self.device)
                # Store the current gradient for momentum calculation
                current_grad = params.grad.clone()
                noise = torch.randn_like(params) * torch.sqrt(
                    2 * self.temperature * self.step_size * preconditioner) * self.noise_scale
                params.grad = preconditioner * params.grad
                # params.grad -= momentum  # include momentum in SGLD equation
                params.grad += noise / self.step_size  # Include noise term in SGLD equation
                momentum = self.smoothing_factor * momentum + (
                            1 - self.smoothing_factor) * preconditioner * current_grad  # Calculate momentum for next step

            optimizer.step()  # Update parameters
            scheduler.step()
            current_loss = loss.item()
            # **Early Stopping Logic**
            if best_loss - current_loss > min_delta:
                best_loss = current_loss
                best_params = constrained_params.detach().clone()
                steps_since_best = 0
                steps_since_improvement = 0  # Reset early stopping counter
            else:
                steps_since_best += 1
                steps_since_improvement += 1  # Increase early stopping counter
            # Check for improvement
            if current_loss < best_loss:
                best_loss = current_loss
                best_params = constrained_params.detach().clone()
                steps_since_best = 0
            else:
                steps_since_best += 1
                # Check if we need recovery
                if (steps_since_best > max_steps_recovery and
                        loss.item() > best_loss * recovery_threshold):
                    # Reset to best parameters
                    params.data = best_params.clone()
                    optimizer = torch.optim.Adam([params], lr=self.step_size, betas=(0.9, 0.999), eps=1e-7)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=1000, T_mult=2, eta_min=1e-5
                    )
                    steps_since_best = 0  # Reset counter
            # **Early Stopping Condition**
            if steps_since_improvement > patience:
                logger.info(f"Early stopping at step {step}: No improvement for {patience} steps")
                break
            if (step + 1) % 1000 == 0 and self.verbose:
                logger.info(f"Step {step + 1}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}")
                print(f"Step {step + 1}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}")
        # After optimization, save the results
        # self.tracker.save_to_csv(f'{self.tracker.loss_path}/loss_history_{self.tracker.timestamp}.csv')
        # self.tracker.plot_losses(save_path=f'{self.tracker.loss_path}/loss_evolution.png')
        return best_params, best_loss


def optimize_psf_langevin(img1, img2, img1_noise=1e-8, img2_noise=1e-8, cen=None, n_steps=1000,
                          use_multimodal=False, n_components=2, device='cpu', verbose=True, seed=None):
    """
    Wrapper function for easy use of Langevin optimization

    Parameters
    ----------
    img1 : torch.Tensor
        The source image to be convolved.
    img2 : torch.Tensor
        The target image to match after convolution.
    img1_noise : float, optional
        Estimated noise level in `img1` for loss regularization (default: 1e-8).
    img2_noise : float, optional
        Estimated noise level in `img2` for loss regularization (default: 1e-8).
    cen : int, optional
        Center index of the kernel grid. If None, it is inferred from the input image shapes.
    n_steps : int, optional
        Number of Langevin optimization steps to perform (default: 1000).
    use_multimodal : bool, optional
        Whether to use a multimodal (multi-Gaussian) PSF model (default: False).
    n_components : int, optional
        Number of Gaussian components to use if `use_multimodal=True` (default: 2).
    device : str or torch.device, optional
        Device to perform computation on (e.g., 'cpu' or 'cuda') (default: 'cpu').
    verbose : bool, optional
        If True, prints progress during optimization (default: True).
    seed : int, optional
        Random seed for reproducibility. If None, randomness is uncontrolled (default: None).

    Returns
    -------
    best_params : list
        List of parameters (e.g., dx, dy, sigma, q, pa, weights) that yielded the lowest loss.
    best_loss : float
        Final loss value corresponding to the best parameters.
    """
    if cen is None:
        # Center should be half the size (minus 0.5 for 0-indexing)
        cen = max(img1.shape[0], img2.shape[0]) // 2
        # Set seed for reproducibility if provided
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    optimizer = LangevinOptimizer(img1, img2, img1_noise, img2_noise, cen, n_steps,
                                  use_multimodal=use_multimodal,
                                  n_components=n_components,
                                  device=device, verbose=verbose
                                  )
    best_params, best_loss = optimizer.optimize()
    return best_params, best_loss


def main():
    """
    Run simple test for profiling purposes
    """
    size = 3  # size of psf image == 2 * size
    noise_level = 1e-3  # Adjust this value to control noise amount
    device = 'cpu'  # Set to 'cpu' explicitly

    psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float64, device=device)
    noise1 = noise_level * torch.randn_like(psf1)
    psf1 = psf1 + noise1
    psf2 = torch.tensor(twodgauss_np(0, 0, 1., 1, 0, cen=size), dtype=torch.float64, device=device)
    noise2 = noise_level * torch.randn_like(psf2)
    psf2 = psf2 + noise2

    best_params = optimize_psf_langevin(psf1, psf2, img1_noise=noise_level, img2_noise=noise_level, n_steps=1000,
                                        device=device)
    return best_params


if __name__ == "__main__":
    import torch.profiler

    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
            profile_memory=True
    ) as prof:
        main()