import os
import torch
import numpy as np

from psf_matching.lossTracker import LossTracker
from psf_matching.utils import get_device, twodgauss, twodgauss_np, convolve, fit_gaussian_to_psf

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

def loss_function(psf1, psf2, cen, params, loss_tracker=None, noise_level1=torch.tensor(1e-3), noise_level2=torch.tensor(1e-3), device='cpu'):
    """
    Calculate the loss function with the appropriate penalities

    Args:
        psf1: PSF 1 (torch.tensor)
        psf2: PSF 2 (torch.tensor)
        cen: center of Gaussian distribution
        params: parameters of the kernels (torch.tensor)
        noise_level1: noise level of PSF 1 (torch.tensor)
        noise_level2: noise level of PSF 2 (torch.tensor)

    Returns:
        log_likelihood: log likelihood function
    """
    # Unpack parameters
    s1, o1, dx1, dy1, sig_k1, q1, pa_k1, sig_k2, q2, pa_k2 = params
    # Image matching term with scale and offset
    kernel1 = twodgauss(dx1, dy1, sig_k1, q1, pa_k1, cen, device=device)
    kernel2 = twodgauss(0, 0, sig_k2, q2, pa_k2, cen, device=device)
    # Add image matching term but with small weight
    conv1 = s1*convolve(psf1, kernel1)+o1
    conv2 = convolve(psf2, kernel2)
     # Don't add noise term because it will just inject numerical instability
    weighted_residual = (conv1 - conv2)
    n_pixels = torch.numel(weighted_residual)
    img_variance = torch.var(psf2)  # using img2 as reference since it's unscaled
    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2) / (n_pixels * img_variance)
    size_penalty_loss = size_penalty(sig_k1, sig_k2)
    size_scale = 1e-2

    total_loss = image_match_loss + size_scale*size_penalty_loss

    # Track losses if tracker is provided
    if loss_tracker is not None:
        loss_tracker.update(
            image_match_loss=image_match_loss,
            size_penalty_loss=size_scale * size_penalty_loss,
            total_loss=total_loss,
            regularization=torch.tensor(0.0),
        )

    return total_loss


class LangevinOptimizer:
    """
    Class for Langevin Dynamics optimizer

    """
    def __init__(self, img1, img2, im1_noise, im2_noise, cen=7, n_steps=10000, step_size=1e-3, temperature=1e-2, noise_scale=1e-2, verbose=True):
        """
        Initialize the optimizer
        Args:
            img1: image or initial psf (torch.tensor)
            img2: image or initial psf (torch.tensor)
            im1_noise: noise level of PSF 1 (float)
            im2_noise: noise level of PSF 2 (float)
            cen: center of Gaussian distribution
            n_steps: number of steps
            step_size: step size (learning rate)
            temperature: Langevin temperature
            noise_scale: noise level in Langevin Optimizer
            verbose: boolean determining outputs (default True)
        """
        self.img1 = img1
        self.img2 = img2
        self.img1_noise = torch.tensor(im1_noise)
        self.img2_noise = torch.tensor(im2_noise)
        self.cen = cen
        self.n_steps = n_steps
        self.step_size = step_size
        self.initial_temperature = temperature
        self.min_temperature = 1e-4  # minimum temperature for LD
        self.temperature = temperature
        self.noise_scale = noise_scale
        self.cycle_length = torch.tensor(500)  # Length of annealing cycle
        self.verbose = verbose
        self.tracker = LossTracker(loss_path="runs")
        if not os.path.isdir("runs"):
            os.mkdir("runs")


        # Parameter bounds
        self.bounds = {
            's1': (0.01, 10),
            'o1': (-1, 1),
            'dx1': (-2.5, 2.5),
            'dy1': (-2.5, 2.5),
            # Kernel 1
            'sig_k1': (0.01, 1.0),
            'q1': (0.01, 1.0),
            'pa_k1': (0.0, 360.0),
            # Kernel 2
            'sig_k2': (0.01, 1.0),
            'q2': (0.01, 1.0),
            'pa_k2': (0.0, 360.0)
        }



    def initialize_parameters(self):
        """
        Initialize the parameters to a simple Gaussian distribution with no ellipticity
        Returns:
            parameters (torch.tensor)
        """
        # Fit Gaussian to PSF2 for kernel1
        dx1, dy1, sig1, q1, pa1 = fit_gaussian_to_psf(self.img2, self.cen, device)

        # Fit Gaussian to PSF1 for kernel2
        _, _, sig2, q2, pa2 = fit_gaussian_to_psf(self.img1, self.cen, device)


        params = torch.tensor([
            1, 0,  # s1, o1
            dx1, dy1,
            sig1, q1, pa1,
            sig2, q2, pa2
        ], dtype=torch.float32, requires_grad=True, device=device)

        # update bounds based off sigma values
        self.bounds['sig_k1'] = (self.bounds['sig_k1'][0], sig1)
        self.bounds['sig_k2'] = (self.bounds['sig_k2'][0], sig2)

        return params


    def apply_bounds(self, params):
        """
        Apply constraints:
        1. position angle must be within 360 degrees
        2. bounds defined in __init__ for each parameter

        Args:
            params: initial parameters (torch.tensor)

        Returns:
            constrained parameters (torch.tensor)
        """
        names = ['s1','o1', 'dx1', 'dy1',
                 'sig_k1', 'q1', 'pa_k1',
                 'sig_k2', 'q2', 'pa_k2']

        constrained_params = []
        for param, name in zip(params, names):
            if 'pa' in name:
                # Handle position angles differently
                constrained = (torch.atan2(torch.sin(param), torch.cos(param)) + np.pi) * 360 / np.pi
            else:
                # Regular sigmoid bounds for other parameters
                lower, upper = self.bounds[name]
                range_size = upper - lower
                constrained = lower + range_size * torch.sigmoid(param)
            constrained_params.append(constrained)

        params = torch.stack(constrained_params)
        return params

    def get_temperature(self, step, cycle_length=torch.tensor(500)):
        # Overall decay
        base_temp = self.initial_temperature * (0.99 ** (step // 100))
        # Add cyclic component
        cycle_step = step % cycle_length
        cos_factor = 0.5 * (1 + torch.cos(torch.pi * cycle_step / cycle_length))
        temp_range = base_temp - self.min_temperature

        return self.min_temperature + temp_range * cos_factor

    def optimize(self):
        """
        Run Langevin optimization using Adam

        Returns:
            best_params (torch.tensor)
            best_loss (float)
        """
        params = self.initialize_parameters()
        optimizer = torch.optim.Adamax([params],
                                     lr=self.step_size,  # keep your current step size initially
                                     betas=(0.9, 0.999),  # default momentum parameters
                                     eps=1e-8)  # slightly larger eps for stability
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cycle_length,  # cycle length
            eta_min=1e-6  # minimum learning rate
        )
        # Initialization
        best_loss = float('inf')
        best_params = None
        recovery_threshold = 1.5  # if loss is 50% higher than best, reset
        steps_since_best = 0
        max_steps_recovery = 100  # wait this many steps before trying recovery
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
                device=device
            )
            if torch.isnan(loss):  # Check for NaN
                print(f"NaN loss at step {step}")
                print("Parameters:", constrained_params)
                break
            loss.backward()  # Back propogation
            torch.nn.utils.clip_grad_norm_([params], max_norm=1)  # Clip gradients
            noise = torch.randn_like(params) * np.sqrt(2 * self.temperature * self.step_size) * self.noise_scale
            self.temperature = self.get_temperature(step, self.cycle_length)
            with torch.no_grad():
                params.grad += noise / self.step_size
            optimizer.step()  # Update parameters
            scheduler.step()
            current_loss = loss.item()
            # Check for improvement
            if current_loss < best_loss:
                best_loss = current_loss
                best_params = constrained_params.detach().clone()
                steps_since_best = 0
            else:
                steps_since_best += 1
                # Check if we need recovery
                if (steps_since_best > max_steps_recovery and
                        loss > best_loss * recovery_threshold):
                    # Reset to best parameters
                    params.data = best_params.clone()
                    # Optionally reset optimizer state
                    optimizer = torch.optim.Adam([params], lr=self.step_size, betas=(0.9, 0.999), eps=1e-7)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                                            T_max=250,  # cycle length
                                                                            eta_min=1e-6  # minimum learning rate
                                                                            )
                    steps_since_best = 0
            if step % 100 == 0 and self.verbose:
                print(f"Step {step}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}")
        # After optimization, save the results
        self.tracker.save_to_csv(f'{self.tracker.loss_path}/loss_history_{self.tracker.timestamp}.csv')
        # Optionally create a static plot
        self.tracker.plot_losses(save_path=f'{self.tracker.loss_path}/loss_evolution.png')
        return best_params, best_loss


def optimize_psf_langevin(img1, img2, img1_noise=1e-8, img2_noise=1e-8, cen=7, n_steps=1000):
    """Wrapper function for easy use"""
    optimizer = LangevinOptimizer(img1.to(device), img2.to(device), img1_noise, img2_noise, cen, n_steps)
    best_params, best_loss = optimizer.optimize()
    return best_params, best_loss



def main():
    """
    Run simple test for profiling purposes
    """
    size = 7  # size of psf image == 2 * size
    noise_level = 1e-3  # Adjust this value to control noise amount

    psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float64)
    noise1 = noise_level * torch.randn_like(psf1)
    psf1 = psf1 + noise1
    psf2 = torch.tensor(twodgauss_np(0, 0, 1., 1, 0, cen=size), dtype=torch.float64)
    noise2 = noise_level * torch.randn_like(psf2)
    psf2 = psf2 + noise2

    best_params = optimize_psf_langevin(psf1, psf2, img1_noise=noise_level, img2_noise=noise_level, n_steps=1000)
    return best_params

if __name__ == "__main__":
    import torch.profiler

    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True
    ) as prof:
        main()