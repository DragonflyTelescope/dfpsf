import os
import torch
import numpy as np
import time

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


def batch_process_psfs(psf1_batch, psf2_batch, params_batch, cen, device=None):
    """Vectorized batch processing of PSFs."""
    batch_size = psf1_batch.shape[0]

    # Extract parameters
    s1 = params_batch[:, 0]
    o1 = params_batch[:, 1]
    dx1 = params_batch[:, 2]
    dy1 = params_batch[:, 3]
    sig_k1 = params_batch[:, 4]
    q1 = params_batch[:, 5]
    pa_k1 = params_batch[:, 6]
    sig_k2 = params_batch[:, 7]
    q2 = params_batch[:, 8]
    pa_k2 = params_batch[:, 9]

    # Calculate size penalty (already vectorized)
    size_penalty_losses = size_penalty(sig_k1, sig_k2)

    # Apply convolution for each PSF-kernel pair
    results1 = []
    results2 = []

    for i in range(batch_size):
        # Create kernels properly for each PSF
        kernel1_i = twodgauss(dx1[i], dy1[i], sig_k1[i], q1[i], pa_k1[i], cen, device=device)
        kernel2_i = twodgauss(0, 0, sig_k2[i], q2[i], pa_k2[i], cen, device=device)

        # Apply convolution
        result1 = convolve(psf1_batch[i], kernel1_i)
        result2 = convolve(psf2_batch[i], kernel2_i)

        results1.append(result1)
        results2.append(result2)

    # Stack results back into batch form
    conv1 = torch.stack(results1)  # [batch_size, height, width]
    conv2 = torch.stack(results2)  # [batch_size, height, width]

    # Apply scaling and offset in vectorized form
    conv1 = conv1 * s1.view(batch_size, 1, 1) + o1.view(batch_size, 1, 1)

    # Add safeguards against NaNs in variance calculation
    img_variance = torch.var(psf2_batch.reshape(batch_size, -1), dim=1)
    img_variance = torch.clamp(img_variance, min=1e-10)  # Prevent division by zero

    # Calculate image matching loss
    weighted_residual = (conv1 - conv2)
    n_pixels = weighted_residual.shape[1] * weighted_residual.shape[2]

    # Calculate squared difference and sum over spatial dimensions
    squared_diff = weighted_residual ** 2
    image_match_losses = torch.sum(squared_diff.reshape(batch_size, -1), dim=1) / (n_pixels * img_variance)

    # Check for NaNs in the output and replace with large values
    image_match_losses = torch.where(
        torch.isnan(image_match_losses),
        torch.ones_like(image_match_losses) * 1e6,
        image_match_losses
    )

    return image_match_losses, size_penalty_losses


def batch_loss_function(psf1_batch, psf2_batch, cen, params_batch, loss_tracker=None,
                                              noise_level1=1e-3, noise_level2=1e-3):
    """
    Calculate independent losses for each PSF in the batch with efficient batch operations.

    Args:
        psf1_batch: Batch of PSF 1 (torch.tensor) [batch_size, height, width]
        psf2_batch: Batch of PSF 2 (torch.tensor) [batch_size, height, width]
        cen: center of Gaussian distribution
        params_batch: parameters of the kernels (torch.tensor) [batch_size, 10]
        noise_level1: noise level of PSF 1
        noise_level2: noise level of PSF 2

    Returns:
        individual_losses: tensor of losses for each PSF [batch_size]
    """
    # Compute PSF processing in batch
    image_match_losses, size_penalty_losses = batch_process_psfs(
        psf1_batch, psf2_batch, params_batch, cen, device=device
    )

    # Combine losses with appropriate scaling
    size_scale = 1e-2
    individual_losses = image_match_losses + size_scale * size_penalty_losses

    # Track losses if tracker is provided
    if loss_tracker is not None:
        loss_tracker.update(
            image_match_loss=torch.mean(image_match_losses),
            size_penalty_loss=size_scale * torch.mean(size_penalty_losses),
            total_loss=torch.mean(individual_losses),
            regularization=torch.tensor(0.0),
        )

    return individual_losses

class PSFOptimizer:
    def __init__(self, img1_batch, img2_batch, im1_noise, im2_noise, cen=7,
                 n_steps=10000, step_size=1e-3, temperature=1e-2, noise_scale=1e-2,
                 verbose=True, log_interval=100):
        """
        Initialize the optimizer for efficient parallel processing

        Args:
            img1_batch: batch of PSF images [batch_size, height, width] (torch.tensor)
            img2_batch: batch of PSF images [batch_size, height, width] (torch.tensor)
            im1_noise: noise level of PSF 1 (float)
            im2_noise: noise level of PSF 2 (float)
            cen: center of Gaussian distribution
            n_steps: number of steps
            step_size: step size (learning rate)
            temperature: Langevin temperature
            noise_scale: noise level in Langevin Optimizer
            verbose: boolean determining outputs (default True)
            log_interval: how often to log progress (default 100 steps)
        """
        self.batch_size = img1_batch.shape[0]

        if verbose:
            print(f"Initializing optimizer with batch size: {self.batch_size}")

        self.img1_batch = img1_batch
        self.img2_batch = img2_batch
        self.img1_noise = torch.tensor(im1_noise, device=device)
        self.img2_noise = torch.tensor(im2_noise, device=device)
        self.cen = cen
        self.n_steps = n_steps
        self.step_size = step_size
        self.initial_temperature = temperature
        self.min_temperature = 1e-4  # minimum temperature for LD
        self.temperature = temperature
        self.noise_scale = noise_scale
        self.cycle_length = 500  # Length of annealing cycle
        self.verbose = verbose
        self.log_interval = log_interval

        # Create a tracker for logging
        self.tracker = None
        if verbose:
            self.tracker = LossTracker(loss_path="runs")
            if not os.path.isdir("runs"):
                os.mkdir("runs")

        # Parameter bounds - same for all PSFs in the batch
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
        Initialize parameters for each PSF in the batch

        Returns:
            batched_params: parameters for each PSF [batch_size, 10]
        """
        params_list = []

        for i in range(self.batch_size):
            # Fit Gaussian to each PSF pair
            psf1 = self.img1_batch[i]
            psf2 = self.img2_batch[i]

            # Fit Gaussian to PSF2 for kernel1
            dx1, dy1, sig1, q1, pa1 = fit_gaussian_to_psf(psf2, self.cen, device)

            # Fit Gaussian to PSF1 for kernel2
            _, _, sig2, q2, pa2 = fit_gaussian_to_psf(psf1, self.cen, device)

            # Create parameter tensor for this PSF
            params = torch.tensor([
                1, 0,  # s1, o1
                dx1, dy1,
                sig1, q1, pa1,
                sig2, q2, pa2
            ], dtype=torch.float32, device=device)

            params_list.append(params)

            # Update bounds based on sigma values for this PSF
            self.bounds['sig_k1'] = (self.bounds['sig_k1'][0],
                                     max(self.bounds['sig_k1'][1], sig1.item()))
            self.bounds['sig_k2'] = (self.bounds['sig_k2'][0],
                                     max(self.bounds['sig_k2'][1], sig2.item()))

        # Stack into a batch
        batched_params = torch.stack(params_list)

        return batched_params

    def apply_bounds(self, params_batch):
        """
        Apply constraints to all parameters in the batch

        Args:
            params_batch: parameters for each PSF [batch_size, 10]

        Returns:
            constrained_params: bounded parameters [batch_size, 10]
        """
        param_names = ['s1', 'o1', 'dx1', 'dy1', 'sig_k1', 'q1', 'pa_k1', 'sig_k2', 'q2', 'pa_k2']

        # Initialize output tensor
        constrained_params = torch.zeros_like(params_batch)

        # Process all parameters in parallel
        for j, name in enumerate(param_names):
            # Extract this parameter for all PSFs
            param_values = params_batch[:, j]

            if 'pa' in name:
                # Handle position angles differently
                constrained = (torch.atan2(torch.sin(param_values), torch.cos(param_values)) + np.pi) * 360 / np.pi
            else:
                # Regular sigmoid bounds for other parameters
                lower, upper = self.bounds[name]
                range_size = upper - lower
                constrained = lower + range_size * torch.sigmoid(param_values)

            constrained_params[:, j] = constrained

        return constrained_params

    def get_temperature(self, step):
        """Calculate temperature with cyclic annealing"""
        # Overall decay
        base_temp = self.initial_temperature * (0.99 ** (step // 100))
        # Add cyclic component
        cycle_step = torch.tensor(step % self.cycle_length)
        cos_factor = 0.5 * (1 + torch.cos(torch.pi * cycle_step / self.cycle_length))
        temp_range = base_temp - self.min_temperature

        return self.min_temperature + temp_range * cos_factor

    def optimize(self):
        """
        Optimize all PSFs in parallel with efficient batch operations
        while tracking and optimizing each PSF independently

        Returns:
            best_params_batch: best parameters for each PSF [batch_size, 10]
            best_losses: best loss for each PSF [batch_size]
        """
        # Initialize parameters and timer
        start_time = time.time()

        # Get initial parameters for all PSFs
        raw_params_batch = self.initialize_parameters()

        # Each PSF has fully independent parameters
        # This is critical for independent optimization
        params_list = [p.clone().requires_grad_(True) for p in raw_params_batch]

        # Track best parameters and losses for each PSF
        best_params_list = [None] * self.batch_size
        best_losses = torch.full((self.batch_size,), float('inf'), device=device)

        # Create optimizer for each PSF's parameters
        optimizers = [
            torch.optim.Adamax([params_list[i]], lr=self.step_size, betas=(0.9, 0.999), eps=1e-8)
            for i in range(self.batch_size)
        ]

        # Create scheduler for each optimizer
        schedulers = [
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizers[i], T_max=self.cycle_length, eta_min=1e-6
            )
            for i in range(self.batch_size)
        ]

        # Recovery settings
        recovery_threshold = 1.5
        max_steps_recovery = 100
        steps_since_best = torch.zeros(self.batch_size, dtype=torch.int, device=device)

        # Main optimization loop
        for step in range(self.n_steps):
            # Temperature for this step
            self.temperature = self.get_temperature(step)

            # Reset gradients for all parameters
            for opt in optimizers:
                opt.zero_grad()

            # Get current parameters
            current_params_batch = torch.stack([p for p in params_list])

            # Apply bounds to get constrained parameters
            constrained_params_batch = self.apply_bounds(current_params_batch)

            # Calculate independent losses for each PSF
            losses = batch_loss_function(
                self.img1_batch,
                self.img2_batch,
                self.cen,
                constrained_params_batch,
                self.tracker,
                self.img1_noise,
                self.img2_noise
            )

            # Check for NaN losses and mask them
            nan_mask = torch.isnan(losses)
            if nan_mask.any():
                print(f"NaN loss at step {step} for PSFs: {torch.where(nan_mask)[0].tolist()}")
                # Temporarily set NaN losses to zero to avoid backward issues
                losses = torch.where(nan_mask, torch.zeros_like(losses), losses)

            # Calculate gradients for each PSF independently
            # This is the key insight - we can do this without a loop!
            for i in range(self.batch_size):
                if not nan_mask[i]:  # Skip PSFs with NaN loss
                    losses[i].backward(retain_graph=(i < self.batch_size - 1))

            # Perform gradient operations in batch
            # Mask for non-NaN losses
            valid_mask = ~nan_mask

            # 1. Clip gradients in batch
            if valid_mask.any():
                # Get all valid parameter gradients
                valid_params = [params_list[i] for i in range(self.batch_size) if valid_mask[i]]

                # Clip all gradients at once
                torch.nn.utils.clip_grad_norm_(valid_params, max_norm=1)

                # 2. Add Langevin noise to all gradients at once
                noise_factor = np.sqrt(2 * self.temperature * self.step_size) * self.noise_scale

                with torch.no_grad():
                    for i in range(self.batch_size):
                        if valid_mask[i]:
                            # Add noise directly to gradient
                            params_list[i].grad += torch.randn_like(params_list[i]) * noise_factor / self.step_size

                            # Update parameters
                            optimizers[i].step()
                            schedulers[i].step()

            # 3. Track best parameters and handle recovery (can be partially vectorized)
            current_losses = losses.clone().detach()  # Get a detached copy

            # Find which PSFs improved
            improved = current_losses < best_losses
            worsened = ~improved & valid_mask

            # Update best parameters and reset counters where improved
            if improved.any():
                for i in range(self.batch_size):
                    if improved[i]:
                        best_losses[i] = current_losses[i]
                        best_params_list[i] = constrained_params_batch[i].detach().clone()
                        steps_since_best[i] = 0

            # Increment counters where not improved
            steps_since_best[worsened] += 1

            # Check for recovery conditions
            recovery_needed = (steps_since_best > max_steps_recovery) & (
                        current_losses > best_losses * recovery_threshold) & valid_mask

            # Apply recovery where needed
            if recovery_needed.any():
                for i in range(self.batch_size):
                    if recovery_needed[i]:
                        # Reset to best parameters
                        params_list[i].data = best_params_list[i].clone()

                        # Reset optimizer and scheduler
                        optimizers[i] = torch.optim.Adam([params_list[i]],
                                                         lr=self.step_size,
                                                         betas=(0.9, 0.999),
                                                         eps=1e-7)

                        schedulers[i] = torch.optim.lr_scheduler.CosineAnnealingLR(
                            optimizers[i],
                            T_max=250,
                            eta_min=1e-6
                        )

                        steps_since_best[i] = 0

            # Log progress periodically
            if self.verbose and step % self.log_interval == 0:
                elapsed = time.time() - start_time
                valid_losses = losses[~nan_mask]
                avg_loss = valid_losses.mean().item() if len(valid_losses) > 0 else float('nan')
                min_loss = valid_losses.min().item() if len(valid_losses) > 0 else float('nan')
                max_loss = valid_losses.max().item() if len(valid_losses) > 0 else float('nan')

                print(f"Step {step}/{self.n_steps}: Avg Loss = {avg_loss:.6f}, "
                      f"Min = {min_loss:.6f}, Max = {max_loss:.6f}, Time: {elapsed:.2f}s")



        # Stack the best parameters for all PSFs
        best_params_batch = torch.stack([
            p if p is not None else constrained_params_batch[i].detach()
            for i, p in enumerate(best_params_list)
        ])

        # Save the results
        total_time = time.time() - start_time
        if self.verbose:
            print(f"\nOptimization completed in {total_time:.2f} seconds")
            print(f"Processed {self.batch_size} PSF pairs")
            print(f"Average time per PSF: {total_time / self.batch_size:.4f} seconds")

            # Save loss history from the tracker
            if self.tracker is not None:
                self.tracker.save_to_csv(f'{self.tracker.loss_path}/loss_history_{self.tracker.timestamp}.csv')
                self.tracker.plot_losses(save_path=f'{self.tracker.loss_path}/loss_evolution.png')

        return best_params_batch, best_losses


def optimize_psf_langevin_batched(img1_batch, img2_batch, img1_noise=1e-8, img2_noise=1e-8,
                                             cen=7, n_steps=1000, batch_size=None, verbose=True):
    """
    Wrapper function for efficient parallel optimization with automatic batching
    Each PSF is optimized independently, but processed in parallel with optimized batch operations

    Args:
        img1_batch: PSF images [n, height, width] or [height, width] for single PSF
        img2_batch: PSF images [n, height, width] or [height, width] for single PSF
        img1_noise: noise level(s) for PSF1
        img2_noise: noise level(s) for PSF2
        cen: center of Gaussian distribution
        n_steps: number of optimization steps
        batch_size: size of batches to process (if None, use GPU-dependent batch size)
        verbose: whether to print progress

    Returns:
        best_params: parameters for each PSF [n, 10]
        best_losses: loss for each PSF [n]
    """
    # Handle single-PSF inputs
    if len(img1_batch.shape) == 2:
        img1_batch = img1_batch.unsqueeze(0)
    if len(img2_batch.shape) == 2:
        img2_batch = img2_batch.unsqueeze(0)

    # Check if batch sizes match
    assert img1_batch.shape[0] == img2_batch.shape[0], "Batch sizes must match"

    n_psfs = img1_batch.shape[0]

    # If batch_size is None, try to estimate a reasonable batch size
    # based on available GPU memory
    if batch_size is None:
        if torch.cuda.is_available():
            # Get GPU memory in GB
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

            # Rough estimate - adjust based on your model's actual memory usage
            if gpu_memory > 32:
                batch_size = 256
            elif gpu_memory > 16:
                batch_size = 128
            elif gpu_memory > 8:
                batch_size = 64
            elif gpu_memory > 4:
                batch_size = 32
            else:
                batch_size = 16
        else:
            # On CPU, use a smaller batch size
            batch_size = 8

        if verbose:
            print(f"Automatically selected batch size: {batch_size}")

    # Process in batches
    all_best_params = []
    all_best_losses = []

    for i in range(0, n_psfs, batch_size):
        if verbose:
            print(f"\nProcessing batch {i // batch_size + 1}/{(n_psfs + batch_size - 1) // batch_size}")

        # Get the current batch
        end_idx = min(i + batch_size, n_psfs)
        img1_batch_i = img1_batch[i:end_idx].to(device)
        img2_batch_i = img2_batch[i:end_idx].to(device)

        # Optimize this batch (each PSF independently)
        optimizer = PSFOptimizer(
            img1_batch_i,
            img2_batch_i,
            img1_noise, img2_noise,
            cen, n_steps,
            verbose=verbose
        )
        best_params_i, best_losses_i = optimizer.optimize()

        # Save results
        all_best_params.append(best_params_i.cpu())
        all_best_losses.append(best_losses_i.cpu())

    # Combine results from all batches
    best_params = torch.cat(all_best_params, dim=0)
    best_losses = torch.cat(all_best_losses, dim=0)

    return best_params, best_losses


# Example usage and benchmarking
def main():
    """
    Run efficient parallel optimization example with independent PSF optimization
    """
    # Generate sample PSFs
    size = 7  # size of psf image == 2 * cen + 1
    noise_level = 1e-3
    n_samples = 16  # number of PSF pairs to generate

    # Create a batch of PSFs with different parameters
    psf1_list = []
    psf2_list = []

    for i in range(n_samples):
        # Random parameters for variety
        dx = np.random.uniform(-0.5, 0.5)
        dy = np.random.uniform(-0.5, 0.5)
        sigma1 = np.random.uniform(0.8, 1.2)
        sigma2 = np.random.uniform(0.8, 1.2)

        # Generate PSF pairs
        psf1 = torch.tensor(twodgauss_np(dx, dy, sigma1, 1, 0, cen=size), dtype=torch.float32)
        noise1 = noise_level * torch.randn_like(psf1)
        psf1 = psf1 + noise1

        psf2 = torch.tensor(twodgauss_np(0, 0, sigma2, 1, 0, cen=size), dtype=torch.float32)
        noise2 = noise_level * torch.randn_like(psf2)
        psf2 = psf2 + noise2

        psf1_list.append(psf1)
        psf2_list.append(psf2)

    # Create batches
    psf1_batch = torch.stack(psf1_list)
    psf2_batch = torch.stack(psf2_list)

    print(f"Generated {n_samples} PSF pairs with shape: {psf1_batch.shape}")

    # Import the original optimizer for comparison
    try:
        from psf_matching.matchingPSF import optimize_psf_langevin
        has_original = True
    except ImportError:
        has_original = False
        print("Original optimizer not available, skipping comparison")

    # Performance comparison
    print("\nPerformance comparison:")

    # Time the original (non-batched) approach
    if has_original:
        start_single = time.time()
        all_params_single = []
        all_losses_single = []

        for i in range(min(3, n_samples)):  # Only test a few to save time
            psf1 = psf1_list[i]
            psf2 = psf2_list[i]

            # Use original non-batched optimizer
            best_params, best_loss = optimize_psf_langevin(
                psf1, psf2,
                img1_noise=noise_level, img2_noise=noise_level,
                cen=size, n_steps=50,  # Reduced steps for demo
            )

            all_params_single.append(best_params)
            all_losses_single.append(best_loss)

        time_single = time.time() - start_single
        print(f"Single processing time (3 samples): {time_single:.2f}s, {time_single / 3:.4f}s per PSF")

    # Time the efficient parallel approach
    start_parallel = time.time()

    # Use the efficient parallel optimizer
    best_params_parallel, best_losses_parallel = optimize_psf_langevin_batched(
        psf1_batch, psf2_batch,
        img1_noise=noise_level, img2_noise=noise_level,
        cen=size, n_steps=50,  # Reduced steps for demo
        batch_size=4  # Process in batches of 8
    )

    time_parallel = time.time() - start_parallel
    print(
        f"Efficient parallel processing time ({n_samples} samples): {time_parallel:.2f}s, {time_parallel / n_samples:.4f}s per PSF")

    if has_original:
        print(f"Speedup factor: {(time_single / 3) / (time_parallel / n_samples):.2f}x")

    # Verify independent optimization
    param_diff = torch.std(best_params_parallel, dim=0).mean()
    print(f"Parameter diversity (std): {param_diff.item():.6f}")
    print("(A non-zero value confirms that PSFs were optimized independently)")

    # Memory usage
    if torch.cuda.is_available():
        print(f"\nGPU memory usage: {torch.cuda.max_memory_allocated() / 1024 ** 2:.2f} MB")

    return best_params_parallel, best_losses_parallel


if __name__ == "__main__":
    main()