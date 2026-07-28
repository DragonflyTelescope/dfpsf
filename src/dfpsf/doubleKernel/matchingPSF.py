import os
import torch
import numpy as np
import random
from dfpsf.lossTracker import LossTracker
import numpy.typing as npt
from dfpsf.utils import (
    fit_multimodal_gaussian_to_psf,
    torch_simple_fit_gaussian,
)
from dfpsf.loss import loss_function
import logging

logger = logging.getLogger(__name__)
EPSILON = 1e-8


class LangevinOptimizer:
    """
    Class for Langevin Dynamics optimizer

    """

    def __init__(
        self,
        psf1: torch.Tensor,
        psf2: torch.Tensor,
        cen: int,
        n_steps: int = 10000,
        step_size: float = 2e-3,
        temperature: float = 1e-2,
        noise_scale: float = 1e-2,
        verbose: bool = True,
        use_multimodal: bool = True,
        n_components: int = 2,
        device: str | torch.device = "cpu",
        record_diagnostics: bool = True,
        polish: bool = True,
        polish_steps: int = 75,
        polish_lr: float = 0.3,
        size_penalty_scale: float = 0.1,
        smoothness_penalty_scale: float = 0.2,
        l2_norm_penalty_scale: float = 0.05,
        offset_penalty_scale: float = 0.0,
        sig_max: float | None = None,
        weighting: str = "uniform",
        weight_floor: float = 1e-2,
        q_min: float = 0.3,
    ):
        """
        Initialize the optimizer

        Parameters
        ----------
        psf1: torch.tensor
            Image or initial psf
        psf2: torch.tensor
            Image or initial psf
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
        self.psf1 = psf1.to(device)
        self.psf2 = psf2.to(device)
        self.cen = cen
        self.device = device
        self.n_steps = n_steps
        self.step_size = step_size
        self.initial_temperature = temperature
        self.min_temperature = 1e-4  # minimum temperature for LD
        self.temperature = temperature
        self.noise_scale = noise_scale
        self.cycle_length = torch.tensor(
            500, device=device
        )  # Length of annealing cycle
        self.bias_factor = 1
        self.smoothing_factor = 0.9
        self.G_alpha = 0.9
        self.verbose = verbose
        self.tracker = LossTracker(loss_path="./runs") if record_diagnostics else None
        if record_diagnostics and not os.path.isdir("./runs"):
            os.mkdir("./runs")

        self.use_multimodal = use_multimodal
        self.n_components = n_components
        self.polish = polish
        self.polish_steps = polish_steps
        self.polish_lr = polish_lr
        self.size_penalty_scale = size_penalty_scale
        self.smoothness_penalty_scale = smoothness_penalty_scale
        self.l2_norm_penalty_scale = l2_norm_penalty_scale
        self.offset_penalty_scale = offset_penalty_scale
        self.weighting = weighting
        self.weight_floor = weight_floor
        # Lower bound on each component's axis ratio.  A component can be at most
        # ``1 / q_min`` times longer than it is wide, so the default 0.3 caps
        # elongation at 3.3:1 -- far too round to represent a diffraction spike,
        # which needs of order 20:1.  ``twodgauss`` itself permits q down to 1e-4.
        self.q_min = q_min
        # ``sig_max`` caps how much blur a kernel can apply, in pixels.  Left as
        # None it keeps the historical 2.0 px ceiling and the adaptive
        # ``2 * initial_fit`` tightening below; set explicitly it raises the
        # ceiling and skips that tightening, which is required whenever the
        # target PSF is much broader than the source (demo2) and inert when it
        # is not (demo1, whose required blur is ~0).
        self.sig_max_requested = sig_max
        self.sig_max = 2.0 if sig_max is None else float(sig_max)

        # Parameter bounds
        if self.use_multimodal:
            # Create parameter bounds for multimodal Gaussian
            self.bounds = {
                "s1": (0.01, 10),
                "o1": (-1, 1),
            }

            # Add bounds for each component in kernel 1
            for i in range(n_components):
                self.bounds.update(
                    {
                        f"dx1_{i}": (-2.5, 2.5),
                        f"dy1_{i}": (-2.5, 2.5),
                        f"sig_k1_{i}": (0.01, self.sig_max),
                        f"q1_{i}": (self.q_min, 1.2),
                        f"pa_k1_{i}": (0.0, 360.0),
                        f"weight1_{i}": (0.01, 1.0),
                    }
                )

            # Add bounds for each component in kernel 2
            for i in range(n_components):
                self.bounds.update(
                    {
                        f"dx2_{i}": (-2.5, 2.5),
                        f"dy2_{i}": (-2.5, 2.5),
                        f"sig_k2_{i}": (0.01, self.sig_max),
                        f"q2_{i}": (self.q_min, 1.2),
                        f"pa_k2_{i}": (0.0, 360.0),
                        f"weight2_{i}": (0.01, 1.0),
                    }
                )
        else:
            self.bounds = {
                "s1": (0.01, 10),
                "o1": (-1, 1),
                "dx1": (-2.5, 2.5),
                "dy1": (-2.5, 2.5),
                # Kernel 1
                "sig_k1": (0.01, self.sig_max),
                "q1": (self.q_min, 1.2),
                "pa_k1": (0.0, 360.0),
                # Kernel 2
                "sig_k2": (0.01, self.sig_max),
                "q2": (self.q_min, 1.2),
                "pa_k2": (0.0, 360.0),
            }

        # Precompute constant values
        self.img_variance: torch.Tensor = torch.var(self.psf2)
        self.n_pixels = torch.numel(self.psf1)

    def initialize_parameters(self) -> torch.Tensor:
        """
        Initialize the parameters to a simple Gaussian distribution with no ellipticity

        Returns
        -------
        parameters: torch.tensor
            Initialized parameters
        """

        if self.use_multimodal:
            # Fit multimodal Gaussian to PSFs for initialization
            dx1_list, dy1_list, sig1_list, q1_list, pa1_list, weight1_list = (
                fit_multimodal_gaussian_to_psf(
                    self.psf2,
                    self.cen,
                    n_components=self.n_components,
                    device=self.device,
                    sig_max=self.sig_max,
                )
            )

            dx2_list, dy2_list, sig2_list, q2_list, pa2_list, weight2_list = (
                fit_multimodal_gaussian_to_psf(
                    self.psf1,
                    self.cen,
                    n_components=self.n_components,
                    device=self.device,
                    sig_max=self.sig_max,
                )
            )

            # Combine all parameters into a flat list
            params_list = [1.0, 0.0]  # s1, o1

            # Add kernel 1 parameters
            for i in range(self.n_components):
                params_list.extend(
                    [dx1_list[i], dy1_list[i], sig1_list[i], q1_list[i], pa1_list[i]]
                )

            # Add kernel 1 weights
            params_list.extend(weight1_list)

            # Add kernel 2 parameters
            for i in range(self.n_components):
                params_list.extend(
                    [dx2_list[i], dy2_list[i], sig2_list[i], q2_list[i], pa2_list[i]]
                )

            # Add kernel 2 weights
            params_list.extend(weight2_list)

            # Convert to tensor
            params = torch.tensor(
                params_list, dtype=torch.float32, requires_grad=True, device=self.device
            )

            # Update bounds based on initial values (optional).  This tightening
            # pins the ceiling to twice the initial fit, which for a compact
            # source collapses to well under a pixel; skip it when the caller
            # has asked for a specific ``sig_max``.
            if self.sig_max_requested is None:
                for i in range(self.n_components):
                    self.bounds[f"sig_k1_{i}"] = (
                        self.bounds[f"sig_k1_{i}"][0],
                        float(sig1_list[i] * 2),
                    )
                    self.bounds[f"sig_k2_{i}"] = (
                        self.bounds[f"sig_k2_{i}"][0],
                        float(sig2_list[i] * 2),
                    )

            return params

        else:  # Normal single 2dgaussian
            # Fit Gaussian to PSF2 for kernel1
            _, _, sig1, q1, pa1 = torch_simple_fit_gaussian(self.psf2, self.cen)
            # Fit Gaussian to PSF1 for kernel2
            _, _, sig2, q2, pa2 = torch_simple_fit_gaussian(self.psf1, self.cen)
            params = torch.tensor(
                [
                    1,
                    0,  # s1, o1
                    0,
                    0,  # dx, dy
                    sig1,
                    q1,
                    pa1,
                    sig2,
                    q2,
                    pa2,
                ],
                dtype=torch.float32,
                requires_grad=True,
                device=self.device,
            )

            # update bounds based off sigma values
            self.bounds["sig_k1"] = (self.bounds["sig_k1"][0], sig1)
            self.bounds["sig_k2"] = (self.bounds["sig_k2"][0], sig2)
        return params

    def apply_bounds(self, params: torch.Tensor):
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
            names = ["s1", "o1"]

            # Add names for kernel 1 parameters
            for i in range(self.n_components):
                names.extend(
                    [f"dx1_{i}", f"dy1_{i}", f"sig_k1_{i}", f"q1_{i}", f"pa_k1_{i}"]
                )

            # Add names for kernel 1 weights
            for i in range(self.n_components):
                names.append(f"weight1_{i}")

            # Add names for kernel 2 parameters
            for i in range(self.n_components):
                names.extend(
                    [f"dx2_{i}", f"dy2_{i}", f"sig_k2_{i}", f"q2_{i}", f"pa_k2_{i}"]
                )

            # Add names for kernel 2 weights
            for i in range(self.n_components):
                names.append(f"weight2_{i}")
        else:
            names = [
                "s1",
                "o1",
                "dx1",
                "dy1",
                "sig_k1",
                "q1",
                "pa_k1",
                "sig_k2",
                "q2",
                "pa_k2",
            ]

        constrained_params = []
        for param, name in zip(params, names):
            if "pa" in name:
                # Handle position angles differently
                constrained = (
                    (torch.atan2(torch.sin(param), torch.cos(param)) + np.pi)
                    * 360
                    / np.pi
                )
            elif "weight" in name:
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

    def get_temperature(self, step, cycle_length=None) -> float:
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

    def optimize(self) -> tuple[torch.Tensor, float]:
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
        optimizer = torch.optim.Adam(
            [params],
            lr=self.step_size,  # keep your current step size initially
            betas=(0.9, 0.999),  # default momentum parameters
            eps=1e-8,
        )  # slightly larger eps for stability
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=8000,  # Same less aggressive settings
            T_mult=2,
            eta_min=1e-5,
        )
        # Initialization
        best_loss = float("inf")
        best_params = params.clone()
        best_raw_params = params.clone()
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
                psf1=self.psf1,
                psf2=self.psf2,
                cen=self.cen,
                params=constrained_params,
                loss_tracker=self.tracker,
                device=self.device,
                img_variance=self.img_variance,
                n_pixels=self.n_pixels,
                use_multimodal=self.use_multimodal,
                n_components=self.n_components,
                size_penalty_scale=self.size_penalty_scale,
                smoothness_penalty_scale=self.smoothness_penalty_scale,
                l2_norm_penalty_scale=self.l2_norm_penalty_scale,
                offset_penalty_scale=self.offset_penalty_scale,
                sig_max=self.sig_max,
                weighting=self.weighting,
                weight_floor=self.weight_floor,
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
                self.G_alpha * G + (1 - self.G_alpha) * (params.grad**2)
                # Calculate precondition matrix (diagonal approximation)
                preconditioner = (1.0 / (torch.sqrt(G) + EPSILON)).to(
                    device=self.device
                )
                # Store the current gradient for momentum calculation
                current_grad = params.grad.clone()
                noise = (
                    torch.randn_like(params)
                    * torch.sqrt(2 * self.temperature * self.step_size * preconditioner)
                    * self.noise_scale
                )
                params.grad = preconditioner * params.grad
                # params.grad -= momentum  # include momentum in SGLD equation
                params.grad += (
                    noise / self.step_size
                )  # Include noise term in SGLD equation
                momentum = (
                    self.smoothing_factor * momentum
                    + (1 - self.smoothing_factor) * preconditioner * current_grad
                )  # Calculate momentum for next step

            optimizer.step()  # Update parameters
            scheduler.step()
            current_loss = loss.item()
            # **Early Stopping Logic**
            if best_loss - current_loss > min_delta:
                best_loss = current_loss
                best_params = constrained_params.detach().clone()
                best_raw_params = params.detach().clone()
                steps_since_best = 0
                steps_since_improvement = 0  # Reset early stopping counter
            else:
                steps_since_best += 1
                steps_since_improvement += 1  # Increase early stopping counter
            # Check for improvement
            if current_loss < best_loss:
                best_loss = current_loss
                best_params = constrained_params.detach().clone()
                best_raw_params = params.detach().clone()
                steps_since_best = 0
            else:
                steps_since_best += 1
                # Check if we need recovery
                if (
                    steps_since_best > max_steps_recovery
                    and loss.item() > best_loss * recovery_threshold
                ):
                    # Reset to best parameters
                    params.data = best_params.clone()
                    optimizer = torch.optim.Adam(
                        [params], lr=self.step_size, betas=(0.9, 0.999), eps=1e-7
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=1000, T_mult=2, eta_min=1e-5
                    )
                    steps_since_best = 0  # Reset counter
            # **Early Stopping Condition**
            if steps_since_improvement > patience:
                logger.info(
                    f"Early stopping at step {step}: No improvement for {patience} steps"
                )
                break
            if (step + 1) % 1000 == 0 and self.verbose:
                logger.info(
                    f"Step {step + 1}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}"
                )
                print(
                    f"Step {step + 1}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}"
                )
        if self.polish and self.verbose:
            print("Starting LBFGS refinement from best SGLD state")
        if self.polish:
            polish_params = torch.nn.Parameter(best_raw_params.detach().clone())
        else:
            polish_params = None
        if self.polish:
            polish_optimizer = torch.optim.LBFGS(
                [polish_params],
                lr=self.polish_lr,
                max_iter=self.polish_steps,
                history_size=10,
                line_search_fn="strong_wolfe",
            )

            def closure():
                polish_optimizer.zero_grad()
                constrained = self.apply_bounds(polish_params)
                loss = loss_function(
                    psf1=self.psf1,
                    psf2=self.psf2,
                    cen=self.cen,
                    params=constrained,
                    loss_tracker=None,
                    device=self.device,
                    img_variance=self.img_variance,
                    n_pixels=self.n_pixels,
                    use_multimodal=self.use_multimodal,
                    n_components=self.n_components,
                    size_penalty_scale=self.size_penalty_scale,
                    smoothness_penalty_scale=self.smoothness_penalty_scale,
                    l2_norm_penalty_scale=self.l2_norm_penalty_scale,
                    offset_penalty_scale=self.offset_penalty_scale,
                    sig_max=self.sig_max,
                    weighting=self.weighting,
                    weight_floor=self.weight_floor,
                )
                loss.backward()
                return loss

            try:
                polish_optimizer.step(closure)
                with torch.no_grad():
                    polished = self.apply_bounds(polish_params).detach().clone()
                    refined_loss = loss_function(
                        psf1=self.psf1,
                        psf2=self.psf2,
                        cen=self.cen,
                        params=polished,
                        loss_tracker=None,
                        device=self.device,
                        img_variance=self.img_variance,
                        n_pixels=self.n_pixels,
                        use_multimodal=self.use_multimodal,
                        n_components=self.n_components,
                    ).item()
                    if refined_loss <= best_loss:
                        best_params = polished
                        best_loss = refined_loss
            except RuntimeError as exc:
                logger.warning("LBFGS refinement failed: %s", exc)
        # After optimization, save the results
        if self.tracker is not None:
            self.tracker.save_to_csv(
                f"{self.tracker.loss_path}/loss_history_{self.tracker.timestamp}.csv"
            )
            self.tracker.plot_losses(
                save_path=f"{self.tracker.loss_path}/loss_evolution.png"
            )
        return best_params, best_loss


def optimize_psf_langevin(
    psf1: torch.Tensor | npt.NDArray,
    psf2: torch.Tensor | npt.NDArray,
    cen: int | None = None,
    n_steps: int = 1000,
    use_multimodal: bool = False,
    n_components: int = 2,
    device: str | torch.device = "cpu",
    verbose: bool = True,
    seed: int | None = None,
    record_diagnostics: bool = True,
    polish: bool = True,
    polish_steps: int = 75,
    polish_lr: float = 0.3,
    offset_penalty_scale: float = 0.0,
    sig_max: float | None = None,
    weighting: str = "uniform",
    weight_floor: float = 1e-2,
    size_penalty_scale: float = 0.1,
    q_min: float = 0.3,
) -> tuple[torch.Tensor, float]:
    """
    Wrapper function for easy use of Langevin optimization

    Parameters
    ----------
    psf1 : torch.Tensor | npt.NDArray
        The source PSF.
    psf2 : torch.Tensor | npt.NDArray
        The target PSF.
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
    record_diagnostics : bool, optional
        If True, write the historical optimizer diagnostic files to ``./runs``.
    polish : bool, optional
        If True, perform a deterministic LBFGS refinement after SGLD.
    polish_steps : int, optional
        Maximum LBFGS iterations for the refinement pass.
    polish_lr : float, optional
        Learning rate used by the refinement pass.
    sig_max : float, optional
        Upper limit, in pixels, on each Gaussian component's sigma.  ``None``
        keeps the historical 2.0 px ceiling and the adaptive bound tightening.
        Must exceed ``sqrt(r_target^2 - r_source^2)`` for the pair being matched.

    Returns
    -------
    best_params : torch.Tensor
        List of parameters (e.g., dx, dy, sigma, q, pa, weights) that yielded the lowest loss.
    best_loss : float
        Final loss value corresponding to the best parameters.
    """
    if cen is None:
        cen = max(psf1.shape[0], psf2.shape[0]) // 2
    # Make sure the input PSFs are torch tensors
    if type(psf1) is not torch.Tensor:
        psf1 = torch.from_numpy(psf1).to(device=device, dtype=torch.float32)
    if type(psf2) is not torch.Tensor:
        psf2 = torch.from_numpy(psf2).to(device=device, dtype=torch.float32)
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    optimizer = LangevinOptimizer(
        psf1,
        psf2,
        cen,
        n_steps,
        use_multimodal=use_multimodal,
        n_components=n_components,
        device=device,
        verbose=verbose,
        record_diagnostics=record_diagnostics,
        polish=polish,
        polish_steps=polish_steps,
        polish_lr=polish_lr,
        offset_penalty_scale=offset_penalty_scale,
        sig_max=sig_max,
        weighting=weighting,
        weight_floor=weight_floor,
        size_penalty_scale=size_penalty_scale,
        q_min=q_min,
    )
    best_params, best_loss = optimizer.optimize()
    return best_params, best_loss
