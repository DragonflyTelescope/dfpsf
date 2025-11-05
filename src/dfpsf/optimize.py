import numpy as np
import numpy.typing as npt

from dfpsf.doubleKernel.matchingPSF import optimize_psf_langevin as optimize_double
from dfpsf.singleKernel.matchingPSF_single import (
    optimize_psf_langevin as optimize_single,
)
from dfpsf.utils import twodgauss, twodgauss_multimodal
import torch


def optimize(
    psf1: npt.NDArray[np.float64],
    psf2: npt.NDArray[np.float64],
    cen: int | None = None,
    n_steps: int = 1000,
    use_multimodal: bool = False,
    n_components: int = 2,
    device: str = "cpu",
    verbose: bool = True,
    seed: int | None = None,
    problem_type: str = "double",
) -> tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if cen is None:
        cen = max(psf1.shape[0], psf2.shape[0]) // 2
    if problem_type == "double":
        params, _ = optimize_double(
            psf1,
            psf2,
            cen,
            n_steps,
            use_multimodal,
            n_components,
            device,
            verbose,
            seed,
        )
        # Extract parameters based on the model type
        if use_multimodal:
            # Extract multimodal Gaussian parameters
            params = params
            s1, o1 = params[0], params[1]

            # Calculate parameter indices
            param_offset = 5 * n_components  # Each component has dx, dy, sig, q, pa

            # Extract parameters for kernel 1 (multimodal)
            k1_params = torch.tensor(
                params[2 : 2 + param_offset], device=device, dtype=torch.float32
            )
            dx1_list = torch.tensor(
                [k1_params[i * 5] for i in range(n_components)],
                device=device,
                dtype=torch.float32,
            )
            dy1_list = torch.tensor(
                [k1_params[i * 5 + 1] for i in range(n_components)],
                device=device,
                dtype=torch.float32,
            )
            sig1_list = torch.tensor(
                [k1_params[i * 5 + 2] for i in range(n_components)],
                device=device,
                dtype=torch.float32,
            )
            q1_list = torch.tensor(
                [k1_params[i * 5 + 3] for i in range(n_components)],
                device=device,
                dtype=torch.float32,
            )
            pa1_list = torch.tensor(
                [k1_params[i * 5 + 4] for i in range(n_components)],
                device=device,
                dtype=torch.float32,
            )
            weight1_list = torch.tensor(
                params[2 + param_offset : 2 + param_offset + n_components],
                device=device,
                dtype=torch.float32,
            )

            # Extract parameters for kernel 2 (multimodal)
            k2_params = torch.tensor(
                params[
                    2 + param_offset + n_components : 2
                    + 2 * param_offset
                    + n_components
                ],
                device=device,
            )
            dx2_list = torch.tensor(
                [k2_params[i * 5] for i in range(n_components)], device=device
            )
            dy2_list = torch.tensor(
                [k2_params[i * 5 + 1] for i in range(n_components)], device=device
            )
            sig2_list = torch.tensor(
                [k2_params[i * 5 + 2] for i in range(n_components)], device=device
            )
            q2_list = torch.tensor(
                [k2_params[i * 5 + 3] for i in range(n_components)], device=device
            )
            pa2_list = torch.tensor(
                [k2_params[i * 5 + 4] for i in range(n_components)], device=device
            )
            weight2_list = torch.tensor(
                params[
                    2 + 2 * param_offset + n_components : 2
                    + 2 * param_offset
                    + 2 * n_components
                ],
                device=device,
            )
            kernel1 = twodgauss_multimodal(
                dx1_list,
                dy1_list,
                sig1_list,
                q1_list,
                pa1_list,
                weight1_list,
                cen=cen,
                device=device,
            )
            kernel2 = twodgauss_multimodal(
                dx2_list,
                dy2_list,
                sig2_list,
                q2_list,
                pa2_list,
                weight2_list,
                cen=cen,
                device=device,
            )

        else:
            # Unpack Gaussian parameters (original structure)
            s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
                params
            )
            kernel1 = twodgauss(
                dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, cen=cen, device=device
            )
            kernel2 = twodgauss(
                torch.tensor(0),
                torch.tensor(0),
                sig2_mc,
                q2_mc,
                pa2_mc,
                cen=cen,
                device=device,
            )
        return (
            float(s1.item()),
            float(o1.item()),
            kernel1.numpy().astype(np.float64),
            kernel2.numpy().astype(np.float64),
        )
    elif problem_type == "single":
        best_params, _ = optimize_single(
            psf1, psf2, cen=cen, device=device, n_steps=5000
        )
        s1, o1, dx, dy, sig, q, pa = best_params
        kernel1 = (
            twodgauss(dx, dy, sig, q, pa, cen=cen, device=device)
            .numpy()
            .astype(np.float64)
        )
        kernel2 = np.ones_like(kernel1)
        return (
            float(s1.item()),
            float(o1.item()),
            kernel1,
            kernel2,
        )
    else:
        raise ValueError(
            f"Invalid problem type: {problem_type}. \n Please select either 'single' or 'double'"
        )
