import numpy as np
import numpy_typing as npt

from dfpsf.doubleKernel.matchingPSF import optimize_psf_langevin as optimize_double
from dfpsf.singleKernel.matchingPSF_single import (
    optimize_psf_langevin as optimize_single,
)


def optimize(
    img1: npt.NDArray[np.float64],
    img2: npt.NDArray[np.float64],
    cen: int | None = None,
    n_steps: int = 1000,
    use_multimodal: bool = False,
    n_components: int = 2,
    device: str = "cpu",
    verbose: bool = True,
    seed: int | None = None,
    problem_type: str = "double",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if problem_type == "double":
        return optimize_double(
            img1,
            img2,
            cen,
            n_steps,
            use_multimodal,
            n_components,
            device,
            verbose,
            seed,
        )

    else:
        raise ValueError(f"Invalid problem type: {problem_type}")
