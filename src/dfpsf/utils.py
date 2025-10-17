from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import differential_evolution  # pyright: ignore[reportUnknownVariableType]
from torch.fft import fft2, fftshift, ifft2

__all__ = [
    "convolve",
    "fit_gaussian_to_psf",
    "fit_multimodal_gaussian_to_psf",
    "get_device",
    "twodgauss_grid",
    "twodgauss",
    "twodgauss_np",
    "twodgauss_multimodal",
    "twodgauss_multimodal_vectorized",
]


def get_device():
    """
    Helper function to determine the device available to torch. This will either return the cpu or a cuda device

    Returns
    -------
    torch.device
        The device available to PyTorch, either CPU or CUDA device (cuda:0)
    """
    try:
        # Try to get CUDA device count to check if CUDA is properly initialized
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return torch.device("cuda:0")
        else:
            return torch.device("cpu")
    except Exception as e:
        print(f"CUDA error detected: {e}")
        print("Falling back to CPU.")
        return torch.device("cpu")


# @torch.jit.script
def convolve(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Optimized 2D convolution that preserves flux and includes basic background subtraction

    Parameters
    ----------
    image: torch.Tensor
        Image for convolution
    kernel: torch.Tensor
        Kernel for convolution

    Returns
    -------
    result: torch.Tensor
        Output of convolution
    """
    # Get background value
    background = torch.min(image)
    # Subtract background
    image_no_bg = image - background
    # Normalize kernel once
    kernel_normalized = kernel / torch.sum(kernel)
    # Reshape for convolution
    kernel_4d = kernel_normalized.unsqueeze(0).unsqueeze(0)
    image_4d = image_no_bg.unsqueeze(0).unsqueeze(0)
    # Perform convolution
    conv = F.conv2d(image_4d, kernel_4d, padding="same")
    # Apply flux correction
    flux_ratio = torch.sum(image_no_bg) / torch.sum(conv)
    result = conv.squeeze() * flux_ratio
    # Add background back
    return result + background


def fit_gaussian_to_psf(psf, cen, device):
    """
    Fit a 2D Gaussian to a PSF using moment analysis with revised moment calculations

    Parameters
    ----------
    psf : torch.Tensor
        PSF to be fit
    cen : int
        Half the size of the kernel to be calculated
    device : str
        Device for fitting

    Returns
    -------
    dx : torch.Tensor
        Offset in x direction from center
    dy : torch.Tensor
        Offset in y direction from center
    sig : torch.Tensor
        Standard deviation of the Gaussian
    q : torch.Tensor
        Axis ratio (minor/major) of the Gaussian ellipse
    pa : torch.Tensor
        Position angle in degrees
    """
    # Normalize PSF
    psf_norm = psf / torch.sum(psf)
    # Create coordinate grids
    y, x = torch.meshgrid(
        torch.arange(psf.shape[0], dtype=torch.float32, device=device),
        torch.arange(psf.shape[1], dtype=torch.float32, device=device),
    )
    # Find centroid (dx, dy)
    x_mean = torch.sum(x * psf_norm)
    y_mean = torch.sum(y * psf_norm)
    dx = x_mean - cen
    dy = y_mean - cen
    # Normalize coordinates to centroid
    x_c = x - x_mean
    y_c = y - y_mean
    # Calculate weighted second moments with normalized coordinates
    mu_xx = torch.sum(x_c * x_c * psf_norm)
    mu_yy = torch.sum(y_c * y_c * psf_norm)
    mu_xy = torch.sum(x_c * y_c * psf_norm)
    # Calculate position angle (reversed sign of mu_xy to match input convention)
    pa = torch.atan2(-2 * mu_xy, mu_xx - mu_yy)  # Note the negative sign
    pa = pa * 180 / torch.pi
    if pa < 0:
        pa += 360
    # Calculate semi-major and semi-minor axes
    tmp = torch.sqrt(4 * mu_xy**2 + (mu_xx - mu_yy) ** 2)
    sig_maj = torch.sqrt(0.5 * (mu_xx + mu_yy + tmp))
    sig_min = torch.sqrt(0.5 * (mu_xx + mu_yy - tmp))
    # Convert to sig and q parameters
    sig = torch.sqrt(sig_maj * sig_min)
    q = (sig_min / sig_maj) ** 2
    if torch.isnan(q):
        q = torch.tensor(1)
    if torch.isnan(sig):
        sig = torch.tensor(1)
    # Ensure parameters are within bounds
    sig = torch.clamp(sig, 0.01, 1.0)
    q = torch.clamp(q, 0.01, 1.0)
    return dx, dy, sig, q, pa


# @torch.jit.script
def twodgauss_grid(
    cen: float, device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create a grid for Gaussian computation.

    Parameters
    ----------
    cen : float
        Half the size of the kernel
    device : str, optional
        Device to use (default is 'cpu')

    Returns
    -------
    x : torch.Tensor
        X coordinates of the grid
    y : torch.Tensor
        Y coordinates of the grid
    """
    x = torch.arange(0, cen * 2 + 1, dtype=torch.float32, device=device)
    y = x.unsqueeze(1)
    return x, y


# @torch.jit.script
def twodgauss(
    dx: torch.Tensor,
    dy: torch.Tensor,
    sig: torch.Tensor,
    q: torch.Tensor,
    pa: torch.Tensor,
    cen: float,
    device: str,
) -> torch.Tensor:
    """
    Creates a 2D elliptical Gaussian kernel with safe parameter constraints.

    Parameters
    ----------
    dx : torch.Tensor
        Shift in x direction
    dy : torch.Tensor
        Shift in y direction
    sig : torch.Tensor
        Sigma of Gaussian distribution
    q : torch.Tensor
        Ellipticity of Gaussian distribution
    pa : torch.Tensor
        Position angle of Gaussian distribution in degrees
    cen : float
        Half of the Gaussian kernel size
    device : str
        Device to use

    Returns
    -------
    torch.Tensor
        2D Gaussian kernel
    """
    X, Y = twodgauss_grid(cen=cen, device=device)
    # Define positions
    x0 = cen + dx
    y0 = cen + dy
    # Calculate sigma x and y
    # Apply constraints before any calculations
    sig = torch.clamp(sig, 1e-4, 2.0)  # Avoid division by zero
    q = torch.clamp(q, 1e-4, 1.0)  # Avoid numerical issues
    sigx = sig / torch.sqrt(q)
    sigy = sig * torch.sqrt(q)
    # Update position angle
    pa_rad = pa / 180.0 * torch.pi
    # Calculate coefficients
    a = torch.cos(pa_rad) ** 2 / sigx**2 + torch.sin(pa_rad) ** 2 / sigy**2
    b = 2 * (1 / sigx**2 - 1 / sigy**2) * torch.sin(pa_rad) * torch.cos(pa_rad)
    c = torch.sin(pa_rad) ** 2 / sigx**2 + torch.cos(pa_rad) ** 2 / sigy**2
    # Apply main residual
    z = a * (X - x0) ** 2 + b * (X - x0) * (Y - y0) + c * (Y - y0) ** 2
    g = torch.exp(-0.5 * z)
    # Normalize the Gaussian
    g = g / torch.sum(g)
    return g


def twodgauss_grid_vectorized(
    cen: int, shape: tuple, device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create a grid for Gaussian computation. Supports batch operations.

    Parameters
    ----------
    cen : int
        Half the size of the kernel
    shape : tuple
        Shape of the kernel (H, W)
    device : str, optional
        Device to use (default is 'cpu')

    Returns
    -------
    x : torch.Tensor
        X coordinates of the grid with shape (H, W, K, K)
    y : torch.Tensor
        Y coordinates of the grid with shape (H, W, K, K)
    """
    K = 2 * cen + 1  # Kernel size

    x = torch.arange(0, K, dtype=torch.float32, device=device).view(1, 1, K)  # (1,1,K)
    y = x.transpose(2, 1)  # (1,K,1)

    x = x.to(device)
    y = y.to(device)

    # Expand `x` and `y` to match the image size
    x = x.expand(shape[0], shape[1], K, K)  # (H, W, K, K)
    y = y.expand(shape[0], shape[1], K, K)  # (H, W, K, K)

    return x, y


def twodgauss_vectorized(
    dx: torch.Tensor,
    dy: torch.Tensor,
    sig: torch.Tensor,
    q: torch.Tensor,
    pa: torch.Tensor,
    cen: int,
    device: str,
) -> torch.Tensor:
    """
    Create vectorized 2D elliptical Gaussian kernels for batch processing.

    Parameters
    ----------
    dx : torch.Tensor
        Offset in the x-direction from the center
    dy : torch.Tensor
        Offset in the y-direction from the center
    sig : torch.Tensor
        Base standard deviation (sigma) of the Gaussian
    q : torch.Tensor
        Axis ratio (minor/major) of the Gaussian ellipse
    pa : torch.Tensor
        Position angle of the ellipse in degrees, measured counterclockwise from the x-axis
    cen : int
        Half the size of the kernel. The final output will be a (2*cen + 1) x (2*cen + 1) array
    device : str
        Torch device

    Returns
    -------
    torch.Tensor
        Batch of 2D Gaussian kernels with shape (H, W, K, K) where K = 2*cen + 1
    """
    H, W = (dx.shape[0], dx.shape[0])  # Get image dimensions
    X, Y = twodgauss_grid_vectorized(
        cen=cen, shape=(H, W), device=device
    )  # Create grid

    # Move all input tensors to the correct device
    dx = dx.to(device)
    dy = dy.to(device)
    sig = sig.to(device)
    q = q.to(device)
    pa = pa.to(device)

    # Define positions
    x0 = (cen + dx).unsqueeze(-1).unsqueeze(-1)  # (H, W, 1, 1)
    y0 = (cen + dy).unsqueeze(-1).unsqueeze(-1)

    # Ensure safe parameters
    sig = torch.clamp(sig, 1e-4, 2.0)
    q = torch.clamp(q, 1e-4, 1.0)
    sigx = sig / torch.sqrt(q)
    sigy = sig * torch.sqrt(q)

    # Compute position angle
    pa_rad = torch.tensor(pa / 180.0 * torch.pi, device=device)

    # Compute Gaussian coefficients
    cos_pa = torch.cos(pa_rad)
    sin_pa = torch.sin(pa_rad)

    a = (cos_pa**2) / (sigx**2) + (sin_pa**2) / (sigy**2)  # (H, W)
    b = 2 * ((1 / sigx**2 - 1 / sigy**2) * sin_pa * cos_pa)  # (H, W)
    c = (sin_pa**2) / (sigx**2) + (cos_pa**2) / (sigy**2)  # (H, W)

    # Move coefficients to the correct device
    a = a.to(device).unsqueeze(-1).unsqueeze(-1)  # (H, W, 1, 1)
    b = b.to(device).unsqueeze(-1).unsqueeze(-1)
    c = c.to(device).unsqueeze(-1).unsqueeze(-1)

    # Compute Gaussian function
    z = a * (X - x0) ** 2 + b * (X - x0) * (Y - y0) + c * (Y - y0) ** 2
    g = torch.exp(-0.5 * z)

    # Normalize
    g = g / g.sum(dim=(-2, -1), keepdim=True)  # Normalize over the kernel dimensions

    return g  # Shape: (H, W, K, K)


def twodgauss_multimodal_vectorized(
    dx_list: list,
    dy_list: list,
    sig_list: list,
    q_list: list,
    pa_list: list,
    weight_list: list,
    cen: int,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Create a batch of multimodal 2D Gaussian PSFs using multiple elliptical components.

    Each PSF is composed of several elliptical Gaussian components defined by input parameters.
    The result is a batch of multimodal PSFs computed efficiently using vectorized operations.

    Parameters
    ----------
    dx_list : list of torch.Tensor
        List of x-offsets (relative to center) for each Gaussian component
    dy_list : list of torch.Tensor
        List of y-offsets for each component
    sig_list : list of torch.Tensor
        List of base sigma values for each component
    q_list : list of torch.Tensor
        List of axis ratios (minor/major) for each component
    pa_list : list of torch.Tensor
        List of position angles in degrees (counterclockwise from x-axis) for each component
    weight_list : list of torch.Tensor
        List of weights for each component. Will be normalized to sum to one
    cen : int
        Half the size of the output PSF kernel. Final shape will be (batch_size, 2*cen+1, 2*cen+1)
    device : str or torch.device, optional
        Device to run computations on (e.g., 'cpu' or 'cuda'). Default is 'cpu'

    Returns
    -------
    torch.Tensor
        A normalized multimodal PSF tensor of shape (batch_size, 2*cen+1, 2*cen+1)
    """
    n_components = len(dx_list)
    normalized_weights = torch.cat(weight_list) / torch.sum(torch.cat(weight_list))
    # We'll get the shape from the first component
    first_component = twodgauss_vectorized(
        dx_list[0], dy_list[0], sig_list[0], q_list[0], pa_list[0], cen, device
    )
    multimodal_gaussian = torch.zeros_like(first_component)
    # Add each component weighted by its normalized weight
    for i in range(n_components):
        component = twodgauss_vectorized(
            dx_list[i], dy_list[i], sig_list[i], q_list[i], pa_list[i], cen, device
        )
        multimodal_gaussian += normalized_weights[i] * component
    return multimodal_gaussian


def twodgauss_np(dx: float, dy: float, sig: float, q: float, pa: float, cen: int):
    """
    Create a 2D elliptical Gaussian kernel using NumPy.

    This function generates a normalized 2D elliptical Gaussian centered at an offset
    from the grid center. It is identical in form to the torch-based implementation
    but uses NumPy for plotting or non-torch purposes.

    Parameters
    ----------
    dx : float
        Offset in the x-direction from the center.
    dy : float
        Offset in the y-direction from the center.
    sig : float
        Base standard deviation (sigma) of the Gaussian.
    q : float
        Axis ratio (minor/major) of the Gaussian ellipse.
    pa : float
        Position angle of the ellipse in degrees, measured counterclockwise from the x-axis.
    cen : int
        Half the size of the kernel. The final output will be a (2*cen + 1) x (2*cen + 1) array.

    Returns
    -------
    g : ndarray
        A 2D NumPy array representing the normalized elliptical Gaussian kernel.
    """
    # Create coordinate grid centered on the Gaussian
    x = np.arange(0, cen * 2 + 1, dtype=np.float32)
    y = x[:, np.newaxis]

    x0 = cen + dx
    y0 = cen + dy

    # Calculate sigma components
    sigx = sig / np.sqrt(q)
    sigy = sig * np.sqrt(q)

    pa_rad = pa / 180.0 * np.pi  # Convert position angle to radians

    # Compute Gaussian parameters
    a = np.cos(pa_rad) ** 2 / sigx**2 + np.sin(pa_rad) ** 2 / sigy**2
    b = 2 * (1 / sigx**2 - 1 / sigy**2) * np.sin(pa_rad) * np.cos(pa_rad)
    c = np.sin(pa_rad) ** 2 / sigx**2 + np.cos(pa_rad) ** 2 / sigy**2

    # Calculate the 2D Gaussian
    z = a * (x - x0) ** 2 + b * (x - x0) * (y - y0) + c * (y - y0) ** 2
    g = np.exp(-0.5 * z)

    # Normalize the Gaussian
    g = g / np.sum(g)

    return g


# @torch.jit.script
def twodgauss_multimodal(
    dx_list: torch.Tensor,
    dy_list: torch.Tensor,
    sig_list: torch.Tensor,
    q_list: torch.Tensor,
    pa_list: torch.Tensor,
    weight_list: torch.Tensor,
    cen: float,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Helper function to create a multimodal Gaussian PSF from individual component parameters.

    Parameters
    ----------
    dx_list : torch.Tensor
        Tensor of x offsets for each Gaussian component
    dy_list : torch.Tensor
        Tensor of y offsets for each Gaussian component
    sig_list : torch.Tensor
        Tensor of sigma values for each Gaussian component
    q_list : torch.Tensor
        Tensor of axis ratios (minor/major) for each component
    pa_list : torch.Tensor
        Tensor of position angles (in degrees) for each component
    weight_list : torch.Tensor
        Tensor of weights for each component. Will be normalized internally
    cen : float
        Center of the PSF grid
    device : str, optional
        Device to allocate the output tensor on (e.g., 'cpu' or 'cuda'). Default is 'cpu'

    Returns
    -------
    torch.Tensor
        2D tensor representing the normalized multimodal Gaussian PSF
    """
    # # Import inside function to avoid circular imports
    # from dfpsf.utils import twodgauss
    # import torch

    # # Handle single component case
    # if not isinstance(dx_list, (list, tuple)):
    #     return twodgauss(dx_list, dy_list, sig_list, q_list, pa_list, cen, device)

    # Ensure all lists have the same length
    n_components = len(dx_list)
    # assert all(len(lst) == n_components for lst in [dy_list, sig_list, q_list, pa_list, weight_list]), \
    #     "All parameter lists must have the same length"

    # Normalize weights to sum to 1
    normalized_weights = weight_list / torch.sum(weight_list)

    # Initialize the multimodal Gaussian as zeros
    # We'll get the shape from the first component
    first_component = twodgauss(
        dx_list[0], dy_list[0], sig_list[0], q_list[0], pa_list[0], cen, device
    )
    multimodal_gaussian = torch.zeros_like(first_component)

    # Add each component weighted by its normalized weight
    for i in range(n_components):
        component = twodgauss(
            dx_list[i], dy_list[i], sig_list[i], q_list[i], pa_list[i], cen, device
        )
        multimodal_gaussian += normalized_weights[i] * component

    return multimodal_gaussian


def unpack_params(params: list, n_components: int) -> tuple:
    """
    Helper function to unpack fit parameters in differential evolution algorithm

    Parameters
    ----------
    params : list
        List of parameters for fitting
    n_components : int
        Number of components in multimodal Gaussian

    Returns
    -------
    dx_list : list
        List of x offsets for each component
    dy_list : list
        List of y offsets for each component
    sig_list : list
        List of sigma values for each component
    q_list : list
        List of axis ratios for each component
    pa_list : list
        List of position angles for each component
    weight_list : list
        List of weights for each component

    """
    dx_list = params[0:n_components]
    dy_list = params[n_components : 2 * n_components]
    sig_list = params[2 * n_components : 3 * n_components]
    q_list = params[3 * n_components : 4 * n_components]
    pa_list = params[4 * n_components : 5 * n_components]
    weight_list = params[5 * n_components : 6 * n_components]
    return dx_list, dy_list, sig_list, q_list, pa_list, weight_list


def loss_fn(
    params: list, observed_data: torch.Tensor, cen: int, n_components: int
) -> float:
    """
    Loss function for differential evolution

    Parameters
    ----------
    params : list
        List of parameters for fitting
    observed_data : torch.Tensor
        Data to be fitted
    cen : int
        Half the size of the kernel to be calculated
    n_components : int
        Number of components in multimodal Gaussian

    Returns
    -------
    float
        Mean squared error loss value

    """
    dx_list, dy_list, sig_list, q_list, pa_list, weight_list = unpack_params(
        params, n_components
    )

    # Convert everything to torch tensors of proper shape
    dx_list = torch.tensor(dx_list, dtype=torch.float32)
    dy_list = torch.tensor(dy_list, dtype=torch.float32)
    sig_list = torch.tensor(sig_list, dtype=torch.float32)
    q_list = torch.tensor(q_list, dtype=torch.float32)
    pa_list = torch.tensor(pa_list, dtype=torch.float32)
    weight_list = torch.tensor(weight_list, dtype=torch.float32)
    # Run the model
    model = twodgauss_multimodal(
        dx_list, dy_list, sig_list, q_list, pa_list, weight_list, cen
    )
    # Compare to observed_data
    # obs = torch.tensor(observed_data.astype(np.float32))
    loss = torch.mean((model - observed_data) ** 2)
    return loss.item()


def get_bounds(n_components: int) -> list[tuple[float, float]]:
    """
    Set reasonable bounds for differential evolution algorithm
    Parameters
    ----------
    n_components: int
        Number of components in multimodal Gaussian
    Returns
    -------
    bounds: list[tuple[float, float]]
        list of bounds

    """
    bounds = []

    for _ in range(n_components):
        bounds.append((-3.0, 3.0))  # dx
    for _ in range(n_components):
        bounds.append((-3.0, 3.0))  # dy
    for _ in range(n_components):
        bounds.append((0.1, 2.0))  # sigma
    for _ in range(n_components):
        bounds.append((0.2, 1.0))  # q (axis ratio)
    for _ in range(n_components):
        bounds.append((0.0, 180.0))  # PA in degrees
    for _ in range(n_components):
        bounds.append((0.01, 1.0))  # weight (raw, will get normalized)

    return bounds


def fit_multimodal_gaussian_to_psf(
    psf: torch.Tensor, cen: int, n_components: int = 2, device: str = "cpu"
) -> tuple:
    """
    Fit a multimodal Gaussian to a PSF using scipy's differential evolution algorithm

    Parameters
    ----------
    psf : torch.Tensor
        PSF to be fit
    cen : int
        Half the size of the kernel to be calculated
    n_components : int, optional
        Number of components in multimodal Gaussian (default is 2)
    device : str, optional
        Device for fitting (default is 'cpu')

    Returns
    -------
    dx_list : numpy.ndarray
        Fitted x offsets for each component
    dy_list : numpy.ndarray
        Fitted y offsets for each component
    sig_list : numpy.ndarray
        Fitted sigma values for each component (divided by 5)
    q_list : numpy.ndarray
        Fitted axis ratios for each component
    pa_list : numpy.ndarray
        Fitted position angles for each component
    weight_list : numpy.ndarray
        Fitted weights for each component

    """
    rng = np.random.default_rng(seed=42)
    bounds = get_bounds(n_components)
    cen_sol = int((psf.shape[0] - 1) / 2)
    result = differential_evolution(
        loss_fn,
        bounds=bounds,
        args=(psf, cen_sol, n_components),
        strategy="best1bin",
        maxiter=20,
        popsize=30,
        mutation=(0.5, 1),
        recombination=0.7,
        tol=0.01,
        polish=True,  # Refines with L-BFGS-B at the end
        disp=False,
        workers=1,
        rng=rng,
    )
    dx_list, dy_list, sig_list, q_list, pa_list, weight_list = unpack_params(
        result.x, n_components
    )
    sig_list = sig_list / 5
    return dx_list, dy_list, sig_list, q_list, pa_list, weight_list


def deconvolve_psfs(
    psf1: torch.Tensor, psf2: torch.Tensor, regularization: float = 1e-3
) -> torch.Tensor:
    """
    Deconvolve PSF1 from PSF2 to get kernel K using a simple Wiener filter in Fourier space.

    Parameters
    ----------
    psf1 : torch.Tensor
        First PSF (divisor in frequency domain)
    psf2 : torch.Tensor
        Second PSF (dividend in frequency domain)
    regularization : float, optional
        Regularization term for Wiener filter (default is 1e-3)

    Returns
    -------
    torch.Tensor
        Deconvolved kernel K, shifted to center
    """
    # Apply FFT to both PSFs
    psf1_fft = fft2(psf1)
    psf2_fft = fft2(psf2)

    # Apply Wiener filter for regularization
    filter_fft = psf2_fft / (psf1_fft + regularization * torch.max(torch.abs(psf1_fft)))

    # Inverse FFT to get kernel K
    kernel = torch.real(ifft2(filter_fft))

    # Shift to center the kernel
    kernel = fftshift(kernel)

    return kernel


def torch_simple_fit_gaussian(
    kernel: torch.Tensor, cen: int = None, max_iter: int = 100
) -> list:
    """
    Simple PyTorch method to fit Gaussian parameters to a kernel.

    Parameters
    ----------
    kernel : torch.Tensor
        Deconvolved kernel to fit
    cen : int, optional
        Center point. If None, defaults to kernel size // 2
    max_iter : int, optional
        Maximum iterations for optimizer (default is 100)

    Returns
    -------
    list of float
        List containing [dx, dy, sig, q, pa] fit parameters
    """
    device = kernel.device

    if cen is None:
        cen = kernel.shape[0] // 2

    # Normalize kernel
    kernel_normalized = kernel / torch.sum(kernel)

    # Initialize parameters with requires_grad=True
    dx = torch.tensor(0.0, device=device, requires_grad=True)
    dy = torch.tensor(0.0, device=device, requires_grad=True)
    sig = torch.tensor(1.0, device=device, requires_grad=True)
    q = torch.tensor(0.5, device=device, requires_grad=True)
    pa = torch.tensor(0.0, device=device, requires_grad=True)

    # List of parameters to optimize
    params = [dx, dy, sig, q, pa]

    # Use Adam optimizer
    optimizer = torch.optim.Adam(params, lr=0.05)

    # Simple optimization loop
    for i in range(max_iter):
        optimizer.zero_grad()

        # Generate current gaussian estimate
        gaussian = twodgauss(dx, dy, sig, q, pa, cen, device)

        if gaussian.shape != kernel_normalized.shape:
            if gaussian.shape[0] > kernel_normalized.shape[0]:
                diff0 = gaussian.shape[0] - kernel_normalized.shape[0]
                gaussian = gaussian[
                    diff0 // 2 : diff0 // 2 + kernel_normalized.shape[0], :
                ]
            if gaussian.shape[1] > kernel_normalized.shape[1]:
                diff1 = gaussian.shape[1] - kernel_normalized.shape[1]
                gaussian = gaussian[
                    :, diff1 // 2 : diff1 // 2 + kernel_normalized.shape[1]
                ]

            if kernel_normalized.shape[0] > gaussian.shape[0]:
                diff0 = kernel_normalized.shape[0] - gaussian.shape[0]
                kernel_normalized = kernel_normalized[
                    diff0 // 2 : diff0 // 2 + gaussian.shape[0], :
                ]
            if kernel_normalized.shape[1] > gaussian.shape[1]:
                diff1 = kernel_normalized.shape[1] - gaussian.shape[1]
                kernel_normalized = kernel_normalized[
                    :, diff1 // 2 : diff1 // 2 + gaussian.shape[1]
                ]

        # Compute MSE loss
        loss = torch.sum((gaussian - kernel_normalized) ** 2)

        # Backward pass
        loss.backward()

        # Update parameters
        optimizer.step()

        # Simple constraint enforcement after optimization step
        with torch.no_grad():
            sig.clamp_(0.1, 2.0)
            q.clamp_(0.1, 1.0)
            pa.clamp_(-90.0, 90.0)

    # Return parameters as dictionary
    return [dx.item(), dy.item(), sig.item() / 2, q.item(), pa.item()]
