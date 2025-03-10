import numpy as np
import torch
import torch.nn.functional as F


__all__ = ["convolve",
           "fit_gaussian_to_psf",
           "get_device",
           "twodgauss_grid",
           "twodgauss",
           "twodgauss_np",]

def get_device():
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


def convolve(image, kernel):
    """
    Optimized 2D convolution that preserves flux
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
    conv = F.conv2d(image_4d, kernel_4d, padding='same')

    # Apply flux correction
    flux_ratio = torch.sum(image_no_bg) / torch.sum(conv)
    result = conv.squeeze() * flux_ratio

    # Add background back
    return result + background

def fit_gaussian_to_psf(psf, cen, device):
    """
    Fit a 2D Gaussian to a PSF using moment analysis with revised moment calculations
    """
    # Normalize PSF
    psf_norm = psf / torch.sum(psf)

    # Create coordinate grids
    y, x = torch.meshgrid(torch.arange(psf.shape[0], dtype=torch.float32, device=device),
                          torch.arange(psf.shape[1], dtype=torch.float32, device=device))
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
    tmp = torch.sqrt(4 * mu_xy ** 2 + (mu_xx - mu_yy) ** 2)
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


def twodgauss_grid(cen, device='cpu'):
    x = torch.arange(0, cen * 2 + 1, dtype=torch.float32, device=device)
    y = x.unsqueeze(1)
    return x, y



def twodgauss(dx, dy, sig, q, pa, cen, device):
    """
    Creates a 2D elliptical Gaussian kernel with safe parameter constraints.

    Args:
        dx: shift in x direction
        dy: shift in y direction
        sig: sigma of Gaussian distribution
        q: ellipticity of Gaussian distribution
        pa: position angle of Gaussian distribution
        cen: center of Gaussian distribution

    Returns:
        kernel: 2D Gaussian kernel (torch.tensor)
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
    a = torch.cos(pa_rad) ** 2 / sigx ** 2 + torch.sin(pa_rad) ** 2 / sigy ** 2
    b = 2 * (1 / sigx ** 2 - 1 / sigy ** 2) * torch.sin(pa_rad) * torch.cos(pa_rad)
    c = torch.sin(pa_rad) ** 2 / sigx ** 2 + torch.cos(pa_rad) ** 2 / sigy ** 2
    # Apply main residual
    z = a * (X - x0) ** 2 + b * (X - x0) * (Y - y0) + c * (Y - y0) ** 2
    g = torch.exp(-0.5 * z)
    # Normalize the Gaussian
    g = g / torch.sum(g)
    return g


def twodmoffat(dx, dy, alpha, beta, q, pa, cen, device):
    """
    Creates a 2D elliptical Moffat kernel.

    Args:
        dx: shift in x direction
        dy: shift in y direction
        alpha: width parameter (similar to sigma)
        beta: power law index that controls wing behavior
        q: ellipticity
        pa: position angle in degrees
        cen: center of distribution
        device: torch device

    Returns:
        kernel: 2D Moffat kernel (torch.tensor)
    """
    X, Y = twodgauss_grid(cen=cen, device=device)

    # Define positions
    x0 = cen + dx
    y0 = cen + dy

    # Apply constraints
    alpha = torch.clamp(alpha, 1e-4, 5.0)
    beta = torch.clamp(beta, 1.0, 10.0)  # Beta > 0 required for normalization
    q = torch.clamp(q, 1e-4, 1.0)

    # Calculate coefficients similar to Gaussian case
    pa_rad = pa / 180.0 * torch.pi

    # Transform coordinates to the ellipse coordinate system
    x_term = torch.cos(pa_rad) * (X - x0) + torch.sin(pa_rad) * (Y - y0)
    y_term = -torch.sin(pa_rad) * (X - x0) + torch.cos(pa_rad) * (Y - y0)

    # Apply ellipticity
    r_squared = (x_term / q) ** 2 + (y_term * q) ** 2

    # Moffat function
    m = (1 + r_squared / (alpha ** 2)) ** (-beta)

    # Normalize
    m = m / torch.sum(m)
    return m

def twodgauss_np(dx, dy, sig, q, pa, cen):
    """
    Creates a 2D elliptical Gaussian kernel. This is identical to the torch implementation but with numpy for plotting purposes.
    """
    # Create coordinate grid centered on the Gaussian
    x = np.arange(0, cen * 2 + 1, dtype=np.float32)
    y = x[:,np.newaxis]

    x0 = cen + dx
    y0 = cen + dy

    # Calculate sigma components
    sigx = sig / np.sqrt(q)
    sigy = sig * np.sqrt(q)

    pa_rad = pa / 180.0 * np.pi  # Convert position angle to radians

    # Compute Gaussian parameters
    a = np.cos(pa_rad) ** 2 / sigx ** 2 + np.sin(pa_rad) ** 2 / sigy ** 2
    b = 2 * (1 / sigx ** 2 - 1 / sigy ** 2) * np.sin(pa_rad) * np.cos(pa_rad)
    c = np.sin(pa_rad) ** 2 / sigx ** 2 + np.cos(pa_rad) ** 2 / sigy ** 2

    # Calculate the 2D Gaussian
    z = a * (x - x0) ** 2 + b * (x - x0) * (y - y0) + c * (y - y0) ** 2
    g = np.exp(-0.5 * z)

    # Normalize the Gaussian
    g = g / np.sum(g)

    return g