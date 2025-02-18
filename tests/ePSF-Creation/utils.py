import numpy as np
from scipy.optimize import curve_fit

def make_2d_gaussian(shape, amplitude, x0, y0, sigma):
    """
    Create a 2D Gaussian with given parameters

    Parameters:
    shape: tuple of (ny, nx)
    amplitude: peak value of the Gaussian
    x0, y0: center position
    sigma: standard deviation
    """
    y, x = np.ogrid[:shape[0], :shape[1]]
    return amplitude * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))


def make_2d_rotated_gaussian(shape, amplitude, x0, y0, sigma_x, sigma_y, theta):
    """Create a 2D elliptical Gaussian with rotation"""
    y, x = np.ogrid[:shape[0], :shape[1]]
    x = x - x0
    y = y - y0

    x_rot = x * np.cos(theta) + y * np.sin(theta)
    y_rot = -x * np.sin(theta) + y * np.cos(theta)

    return amplitude * np.exp(
        -(x_rot ** 2 / (2 * sigma_x ** 2) +
          y_rot ** 2 / (2 * sigma_y ** 2))
    )


def gaussian_2d_flat(coords, amplitude, x0, y0, sigma_x, sigma_y, theta):
    """
    2D rotated Gaussian function that accepts flattened coordinates
    """
    x, y = coords
    x = x - x0
    y = y - y0

    x_rot = x * np.cos(theta) + y * np.sin(theta)
    y_rot = -x * np.sin(theta) + y * np.cos(theta)

    return amplitude * np.exp(
        -(x_rot ** 2 / (2 * sigma_x ** 2) +
          y_rot ** 2 / (2 * sigma_y ** 2))
    )


def calculate_fwhm_2d_fit(psf_data):
    """
    Calculate FWHM by fitting a 2D rotated Gaussian

    Parameters
    ----------
    psf_data : 2D array
        The PSF image

    Returns
    -------
    tuple
        (fwhm_x, fwhm_y) - FWHM along both axes
    """
    # Create coordinate grid
    y, x = np.mgrid[:psf_data.shape[0], :psf_data.shape[1]]

    # Initial guess for parameters
    peak_y, peak_x = np.unravel_index(np.argmax(psf_data), psf_data.shape)
    initial_amplitude = np.max(psf_data)
    initial_sigma = 2.0

    try:
        # Fit 2D Gaussian
        popt, _ = curve_fit(gaussian_2d_flat,
                            (x.ravel(), y.ravel()),
                            psf_data.ravel(),
                            p0=[initial_amplitude, peak_x, peak_y,
                                initial_sigma, initial_sigma, 0])

        # Extract parameters
        amplitude, x0, y0, sigma_x, sigma_y, theta = popt

        # Convert sigma to FWHM (2.355 * sigma)
        fwhm_x = 2.355 * sigma_x
        fwhm_y = 2.355 * sigma_y

        # Calculate different types of average FWHM
        fwhm_geometric = np.sqrt(fwhm_x * fwhm_y)  # Geometric mean
        fwhm_arithmetic = (fwhm_x + fwhm_y) / 2  # Arithmetic mean
        fwhm_quadratic = np.sqrt((fwhm_x ** 2 + fwhm_y ** 2) / 2)  # Quadratic mean (RMS)

        return {
            'fwhm_x': fwhm_x,
            'fwhm_y': fwhm_y,
            'fwhm_geometric': fwhm_geometric,  # Most commonly used
            'fwhm_arithmetic': fwhm_arithmetic,  # Simple average
            'fwhm_quadratic': fwhm_quadratic,  # RMS average
            'amplitude': amplitude,
            'x0': x0,
            'y0': y0,
            'sigma_x': sigma_x,
            'sigma_y': sigma_y,
            'theta': theta
        }

    except Exception as e:
        print(f"Fitting failed: {str(e)}")
        return None


def calculate_fwhm_fit(psf_data):
    """Calculate FWHM using 1D Gaussian fit through peak"""
    # Find the peak
    peak_y, peak_x = np.unravel_index(np.argmax(psf_data), psf_data.shape)

    # Extract horizontal slice through peak
    x_slice = psf_data[peak_y, :]
    x = np.arange(len(x_slice))

    # Fit 1D Gaussian
    try:
        popt, _ = curve_fit(gaussian, x, x_slice,
                            p0=[np.max(x_slice), peak_x, 2.0])
        sigma = popt[2]
        fwhm = 2.355 * sigma  # Convert sigma to FWHM
        return fwhm
    except:
        return None


def gaussian(x, amplitude, mean, sigma):
    """1D Gaussian function"""
    return amplitude * np.exp(-(x - mean)**2 / (2 * sigma**2))

def analyze_psf(psf_data):
    """
    Analyze the PSF model properties

    Parameters:
    -----------
    psf_data : np.ndarray
        The effective PSF model

    Returns:
    --------
    dict
        Dictionary containing PSF metrics
    """
    # Calculate FWHM
    max_val = np.max(psf_data)
    fwhm = calculate_fwhm_2d_fit(psf_data)
    # Calculate ellipticity
    y, x = np.mgrid[:psf_data.shape[0], :psf_data.shape[1]]
    center_y, center_x = np.mean(y * psf_data) / np.sum(psf_data), np.mean(x * psf_data) / np.sum(psf_data)

    dx = x - center_x
    dy = y - center_y

    Ixx = np.sum(dx * dx * psf_data)
    Iyy = np.sum(dy * dy * psf_data)
    Ixy = np.sum(dx * dy * psf_data)

    ellipticity = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy ** 2) / (Ixx + Iyy)

    return {
        'fwhm': fwhm,
        'ellipticity': ellipticity,
        'peak_value': max_val,
        'centroid': (center_x, center_y)
    }