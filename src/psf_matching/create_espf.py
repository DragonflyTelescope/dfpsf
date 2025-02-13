import numpy as np
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from photutils.psf import extract_stars
from photutils.psf import EPSFBuilder
from astropy.nddata import NDData
from astropy.io import fits
from setuptools.sandbox import save_path


def find_stars(image_data, fwhm=3.0, threshold=20.0):
    """
    Find stars in the image using DAOStarFinder with additional filtering

    Parameters:
    -----------
    image_data : numpy.ndarray
        The 2D image array
    fwhm : float
        Expected FWHM of the stars
    threshold : float
        Detection threshold in sigma above background

    Returns:
    --------
    sources : Table
        Table of detected sources
    """
    # Calculate background statistics with more aggressive clipping
    mean, median, std = sigma_clipped_stats(image_data, sigma=2.5, maxiters=5)

    # Find sources with higher threshold
    daofind = DAOStarFinder(fwhm=fwhm, threshold=threshold * std,
                            sharplo=0.2, sharphi=1.0,  # Add sharpness constraints
                            roundlo=-1.0, roundhi=1.0)  # Add roundness constraints
    sources = daofind(image_data - median)

    if sources is None:
        return None

    # Additional filtering
    good_sources = sources[
        (sources['peak'] > np.percentile(sources['peak'], 10)) &  # Remove faintest stars
        (sources['peak'] < np.percentile(sources['peak'], 90)) &  # Remove brightest stars
        (sources['flux'] > np.median(sources['flux']) / 2)  # Ensure good SNR
        ]

    return good_sources


def extract_star_psfs(image_data, sources, size=25):
    """
    Extract PSF stars from the image

    Parameters:
    -----------
    image_data : numpy.ndarray
        The 2D image array
    sources : Table
        Table of detected sources
    size : int
        Size of the PSF stamp in pixels

    Returns:
    --------
    stars : StarCutout
        Extracted star cutouts
    """
    # Filter out sources too close to the edges
    y_max, x_max = image_data.shape
    edge_margin = size // 2 + 2

    # DAOStarFinder returns 'xcentroid' and 'ycentroid', but extract_stars needs 'x' and 'y'
    sources.rename_column('xcentroid', 'x')
    sources.rename_column('ycentroid', 'y')

    # Filter sources
    good_sources = sources[
        (sources['x'] > edge_margin) &
        (sources['x'] < x_max - edge_margin) &
        (sources['y'] > edge_margin) &
        (sources['y'] < y_max - edge_margin)
        ]

    if len(good_sources) == 0:
        raise ValueError("No valid stars found after edge filtering")

    nddata = NDData(data=image_data)
    try:
        stars = extract_stars(nddata, good_sources, size=size)
        if len(stars) == 0:
            raise ValueError("No valid stars were extracted")
        return stars
    except Exception as e:
        raise Exception(f"Error extracting stars: {str(e)}")

def build_psf_model(stars, oversampling=1):
    """
    Build an effective PSF (ePSF) model from extracted stars

    Parameters:
    -----------
    stars : StarCutout
        Extracted star cutouts
    oversampling : int
        Oversampling factor for the ePSF

    Returns:
    --------
    epsf : EPSFModel
        The effective PSF model
    """
    epsf_builder = EPSFBuilder(
        oversampling=oversampling,
        maxiters=50,  # Increase iterations for better convergence
        smoothing_kernel='quadratic',  # Add smoothing
        center_accuracy=1e-4,  # Tighter centering
        recentering_maxiters=20  # More iterations for centering
    )
    epsf, fitted_stars = epsf_builder(stars)
    return epsf

def calculate_psf(image_data, fwhm=3.0, threshold=5.0, psf_size=15):
    """
    Main function to calculate PSF from an astronomical image

    Parameters:
    -----------
    image_data : np.ndarray
        Image data as a numpy array
    fwhm : float
        Expected FWHM of the stars
    threshold : float
        Detection threshold in sigma above background
    psf_size : int
        Size of the PSF stamp in pixels

    Returns:
    --------
    epsf : EPSFModel
        The effective PSF model
    sources : Table
        Table of detected sources
    """
    # Find stars
    sources = find_stars(image_data, fwhm=fwhm, threshold=threshold)

    # Extract PSFs
    stars = extract_star_psfs(image_data, sources, size=psf_size)

    # Build PSF model
    epsf = build_psf_model(stars)

    return epsf, sources

def plot_psf(image_data, epsf, save_path=None):
    """
    Plot the PSF model in 2D and 1D cross-sections

    Parameters:
    -----------
    image_data : np.ndarray
        Image data as a numpy array
    epsf : EPSFModel
        The effective PSF model
    save_path : str, optional
        Path to save the plot
    """
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(15, 10))  # 2 rows, 2 columns

    # First plot: Original image
    im = axs[0, 0].imshow(image_data, origin='lower', cmap='viridis')
    axs[0, 0].set_title('Original Image')
    axs[0, 0].axis('equal')
    fig.colorbar(im, ax=axs[0, 0], fraction=0.046, pad=0.04)

    # Second plot: 2D PSF model
    im = axs[0, 1].imshow(epsf.data, origin='lower', cmap='viridis')
    axs[0, 1].set_title('2D PSF Model')
    axs[0, 1].axis('equal')
    fig.colorbar(im, ax=axs[0, 1], fraction=0.046, pad=0.04)

    # Third plot: X cross-section
    center_y, center_x = epsf.data.shape[0] // 2, epsf.data.shape[1] // 2
    axs[1, 0].plot(epsf.data[center_y, :])
    axs[1, 0].set_title('X Cross-section')
    axs[1, 0].set_xlabel('Pixel')
    axs[1, 0].set_ylabel('Intensity')

    # Fourth plot: Y cross-section
    axs[1, 1].plot(epsf.data[:, center_x])
    axs[1, 1].set_title('Y Cross-section')
    axs[1, 1].set_xlabel('Pixel')
    axs[1, 1].set_ylabel('Intensity')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()

def create_epsf(image, save_path=None):
    """
    Create an effective PSF model from an astronomical image
    Args:
        image: image in numpy array
        save_path: path to save the PSF image (default None)

    Returns:

    """
    epsf, sources = calculate_psf(image)

    # Plot the PSF model
    if save_path:
        plot_psf(image, epsf, save_path=save_path)

    return epsf.data, sources

# Example usage:
if __name__ == "__main__":
    image_path = "../../data/org_cut1.fits"
    image_data = fits.getdata(image_path)
    epsf, sources = calculate_psf(image_data)

    # Plot the PSF model
    plot_psf(image_data, epsf, save_path="psf_model.png")

