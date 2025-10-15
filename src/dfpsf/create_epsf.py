import numpy as np
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from photutils.psf import extract_stars
from photutils.psf import EPSFBuilder
from astropy.nddata import NDData
from astropy.io import fits
from scipy.spatial.distance import pdist, squareform
from astropy.table import vstack


def clean_morphology_params(table, sigma=2.0):
    """
    Remove outliers from morphological parameters using dynamic sigma clipping
    based on the population statistics.

    Parameters:
    -----------
    table : astropy.table.Table
        Table containing morphological parameters
    sigma : float
        Number of standard deviations to use for population-based clipping

    Returns:
    --------
    cleaned_table : astropy.table.Table
        New table with outliers removed
    """
    # Parameters to clean
    params = ['roundness1', 'roundness2', 'sharpness']

    # Create a mask that starts as all True
    total_mask = np.ones(len(table), dtype=bool)

    for param in params:
        # Get robust statistics of the parameter distribution
        mean, median, std = sigma_clipped_stats(table[param])

        # Create dynamic threshold based on population statistics
        mask = (np.abs(table[param] - median) < sigma * std)

        # Print stats for this parameter
        n_removed_param = np.sum(~mask)

        # Combine with existing mask
        total_mask &= mask

    # Apply the final mask
    cleaned_table = table[total_mask]

    # Print final statistics
    n_removed = len(table) - len(cleaned_table)

    return cleaned_table


def estimate_fwhm(image_data, n_stars=10):
    """
    Estimate the typical FWHM of stars in an image

    Parameters:
    -----------
    image_data : numpy.ndarray
        The 2D image array
    n_stars : int
        Number of brightest stars to use for estimation

    Returns:
    --------
    float
        Median FWHM of measured stars
    dict
        Additional statistics about the FWHM distribution
    """
    from astropy.stats import sigma_clipped_stats, gaussian_sigma_to_fwhm
    from astropy.modeling import models, fitting
    import numpy as np

    # First find some stars using a rough initial FWHM guess
    mean, median, std = sigma_clipped_stats(image_data, sigma=3.0)
    daofind = DAOStarFinder(fwhm=3.0, threshold=5. * std,
                            sharplo=0.2, sharphi=1.0)
    sources = daofind(image_data - median)

    if sources is None or len(sources) == 0:
        raise ValueError("No stars found for FWHM estimation")

    # Sort by brightness and take the n_stars brightest
    sources.sort('peak', reverse=True)
    bright_sources = sources[:min(n_stars, len(sources))]

    fwhm_measurements = []
    fit_success = []

    # Fit 2D Gaussian to each star
    for source in bright_sources:
        x_center, y_center = source['xcentroid'], source['ycentroid']

        # Extract postage stamp around star
        size = int(10)  # Size of region to fit
        x_min, x_max = int(x_center - size), int(x_center + size)
        y_min, y_max = int(y_center - size), int(y_center + size)

        # Check bounds
        if (x_min < 0 or x_max >= image_data.shape[1] or
                y_min < 0 or y_max >= image_data.shape[0]):
            continue

        star_data = image_data[y_min:y_max, x_min:x_max]

        # Create coordinate grid
        y, x = np.mgrid[:star_data.shape[0], :star_data.shape[1]]

        # Initial guess for Gaussian parameters
        amplitude = star_data.max() - star_data.min()
        x_mean = size
        y_mean = size
        sigma = 2.0

        # Create and fit 2D Gaussian model
        g_init = models.Gaussian2D(amplitude=amplitude, x_mean=x_mean, y_mean=y_mean,
                                   x_stddev=sigma, y_stddev=sigma)
        fit_g = fitting.LevMarLSQFitter()

        try:
            g = fit_g(g_init, x, y, star_data)

            # Calculate FWHM from stddev (average of x and y)
            sigma_avg = (g.x_stddev.value + g.y_stddev.value) / 2
            fwhm = sigma_avg * gaussian_sigma_to_fwhm

            # Basic sanity check on the fit
            if 0.5 < fwhm < 15:  # Reasonable FWHM range in pixels
                fwhm_measurements.append(fwhm)
                fit_success.append(True)
            else:
                fit_success.append(False)

        except Exception as e:
            fit_success.append(False)
            continue

    if not fwhm_measurements:
        raise ValueError("Could not measure FWHM for any stars")

    # Calculate statistics
    fwhm_measurements = np.array(fwhm_measurements)
    median_fwhm = np.median(fwhm_measurements)
    stats = {
        'median': median_fwhm,
        'mean': np.mean(fwhm_measurements),
        'std': np.std(fwhm_measurements),
        'min': np.min(fwhm_measurements),
        'max': np.max(fwhm_measurements),
        'n_measured': len(fwhm_measurements),
        'n_attempted': len(bright_sources),
        'success_rate': sum(fit_success) / len(fit_success)
    }

    return median_fwhm, stats


def find_stars(image_data, threshold=None, edge_buffer=20):
    """
    Find stars in the image using DAOStarFinder with enhanced sensitivity and edge handling

    Parameters:
    -----------
    image_data : numpy.ndarray
        The 2D image array
    fwhm : float
        Expected FWHM of the stars
    threshold : float, optional
        Detection threshold in sigma above background. If None, calculated adaptively.
    edge_buffer : int
        Number of pixels to exclude from the edges

    Returns:
    --------
    sources : Table
        Table of detected sources
    """
    # Get image dimensions
    ny, nx = image_data.shape
    try:
        fwhm, stats = estimate_fwhm(image_data)
    except ValueError:
        fwhm = 3.0
    # Create a mask for the edge regions
    edge_mask = np.ones_like(image_data, dtype=bool)
    edge_mask[edge_buffer:-edge_buffer, edge_buffer:-edge_buffer] = False

    # Background subtraction with local estimation
    from astropy.stats import SigmaClip
    from photutils.background import Background2D, MedianBackground

    sigma_clip = SigmaClip(sigma=3.0)
    bkg_estimator = MedianBackground()
    box_size = int(fwhm * 5)  # Adjust box size based on FWHM

    # Ensure box_size is odd
    if box_size % 2 == 0:
        box_size += 1

    # Ensure box_size is not too large compared to image
    box_size = min(box_size, nx // 4, ny // 4)

    try:
        bkg = Background2D(image_data, box_size, filter_size=3,
                           sigma_clip=sigma_clip, bkg_estimator=bkg_estimator)
        image_subtract = image_data - bkg.background
    except Exception as e:
        mean, median, std = sigma_clipped_stats(image_data, sigma=3.0)
        image_subtract = image_data - median

    # Calculate background statistics with gentler clipping
    mean, median, std = sigma_clipped_stats(image_subtract, sigma=3.0, maxiters=3)

    # Adaptive threshold based on image characteristics if not provided
    if threshold is None:
        # Calculate local SNR statistics
        p98 = np.percentile(image_subtract, 98)
        p50 = np.percentile(image_subtract, 50)
        dynamic_range = (p98 - p50) / std

        base_threshold = 3.0
        threshold = base_threshold * (1.0 + 1.0 / dynamic_range)

    # Find sources with more sensitive parameters
    daofind = DAOStarFinder(fwhm=fwhm,
                            threshold=threshold * std,
                            sharplo=0.1, sharphi=2.0,
                            roundlo=-1.0, roundhi=1.0,
                            peakmax=None)

    sources = daofind(image_subtract)




    if sources is None:
        # Reduce threshold
        # Find sources with more sensitive parameters
        daofind = DAOStarFinder(fwhm=fwhm,
                                threshold=threshold/2 * std,
                                sharplo=0.1, sharphi=2.0,
                                roundlo=-1.0, roundhi=1.0,
                                peakmax=None)

        sources = daofind(image_subtract)
        if sources is None:
            raise ValueError("No stars detected!")

    # Add an SNR filter threshold (you can adjust this value based on your needs)
    min_snr = 5.0  # Example threshold for minimum SNR
    # Filter out edge sources and apply other criteria
    good_sources = sources[
        # Remove sources near edges
        (sources['xcentroid'] > edge_buffer) &
        (sources['xcentroid'] < nx - edge_buffer) &
        (sources['ycentroid'] > edge_buffer) &
        (sources['ycentroid'] < ny - edge_buffer) &
        # Other filters
        (sources['peak'] > np.percentile(sources['peak'], 1)) &
        (sources['sharpness'] > 0.1) &
        # SNR filter
        (sources['peak'] / std > min_snr)  # SNR-based filtering
        ]

    def remove_close_sources(sources, min_separation):
        """
        Remove any sources that are too close to another source

        Parameters
        ----------
        sources : astropy.table.Table
            Source catalog with xcentroid and ycentroid columns
        min_separation : float
            Minimum allowed separation in pixels

        Returns
        -------
        astropy.table.Table
            Filtered source catalog
        """
        # Get positions
        positions = np.column_stack([sources['xcentroid'], sources['ycentroid']])

        # Calculate all pairwise distances
        distances = squareform(pdist(positions))

        # Set diagonal to infinity to avoid self-matches
        np.fill_diagonal(distances, np.inf)

        # Find sources that are too close to any other source
        too_close = np.any(distances < min_separation, axis=1)

        # Keep only sources that aren't too close
        clean_sources = sources[~too_close]


        return clean_sources

    # Deblend with larger minimum separation
    clean_sources = remove_close_sources(good_sources, min_separation=1.*fwhm)
    # Remove outliers
    clean_sources = clean_morphology_params(good_sources, sigma=3.0)
    # Sort by brightness and take the n_stars brightest
    clean_sources.sort('peak', reverse=True)
    bright_sources = clean_sources[:min(10, len(clean_sources))]
    return bright_sources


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
    edge_margin = size // 2 + 5

    # DAOStarFinder returns 'xcentroid' and 'ycentroid', but extract_stars needs 'x' and 'y'
    try:
        sources.rename_column('xcentroid', 'x')
        sources.rename_column('ycentroid', 'y')
    except KeyError as e:
        if "Column xcentroid does not exist" in str(e):
            pass
        else:
            raise
    print(sources.columns)
    # Filter sources
    good_sources = sources[
        (sources['x'] > edge_margin) &
        (sources['x'] < x_max - edge_margin) &
        (sources['y'] > edge_margin) &
        (sources['y'] < y_max - edge_margin)
        ]
    good_sources.sort('mag', reverse=True)
    ny, nx = image_data.shape
    half_size = size // 2
    if len(good_sources) == 0:
        raise ValueError("No valid stars found after edge filtering")

    nddata = NDData(data=image_data)
    valid_sources = []
    source_subset = good_sources[:1000].as_array()
    for i,row in enumerate(source_subset):
        x = row[1]#['xcentroid']
        y = row[2]#['ycentroid']

        # Integer pixel bounds for the cutout
        x0 = int(x) - half_size
        x1 = int(x) + half_size + 1
        y0 = int(y) - half_size
        y1 = int(y) + half_size + 1

        # Ensure bounds are fully inside image
        if x0 < 0 or x1 > nx or y0 < 0 or y1 > ny:
            continue

        cutout = image_data[y0:y1, x0:x1]

        if cutout.shape != (size, size):
            continue  # Something went wrong with size

        n_valid = np.count_nonzero(np.isfinite(cutout))
        if (n_valid / cutout.size) >= 0.5:
            valid_sources.append(i)
    #try:
    stars = extract_stars(nddata, good_sources[valid_sources], size=size)
    if len(stars) == 0:
        raise ValueError("No valid stars were extracted")
    return stars
    # except Exception as e:
    #     raise Exception(f"Error extracting stars: {str(e)}")
class NonCenteringEPSFBuilder(EPSFBuilder):
    def _recenter_stars(self, stars):
        """
        Override the recentering method to skip centering.
        Just return the stars as they are.
        """
        return stars
def build_psf_model(stars, oversampling=1, maxiters=10):
    """
    Build an effective PSF (ePSF) model from extracted stars

    Parameters:
    -----------
    stars : StarCutout
        Extracted star cutouts
    oversampling : int
        Oversampling factor for the ePSF
    maxiters: int
        Maximum number of iterations

    Returns:
    --------
    epsf : EPSFModel
        The effective PSF model
    """
    epsf_builder = EPSFBuilder(
        oversampling=oversampling,  # Set nominally to 1 so that there is no interpolation
        maxiters=maxiters,  # Increase iterations for better convergence
        smoothing_kernel=None,  # gives best results
        center_accuracy=1e-6,  # Tighter centering
        recentering_maxiters=20,  # More iterations for centering
        progress_bar=False
    )
    epsf, fitted_stars = epsf_builder(stars)
    return epsf

def calculate_psf(image_data, sources=None, threshold=5.0, psf_size=25, maxiters=10, edge_buffer=20):
    """
    Main function to calculate PSF from an astronomical image

    Parameters:
    -----------
    image_data : np.ndarray
        Image data as a numpy array
    sources: pd.DataFrame
        Table of detected sources (result of find_stars)
    fwhm : float
        Expected FWHM of the stars
    threshold : float
        Detection threshold in sigma above background
    psf_size : int
        Size of the PSF stamp in pixels
    maxiters: int
        Maximum number of iterations

    Returns:
    --------
    epsf : EPSFModel
        The effective PSF model
    sources : Table
        Table of detected sources
    """
    if sources is None:
        # Find stars
        sources = find_stars(image_data, threshold=threshold, edge_buffer=edge_buffer)

    # Extract PSFs
    stars = extract_star_psfs(image_data, sources, size=psf_size)

    # Build PSF model
    epsf = build_psf_model(stars, maxiters=maxiters)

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
    else:
        plt.show()

def create_epsf(image, sources=None, save_path=None, maxiters=10, edge_buffer=20, psf_size=25):
    """
    Create an effective PSF model from an astronomical image
    Args:
        image: image in numpy array
        save_path: path to save the PSF image (default None)

    Returns:

    """
    epsf, sources = calculate_psf(image, sources=sources, maxiters=maxiters, edge_buffer=edge_buffer, psf_size=psf_size)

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
