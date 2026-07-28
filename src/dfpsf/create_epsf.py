import numpy as np
from astropy.nddata import NDData
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from photutils.psf import EPSFBuilder, extract_stars


import gc

GiB = 1024 ** 3

def _bytes_from_gb(gb: float) -> int:
    return int(gb * GiB)

def _safe_working_image(image_data: np.ndarray) -> np.ndarray:
    """
    Ensure we operate in float32 to cut RAM in half vs float64.
    This returns a view if already float32; otherwise a copy.
    """
    if image_data.dtype == np.float32:
        return image_data
    return np.asarray(image_data, dtype=np.float32)

def _should_tile(image_data: np.ndarray, ram_bytes: int, safety: float = 0.65) -> bool:
    """
    Very rough heuristic: star finding can temporarily require ~2–3x image size
    if you do full-frame background + subtraction arrays.
    """
    base = image_data.nbytes
    return (base * 3) > (ram_bytes * safety)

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
    params = ["roundness1", "roundness2", "sharpness"]

    # Create a mask that starts as all True
    total_mask = np.ones(len(table), dtype=bool)

    for param in params:
        # Get robust statistics of the parameter distribution
        mean, median, std = sigma_clipped_stats(table[param])

        # Create dynamic threshold based on population statistics
        mask = np.abs(table[param] - median) < sigma * std

        # Print stats for this parameter
        np.sum(~mask)

        # Combine with existing mask
        total_mask &= mask

    # Apply the final mask
    cleaned_table = table[total_mask]

    # Print final statistics
    len(table) - len(cleaned_table)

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
    import numpy as np
    from astropy.modeling import fitting, models
    from astropy.stats import gaussian_sigma_to_fwhm, sigma_clipped_stats

    # First find some stars using a rough initial FWHM guess
    mean, median, std = sigma_clipped_stats(image_data, sigma=3.0)
    daofind = DAOStarFinder(fwhm=3.0, threshold=5.0 * std, sharplo=0.2, sharphi=1.0)
    sources = daofind(image_data - median)

    if sources is None or len(sources) == 0:
        raise ValueError("No stars found for FWHM estimation")

    # Sort by brightness and take the n_stars brightest
    sources.sort("peak", reverse=True)
    bright_sources = sources[: min(n_stars, len(sources))]

    fwhm_measurements = []
    fit_success = []

    # Fit 2D Gaussian to each star
    for source in bright_sources:
        x_center, y_center = source["xcentroid"], source["ycentroid"]

        # Extract postage stamp around star
        size = int(10)  # Size of region to fit
        x_min, x_max = int(x_center - size), int(x_center + size)
        y_min, y_max = int(y_center - size), int(y_center + size)

        # Check bounds
        if (
            x_min < 0
            or x_max >= image_data.shape[1]
            or y_min < 0
            or y_max >= image_data.shape[0]
        ):
            continue

        star_data = image_data[y_min:y_max, x_min:x_max]

        # Create coordinate grid
        y, x = np.mgrid[: star_data.shape[0], : star_data.shape[1]]

        # Initial guess for Gaussian parameters
        amplitude = star_data.max() - star_data.min()
        x_mean = size
        y_mean = size
        sigma = 2.0

        # Create and fit 2D Gaussian model
        g_init = models.Gaussian2D(
            amplitude=amplitude,
            x_mean=x_mean,
            y_mean=y_mean,
            x_stddev=sigma,
            y_stddev=sigma,
        )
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

        except Exception:
            fit_success.append(False)
            continue

    if not fwhm_measurements:
        raise ValueError("Could not measure FWHM for any stars")

    # Calculate statistics
    fwhm_measurements = np.array(fwhm_measurements)
    median_fwhm = np.median(fwhm_measurements)
    stats = {
        "median": median_fwhm,
        "mean": np.mean(fwhm_measurements),
        "std": np.std(fwhm_measurements),
        "min": np.min(fwhm_measurements),
        "max": np.max(fwhm_measurements),
        "n_measured": len(fwhm_measurements),
        "n_attempted": len(bright_sources),
        "success_rate": sum(fit_success) / len(fit_success),
    }

    return median_fwhm, stats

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
        from scipy.spatial import cKDTree

        if len(sources) == 0:
            return sources

        positions = np.column_stack([sources["xcentroid"], sources["ycentroid"]])
        tree = cKDTree(positions)

        # For each point, count neighbors within radius (includes itself)
        neighbors = tree.query_ball_point(positions, r=min_separation)

        # too_close if it has any neighbor besides itself
        too_close = np.array([len(nbrs) > 1 for nbrs in neighbors], dtype=bool)
        return sources[~too_close]

def find_stars(image_data, threshold=None, edge_buffer=20, ram_bytes=None,
               max_stars=25, sharplo=0.1, sharphi=2.0, roundlo=-1.0, roundhi=1.0):
    """
    Find stars in the image using DAOStarFinder with enhanced sensitivity and edge handling.

    RAM behavior:
    - If ram_bytes is provided and the image is "too big", skip Background2D and use a
      lightweight median background estimate (from a subsample) to avoid large extra arrays.
    """
    import numpy as np
    from astropy.stats import sigma_clipped_stats
    from photutils.detection import DAOStarFinder

    ny, nx = image_data.shape

    # --- Estimate FWHM (unchanged) ---
    try:
        fwhm, stats = estimate_fwhm(image_data)
    except ValueError:
        fwhm = 3.0

    # --- Decide whether to avoid Background2D (RAM guard) ---
    # Roughly, Background2D + subtraction can create multiple full-frame arrays.
    # Use a conservative heuristic.
    use_light_bkg = False
    if ram_bytes is not None:
        # estimate peak ~3x input (very rough but safe)
        if (image_data.nbytes * 3) > (0.65 * ram_bytes):
            use_light_bkg = True

    # --- Background subtraction ---
    if use_light_bkg:
        # Lightweight: estimate background from a subsample, then subtract median.
        # This avoids creating a full-size background model array.
        sample = image_data[::8, ::8]
        mean, median, std = sigma_clipped_stats(sample, sigma=3.0, maxiters=3)
        image_subtract = image_data - median
    else:
        from astropy.stats import SigmaClip
        from photutils.background import Background2D, MedianBackground

        sigma_clip = SigmaClip(sigma=3.0)
        bkg_estimator = MedianBackground()
        box_size = int(fwhm * 5)

        if box_size % 2 == 0:
            box_size += 1
        box_size = min(box_size, max(8, nx // 4), max(8, ny // 4))

        try:
            bkg = Background2D(
                image_data,
                box_size,
                filter_size=3,
                sigma_clip=sigma_clip,
                bkg_estimator=bkg_estimator,
            )
            image_subtract = image_data - bkg.background
        except Exception:
            mean, median, std = sigma_clipped_stats(image_data, sigma=3.0)
            image_subtract = image_data - median

    # --- Background stats on the subtracted image (same idea as before) ---
    mean, median, std = sigma_clipped_stats(image_subtract, sigma=3.0, maxiters=3)
    if std <= 0 or not np.isfinite(std):
        raise ValueError("Background std is invalid; cannot detect sources.")

    # --- Adaptive threshold if not provided (same logic) ---
    if threshold is None:
        p98 = np.percentile(image_subtract, 98)
        p50 = np.percentile(image_subtract, 50)
        dynamic_range = (p98 - p50) / std if std > 0 else 1.0

        base_threshold = 3.0
        threshold = base_threshold * (1.0 + 1.0 / max(dynamic_range, 1e-6))

    # --- Find sources ---
    daofind = DAOStarFinder(
        fwhm=fwhm,
        threshold=threshold * std,
        sharplo=sharplo,
        sharphi=sharphi,
        roundlo=roundlo,
        roundhi=roundhi,
        peakmax=None,
    )

    sources = daofind(image_subtract)

    if sources is None:
        # Retry with lower threshold
        daofind = DAOStarFinder(
            fwhm=fwhm,
            threshold=(threshold / 2) * std,
            sharplo=sharplo,
            sharphi=sharphi,
            roundlo=roundlo,
            roundhi=roundhi,
            peakmax=None,
        )
        sources = daofind(image_subtract)
        if sources is None:
            # Free memory before raising
            del image_subtract
            gc.collect()
            raise ValueError("No stars detected!")

    # --- Edge filtering & basic quality cuts (same as before) ---
    min_snr = 5.0
    good_sources = sources[
        (sources["xcentroid"] > edge_buffer)
        & (sources["xcentroid"] < nx - edge_buffer)
        & (sources["ycentroid"] > edge_buffer)
        & (sources["ycentroid"] < ny - edge_buffer)
        & (sources["peak"] > np.percentile(sources["peak"], 1))
        & (sources["sharpness"] > sharplo)
        & ((sources["peak"] / std) > min_snr)
    ]

    # --- Remove close sources (KDTree version from step 1) ---
    clean_sources = remove_close_sources(good_sources, min_separation=1.0 * fwhm)

    # --- Remove morphology outliers (FIX: use clean_sources, not good_sources) ---
    clean_sources = clean_morphology_params(clean_sources, sigma=3.0)

    # --- Sort by brightness and keep top N ---
    clean_sources.sort("peak", reverse=True)
    bright_sources = clean_sources[: min(max_stars, len(clean_sources))]

    # --- Free the big temporary array ASAP ---
    del image_subtract
    gc.collect()

    return bright_sources


def _subtract_cutout_backgrounds(stars, annulus_fraction=0.75):
    """Remove a local background pedestal from each extracted star cutout.

    ``find_stars`` subtracts a background before *detecting* sources, but the
    cutouts handed to ``EPSFBuilder`` are taken from the raw image, so any sky
    or galaxy pedestal survives into the ePSF.  On the small stamps used by
    demo1 that is negligible; on stamps large enough to sample a PSF's wings the
    pedestal covers most of the cutout area and dominates the curve of growth,
    which makes the model measure far broader than the true PSF.

    The level is estimated as the sigma-clipped median outside
    ``annulus_fraction`` of the stamp half-width, where the PSF contributes
    least, and subtracted from the whole cutout.
    """
    from astropy.stats import sigma_clipped_stats

    for star in stars:
        data = np.asarray(star.data, dtype=float)
        ny, nx = data.shape
        y, x = np.indices(data.shape)
        radius = np.hypot(y - (ny - 1) / 2, x - (nx - 1) / 2)
        outer = radius >= annulus_fraction * min(ny, nx) / 2
        if not outer.any():
            continue
        values = data[outer & np.isfinite(data)]
        if values.size == 0:
            continue
        _, level, _ = sigma_clipped_stats(values, sigma=3.0, maxiters=5)
        if np.isfinite(level):
            star._data = data - level
    return stars


def extract_star_psfs(image_data, sources, size=15, subtract_local_background=False,
                      annulus_fraction=0.75):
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
        sources.rename_column("xcentroid", "x")
        sources.rename_column("ycentroid", "y")
    except KeyError as e:
        if "Column xcentroid does not exist" in str(e):
            pass
        else:
            raise
    # Filter sources
    good_sources = sources[
        (sources["x"] > edge_margin)
        & (sources["x"] < x_max - edge_margin)
        & (sources["y"] > edge_margin)
        & (sources["y"] < y_max - edge_margin)
    ]
    good_sources.sort("mag", reverse=True)
    ny, nx = image_data.shape
    half_size = size // 2
    if len(good_sources) == 0:
        raise ValueError("No valid stars found after edge filtering")

    nddata = NDData(data=image_data)
    valid_sources = []
    source_subset = good_sources[:1000].as_array()
    for i, row in enumerate(source_subset):
        x = row[1]  # ['xcentroid']
        y = row[2]  # ['ycentroid']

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
    # try:
    stars = extract_stars(nddata, good_sources[valid_sources], size=size)
    if len(stars) == 0:
        raise ValueError("No valid stars were extracted")
    if subtract_local_background:
        stars = _subtract_cutout_backgrounds(stars, annulus_fraction=annulus_fraction)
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
        progress_bar=False,
    )
    epsf, fitted_stars = epsf_builder(stars)
    return epsf


def calculate_psf(image_data, sources=None, threshold=5.0, psf_size=25, maxiters=10,
                  edge_buffer=20, ram_gb=4.0, max_stars=25, subtract_local_background=False,
                  annulus_fraction=0.75, sharplo=0.1, sharphi=2.0, roundlo=-1.0, roundhi=1.0):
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
    ram_gb: float
        RAM budget in GB (Default 4)

    Returns:
    --------
    epsf : EPSFModel
        The effective PSF model
    sources : Table
        Table of detected sources
    """
    if sources is None:
        # Find stars
        sources = find_stars(image_data, threshold=threshold, edge_buffer=edge_buffer,
                             max_stars=max_stars, sharplo=sharplo, sharphi=sharphi,
                             roundlo=roundlo, roundhi=roundhi)

    # Extract PSFs
    stars = extract_star_psfs(image_data, sources, size=psf_size,
                              subtract_local_background=subtract_local_background,
                              annulus_fraction=annulus_fraction)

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
    im = axs[0, 0].imshow(image_data, origin="lower", cmap="viridis")
    axs[0, 0].set_title("Original Image")
    axs[0, 0].axis("equal")
    fig.colorbar(im, ax=axs[0, 0], fraction=0.046, pad=0.04)

    # Second plot: 2D PSF model
    im = axs[0, 1].imshow(epsf.data, origin="lower", cmap="viridis")
    axs[0, 1].set_title("2D PSF Model")
    axs[0, 1].axis("equal")
    fig.colorbar(im, ax=axs[0, 1], fraction=0.046, pad=0.04)

    # Third plot: X cross-section
    center_y, center_x = epsf.data.shape[0] // 2, epsf.data.shape[1] // 2
    axs[1, 0].plot(epsf.data[center_y, :])
    axs[1, 0].set_title("X Cross-section")
    axs[1, 0].set_xlabel("Pixel")
    axs[1, 0].set_ylabel("Intensity")

    # Fourth plot: Y cross-section
    axs[1, 1].plot(epsf.data[:, center_x])
    axs[1, 1].set_title("Y Cross-section")
    axs[1, 1].set_xlabel("Pixel")
    axs[1, 1].set_ylabel("Intensity")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def create_epsf(
    image, sources=None, save_path=None, maxiters=10, edge_buffer=20, psf_size=25, ram_gb=4.0,
    max_stars=25, subtract_local_background=False, annulus_fraction=0.75,
    sharplo=0.1, sharphi=2.0, roundlo=-1.0, roundhi=1.0
):
    """
    Create an effective PSF model from an astronomical image
    Parameters
    ----------
    image: npt.NDArray 
        Image in numpy array
    source: list[float]
        List of sources
    save_path: str
        path to save the PSF image (default None)
    maxiter: int
        Maximum iterations for calculating PSF
    edge_buffer: int
        Buffer size on all edges 
    psf_size: int
        Size of output PSF
    ram_gb: float
        RAM budget in GB (Default 4)
    max_stars: int
        Maximum number of stars retained for the ePSF, brightest first (default 25)
    subtract_local_background: bool
        If True, subtract a per-cutout background level measured in an outer
        annulus before building the model.  Off by default so existing results
        are unchanged; strongly recommended for stamps large enough to sample
        the PSF wings, where an unsubtracted pedestal dominates the curve of
        growth.
    annulus_fraction: float
        Inner radius of the background annulus, as a fraction of the stamp
        half-width (default 0.75)
    sharplo, sharphi, roundlo, roundhi: float
        DAOStarFinder morphology cuts.  Tighten these to reject clusters and
        HII regions in galaxy-dominated fields.
    
    
    Returns:
    npt.NDArray: ePSF as a numpy array
    list: List of sources used to construct ePSF
    """
    epsf, sources = calculate_psf(
        image,
        sources=sources,
        maxiters=maxiters,
        edge_buffer=edge_buffer,
        psf_size=psf_size,
        ram_gb=ram_gb,
        max_stars=max_stars,
        subtract_local_background=subtract_local_background,
        annulus_fraction=annulus_fraction,
        sharplo=sharplo,
        sharphi=sharphi,
        roundlo=roundlo,
        roundhi=roundhi,
    )

    # Plot the PSF model
    if save_path:
        plot_psf(image, epsf, save_path=save_path)

    return epsf.data, sources
