import os.path
from tqdm import tqdm
import torch
import torch.nn.functional as F
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib.pyplot as plt
import numpy as np
from astropy.nddata import Cutout2D
from dfpsf.create_epsf import create_epsf
from dfpsf.doubleKernel.matchingPSF import optimize_psf_langevin
import cmcrameri.cm as cmc
from dfpsf.utils import twodgauss_multimodal, twodgauss_multimodal_vectorized, convolve
import warnings
import random

warnings.filterwarnings("ignore", module="astropy")
warnings.filterwarnings("ignore", module="photutils")
import psutil
import logging
from dfpsf.logger import setup_logger
import multiprocessing as mp

DEVICE = "cpu"
<<<<<<< HEAD
=======
KERNEL_SIZE = 3
>>>>>>> 69e0f4ae5052dfb144bdc995bce2da15bedf21f9
setup_logger("log.log")
logger = logging.getLogger(__name__)


def estimate_rotation_angle(header):
    """
    Estimate image rotation angle in degrees from the PC matrix in WCS.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header containing WCS with PC matrix.

    Returns
    -------
    float
        Rotation angle in degrees (positive = counter-clockwise).
    """
    w = WCS(header)

    pc = w.pixel_scale_matrix  # 2x2 matrix
    angle_rad = np.arctan2(pc[0, 1], pc[0, 0])  # atan2(PC1_2, PC1_1)
    angle_deg = np.degrees(angle_rad)
    return angle_deg


def create_image_tiles(
    data,
    wcs,
    output_dir,
    output_prefix,
    save_intermediate=True,
    tile_size=(1000, 1000),
    positions=None,
    grid_size=(3, 3),
    buffer_size=250,
<<<<<<< HEAD
    kernel_size=7,
=======
>>>>>>> 69e0f4ae5052dfb144bdc995bce2da15bedf21f9
):
    """
    Create cutouts from a FITS image at specific positions or in a grid pattern with a buffer zone around the edges.

    Parameters:
    -----------
    data : numpy.ndarray
        Image data from the FITS file
    header : astropy.io.fits.header.Header
        Header of the FITS file
    output_dir : str
        Path to the output directory
    output_prefix : str
        Prefix for output files (will be saved as {output_prefix}_tile_{idx}.fits)
    save_intermediate : bool, optional
        Boolean to determine whether or not to save intermediate files. Defaults to True.
    tile_size : tuple of int
        Size of each tile in pixels (width, height)
    positions : list of tuples or None
        List of (x, y) positions for the center of each tile
        If None, positions will be created based on grid_size
    grid_size : tuple of int
        Number of tiles in grid (rows, columns) if positions is None
    buffer_size : int
        Size of the buffer zone around the edges of the image

    Returns:
    --------
    list of Cutout2D objects, list of positions
    """
    # Get WCS if available (for proper coordinate handling)
    # try:
    #      wcs = WCS(header)
    # except:
    #     wcs = None
    # Get image dimensions
    image_height, image_width = data.shape
    # If positions aren't provided, create a grid based on specified grid_size
    if positions is None:
        positions = []
        rows, cols = grid_size
        # Calculate step sizes for even spacing
        x_step = (
            (image_width - 2 * buffer_size) // max(1, cols - 1)
            if cols > 1
            else (image_width - 2 * buffer_size)
        )
        y_step = (
            (image_height - 2 * buffer_size) // max(1, rows - 1)
            if rows > 1
            else (image_height - 2 * buffer_size)
        )

        # Generate positions based on the grid size
        for i in range(rows):
            for j in range(cols):
                # For single row/column, center in the available space
                if cols == 1:
                    x = image_width // 2
                else:
                    x = buffer_size + j * x_step
                if rows == 1:
                    y = image_height // 2
                else:
                    y = buffer_size + i * y_step
                positions.append((x, y))

    # Create cutouts
    cutouts = []
    for idx, (center_x, center_y) in enumerate(positions):
        # Create the cutout with buffer zone
        cutout = Cutout2D(
            data,
            position=(center_x, center_y),
            size=(tile_size[0] + 2 * buffer_size, tile_size[1] + 2 * buffer_size),
            wcs=wcs,
            mode="partial",
        )
        cutouts.append(cutout.data)
        if save_intermediate:
            # Create a new FITS HDU with the cutout data
            new_hdu = fits.PrimaryHDU(cutout.data)
            # Update the header with WCS info if available
            if wcs is not None and cutout.wcs is not None:
                new_hdu.header.update(cutout.wcs.to_header())
            # Save the cutout
            new_hdul = fits.HDUList([new_hdu])
            os.makedirs(f"{output_dir}/tiles", exist_ok=True)
            output_file = f"{output_dir}/tiles/{output_prefix}_tile_{idx}.fits"
            new_hdul.writeto(output_file, overwrite=True)

    return cutouts, positions


def visualize_tiles(
    fits_file,
    tile_size=(1000, 1000),
    positions=None,
    grid_size=(3, 3),
    output_folder=None,
):
    """
    Visualize the tiling of a FITS image.

    Parameters:
    -----------
    fits_file : str, np.ndarray
        Path to the FITS file
    tile_size : tuple of int
        Size of each tile in pixels (width, height)
    positions : list of tuples or None
        List of (x, y) positions for the center of each tile
        If None, positions will be created based on grid_size
    grid_size : tuple of int
        Number of tiles in grid (rows, columns) if positions is None
    """
    # Open the FITS file
    if type(fits_file) is str:
        hdul = fits.open(fits_file)
        data = hdul[0].data
        hdul.close()
    else:
        data = fits_file
    # Get image dimensions
    image_height, image_width = data.shape
    # If positions aren't provided, create a grid based on specified grid_size
    if positions is None:
        positions = []
        rows, cols = grid_size
        # Leave margin around edges to keep full tiles within the image
        margin_x = tile_size[0] // 2
        margin_y = tile_size[1] // 2
        # Calculate available space after accounting for margins
        available_width = image_width - 2 * margin_x
        available_height = image_height - 2 * margin_y
        # Calculate step sizes for even spacing
        x_step = available_width // max(1, cols - 1) if cols > 1 else available_width
        y_step = available_height // max(1, rows - 1) if rows > 1 else available_height
        # Generate positions based on the grid size
        for i in range(rows):
            for j in range(cols):
                # For single row/column, center in the available space
                if cols == 1:
                    x = margin_x + available_width // 2
                else:
                    x = margin_x + j * x_step
                if rows == 1:
                    y = margin_y + available_height // 2
                else:
                    y = margin_y + i * y_step
                positions.append((x, y))
    # Create a plot to visualize the tiling
    plt.figure(figsize=(12, 10))
    data_visualize = np.log10(np.where(data < 1e-8, 1e-18, data))
    plt.imshow(
        data_visualize,
        cmap=cmc.lipari,
        origin="lower",
        vmin=0,
        vmax=np.nanpercentile(data_visualize, 99),
    )
    # Draw tile boundaries
    half_width = tile_size[0] // 2
    half_height = tile_size[1] // 2
    for idx, (center_x, center_y) in enumerate(positions):
        # Calculate tile corners
        left = max(0, center_x - half_width)
        right = min(image_width - 1, center_x + half_width)
        bottom = max(0, center_y - half_height)
        top = min(image_height - 1, center_y + half_height)
        # Draw rectangle
        plt.plot(
            [left, right, right, left, left],
            [bottom, bottom, top, top, bottom],
            "r-",
            linewidth=2,
        )
        # Draw center
        plt.plot(center_x, center_y, "ko")
        # Add tile number
        plt.text(
            center_x,
            center_y,
            f"{idx + 1}",
            color="white",
            fontsize=12,
            ha="center",
            va="center",
            bbox=dict(facecolor="black", alpha=0.7, pad=2),
        )
    rows, cols = grid_size if positions is None else (1, len(positions))
    plt.title(
        f"FITS Image Tiling - {rows}x{cols} Grid with {tile_size[0]}x{tile_size[1]} pixel tiles"
    )
    plt.colorbar(label="Flux", shrink=0.54)
    plt.tight_layout()
    if output_folder:
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        plt.savefig(f"{output_folder}/tile_visualization.png")
    else:
        plt.show()

    return None


def create_epsf_tile(tile_ct):
    """
    Create ePSF for a single tile
    Before running create_epsf we remove any hotpixels

    Parameters
    ----------
    tile_ct : int
        Current tile

    Returns
    -------
    tile_ct : int
        current tile
    psf1: torch.Tensor
        PSF 1
    psf2: torch.Tensor
        PSF 2
    """
    image1_path = f"./tiles/image1_tile_{tile_ct}.fits"
    image2_path = f"./tiles/image2_tile_{tile_ct}.fits"
    image1_clean = fits.open(image1_path)[0].data
    image2_clean = fits.open(image2_path)[0].data

    try:  # Create epsfs
        psf1, _ = create_epsf(image1_clean, maxiters=20)
        psf2, _ = create_epsf(image2_clean, maxiters=20)
        psf1 = psf1[1:-1, 1:-1]
        psf2 = psf2[1:-1, 1:-1]
        fits.writeto(f"./tiles/epsf_tile_{tile_ct}_narrow.fits", psf1, overwrite=True)
        fits.writeto(
            f"./tiles/epsf_tile_{tile_ct}_continuum.fits", psf2, overwrite=True
        )
    except ValueError:  # No stars found
        psf1, psf2 = None, None
    return tile_ct, psf1, psf2


def process_psf_pair(tile_ct, psf1, psf2, cen, n_components, device, seed=None):
    """
    Calculate convolutional kernels for a PSF pair

    Parameters
    ----------
    tile_ct : int
        Tile number
    psf1 : torch.Tensor
        psf1
    psf2: torch.Tensor
        psf2
    cen: int
        Center of the kernel
    n_components: int
        Number of Gaussian components
    device: str
        Device to use for processing ('cpu' or 'cuda')
    seed: int, optional
        Random seed for reproducibility

    Returns
    -------
    tile_ct: int
        Tile number
    best_params: torch.Tensor
        Parameters (e.g., dx, dy, sigma, q, pa, weights) that yielded the lowest loss.
    """
    # Set seed for reproducibility if provided
    if seed is not None:
        import torch
        import numpy as np
        import random

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # Also set CUDA seeds if available
        np.random.seed(seed)
        random.seed(seed)
        # Set deterministic behavior for PyTorch
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Use CPU for processing
    if psf1 is not None and psf2 is not None:
        psf1_corr = psf1 - np.min(psf1)
        psf2_corr = psf2 - np.min(psf2)
        psf1_tensor = torch.tensor(psf1_corr, dtype=torch.float32, device=device)
        psf2_tensor = torch.tensor(psf2_corr, dtype=torch.float32, device=device)

        best_params, _ = optimize_psf_langevin(
            psf1_tensor,
            psf2_tensor,
            cen=cen,
            n_steps=10000,
            use_multimodal=True,
            n_components=n_components,
            device=device,
            verbose=False,
            seed=seed,  # Pass the seed to optimize_psf_langevin if it supports it
        )

        return tile_ct, best_params
    else:
        return None


GLOBAL_SEED = 42


def set_global_seed(seed):
    """Set all random seeds to ensure reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Also set CUDA seeds if available
    np.random.seed(seed)
    random.seed(seed)
    # Set deterministic behavior for PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set Python hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    # logger.info(f"All random seeds set to {seed}")


def bind_worker_to_core(core_id):
    """Bind a worker process to a specific CPU core."""
    try:
        p = psutil.Process()
        p.cpu_affinity([core_id])
        logger.debug(f"Process bound to core {core_id}")
    except AttributeError:
        logger.warning(
            "Could not set CPU affinity - may not be supported on this platform"
        )


def interpolate_from_tiles(original_shape, positions, **param_dict):
    """
    Interpolate parameters from individual tiles to cover the full image using RBFInterpolator
    (supports extrapolation beyond the convex hull of points).

    Parameters
    ----------
    original_shape : tuple
        Shape of the original image (height, width)
    positions : list
        List of (y, x) positions of PSFs
    param_dict : dict
        Dictionary of parameter lists

    Returns
    -------
    results: dict
        Dictionary of interpolated parameters with the same keys as param_dict
    """
    import numpy as np
    import torch
    from scipy.interpolate import RBFInterpolator

    points = np.array(positions)
    grid_y, grid_x = np.mgrid[0 : original_shape[0], 0 : original_shape[1]]
    grid_coords = np.vstack((grid_x.flatten(), grid_y.flatten())).T

    results = {}

    for param_name, vals_tiles in param_dict.items():
        if param_name in ("s1", "o1"):
            # Scalar values per tile
            values = np.array(
                [
                    val.item() if isinstance(val, torch.Tensor) else val
                    for val in vals_tiles
                ],
                dtype=np.float32,
            )

            if values.ndim != 1:
                raise ValueError(
                    f"{param_name} values must be 1D. Got shape {values.shape}"
                )

            # RBF interpolation (linear kernel works well for smooth extrapolation)
            interpolator = RBFInterpolator(points, values, kernel="linear")
            interpolated = interpolator(grid_coords).reshape(original_shape)

            results[param_name] = (
                torch.tensor(interpolated, dtype=torch.float32)
                if isinstance(vals_tiles[0], torch.Tensor)
                else interpolated
            )

        else:
            # Multi-component values per tile
            num_values = len(vals_tiles[0])
            param_results = []

            for i in range(num_values):
                values = np.array(
                    [
                        vals[i].cpu().numpy()
                        if isinstance(vals[i], torch.Tensor)
                        else vals[i]
                        for vals in vals_tiles
                    ],
                    dtype=np.float32,
                )

                interpolator = RBFInterpolator(points, values, kernel="linear")
                interpolated = interpolator(grid_coords).reshape(original_shape)

                if isinstance(vals_tiles[0][i], torch.Tensor):
                    interpolated = torch.tensor(interpolated, dtype=torch.float32)

                param_results.append(interpolated)

            results[param_name] = param_results

    return results


def epsf_wrapper(args):
    """Wrapper for creating ePSF tiles with proper seed management."""
    tile_ct, core_id = args
    # Set unique seed for this process based on tile count and core id
    process_seed = GLOBAL_SEED  # + (tile_ct * 1000) + core_id
    set_global_seed(process_seed)

    bind_worker_to_core(core_id)
    torch.set_num_threads(1)

    # logger.debug(f"Starting ePSF creation for tile {tile_ct} on core {core_id} with seed {process_seed}")
    result = create_epsf_tile(tile_ct)
    logger.debug(f"Completed ePSF creation for tile {tile_ct}")
    return result


def process_all_tiles(num_tiles, n_jobs=None):
    """Process all tiles to extract PSFs using multiprocessing."""
    if n_jobs is None:
        n_jobs = min(num_tiles, psutil.cpu_count(logical=False))

    # logger.info(f"Processing {num_tiles} tiles using {n_jobs} worker processes")

    psf1_list = {}
    psf2_list = {}
    physical_cores = psutil.cpu_count(logical=False)

    # Create arguments with appropriate core assignment and explicit seed control
    args_list = [(tile_ct, tile_ct % physical_cores) for tile_ct in range(num_tiles)]

    # Use context manager to ensure proper cleanup
    ctx = mp.get_context("spawn")  # Use spawn to prevent inheriting global state
    with ctx.Pool(processes=n_jobs) as pool:
        # Process tiles with progress bar
        for tile_ct, psf1, psf2 in tqdm(
            pool.imap(epsf_wrapper, args_list), total=num_tiles, desc="Extracting PSFs"
        ):
            psf1_list[tile_ct] = psf1
            psf2_list[tile_ct] = psf2

    logger.info(f"Completed PSF extraction for {len(psf1_list)} tiles")
    return psf1_list, psf2_list


def process_wrapper(args, kernel_size: int = 7):
    """Wrapper for processing PSF pairs with explicit control over randomness."""
    tile_ct, psf1, psf2, core_id = args
    # Set unique seed for this process
    process_seed = GLOBAL_SEED  # + (tile_ct * 100) + core_id
    set_global_seed(process_seed)

    bind_worker_to_core(core_id)
    torch.set_num_threads(1)

    # logger.debug(f"Starting SGLD for tile {tile_ct} on core {core_id} with seed {process_seed}")
    # Process the PSF pair with fixed settings
    result = process_psf_pair(
        tile_ct,
        psf1,
        psf2,
        cen=kernel_size,
        n_components=3,
        device=DEVICE,
        seed=process_seed,
    )
    logger.debug(f"Completed SGLD for tile {tile_ct}")
    return result


def run_multiprocessing(psf_pairs, max_workers=None):
    """Run the PSF matching on multiple processes with controlled execution."""
    if max_workers is None:
        max_workers = min(len(psf_pairs), psutil.cpu_count(logical=False))

    logger.info(
        f"Running SGLD on {len(psf_pairs)} PSF pairs using {max_workers} workers"
    )

    # Create arguments with tile information and core assignment
    # Include core_id in the args for deterministic seed generation
    args_list = [
        (tile_ct, psf1, psf2, i % psutil.cpu_count(logical=False))
        for i, (tile_ct, psf1, psf2) in enumerate(psf_pairs)
    ]

    # Process with controlled execution
    ctx = mp.get_context("spawn")  # Use spawn to ensure clean environment per process
    results = []

    with ctx.Pool(processes=max_workers) as pool:
        # Add a small delay between process starts to avoid resource contention
        for result in tqdm(
            pool.imap(process_wrapper, args_list),
            total=len(psf_pairs),
            desc="Running SGLD on tiles",
        ):
            results.append(result)

    return results


def plot_pkc(psf1, psf2, kernel1, kernel2, s1, o1):
    """
    Plot psf, kernel, and convolution for both psf1 and psf2

    Parameters
    ----------
    psf1 : torch.Tensor
        PSF 1
    psf2 : torch.Tensor
        PSF 2
    kernel1 : torch.Tensor
        Computed kernel associated with PSF 1
    kernel2 : torch.Tensor
        Computed kernel associated with PSF 2
    s1 : torch.Tensor
        Scaling for PSF 1
    o1 : torch.Tensor
        Offset for PSF 1
    """
    best_fit1 = s1 * convolve(psf1, kernel1) + o1
    best_fit2 = convolve(psf2, kernel2)
    fig, axs = plt.subplots(3, 2, figsize=(8, 8))

    # Define the images and titles
    images = [
        (psf1, "PSF1"),
        (psf2, "PSF2"),
        (kernel1, "Kernel 1"),
        (kernel2, "Kernel 2"),
        (best_fit1, "Convolution 1"),
        (best_fit2, "Convolution 2"),
    ]
    # Process images in pairs
    for i in range(0, len(images), 2):
        # Get the pair of images
        img1, title1 = images[i]
        img2, title2 = images[i + 1]
        img1 = img1  # / img1.max()
        img2 = img2  # / img2.max()
        if i == 1:
            img1 = s1 * img1 + o1
        # Find shared min and max for the pair
        vmin = min(img1.min(), img2.min())
        vmax = max(img1.max(), img2.max())
        # Plot both images with shared limits
        try:
            im1 = axs[i // 2, 0].imshow(
                img1.cpu().numpy(),
                origin="lower",
                vmin=vmin,
                vmax=vmax,
                cmap=cmc.lipari,
            )
            im2 = axs[i // 2, 1].imshow(
                img2.cpu().numpy(),
                origin="lower",
                vmin=vmin,
                vmax=vmax,
                cmap=cmc.lipari,
            )
        except AttributeError:
            im1 = axs[i // 2, 0].imshow(
                img1, origin="lower", vmin=vmin, vmax=vmax, cmap=cmc.lipari
            )
            im2 = axs[i // 2, 1].imshow(
                img2, origin="lower", vmin=vmin, vmax=vmax, cmap=cmc.lipari
            )
        # Set titles
        axs[i // 2, 0].set_title(title1)
        axs[i // 2, 1].set_title(title2)
        # Add colorbars
        fig.colorbar(im1, ax=axs[i // 2, 0], fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=axs[i // 2, 1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    return None


def reconstruct_from_tile_values(vals_tiles, original_shape, positions, tile_size):
    """
    Create a tensor with original image dimensions and fill with values from tiles.

    Parameters:
    -----------
    vals_tiles : list
        List of values (one value per tile)
    original_shape : tuple
        Shape of the original image (height, width)
    positions : list of tuples
        List of (x, y) positions for the center of each tile
    tile_size : tuple
        Size of each tile in pixels (width, height)

    Returns:
    --------
    torch.Tensor with the reconstructed values
    """
    # Determine number of values per tile
    num_values = len(vals_tiles[0])

    # Create empty tensors for each value type
    results = [
        torch.zeros(original_shape, dtype=torch.float32) for _ in range(num_values)
    ]

    # Calculate half sizes for tile offsets
    half_width = tile_size[0] // 2
    half_height = tile_size[1] // 2

    # For each tile and its value list
    for (center_x, center_y), values in zip(positions, vals_tiles):
        # Calculate the bounding box of this tile
        x_min = max(0, center_x - half_width)
        y_min = max(0, center_y - half_height)
        x_max = min(original_shape[1], center_x + half_width)
        y_max = min(original_shape[0], center_y + half_height)

        # Assign each value to the corresponding region in its result tensor
        for i, value in enumerate(values):
            results[i][y_min:y_max, x_min:x_max] = value

    return results


def collect_params(best_params_dict, num_tiles, n_components, size, device):
    """
    Helper function to collect parameters for multi gaussian kernels

    """
    kernel1_dict = {}
    kernel2_dict = {}
    offsets_dict = {}

    k1_params_list = []
    dx1_params_list = []
    dy1_params_list = []
    sig1_params_list = []
    q1_params_list = []
    pa1_params_list = []
    weight_1_params_list = []

    k2_params_list = []
    dx2_params_list = []
    dy2_params_list = []
    sig2_params_list = []
    q2_params_list = []
    pa2_params_list = []
    weight_2_params_list = []

    for tile_ct in range(num_tiles):
        # Extract multimodal Gaussian parameters
        params = best_params_dict[tile_ct]
        s1, o1 = params[0], params[1]

        # Calculate parameter indices
        param_offset = 5 * n_components  # Each component has dx, dy, sig, q, pa

        # Extract parameters for kernel 1 (multimodal)
        k1_params = params[2 : 2 + param_offset]
        k1_params_list.append(k1_params)
        dx1_list = [k1_params[i * 5] for i in range(n_components)]
        dx1_params_list.append(dx1_list)
        dy1_list = [k1_params[i * 5 + 1] for i in range(n_components)]
        dy1_params_list.append(dy1_list)
        sig1_list = [k1_params[i * 5 + 2] for i in range(n_components)]
        sig1_params_list.append(sig1_list)
        q1_list = [k1_params[i * 5 + 3] for i in range(n_components)]
        q1_params_list.append(q1_list)
        pa1_list = [k1_params[i * 5 + 4] for i in range(n_components)]
        pa1_params_list.append(pa1_list)
        weight1_list = params[2 + param_offset : 2 + param_offset + n_components]
        weight_1_params_list.append(weight1_list)

        # Extract parameters for kernel 2 (multimodal)
        k2_params = params[
            2 + param_offset + n_components : 2 + 2 * param_offset + n_components
        ]
        k2_params_list.append(k2_params)
        dx2_list = [k2_params[i * 5] for i in range(n_components)]
        dx2_params_list.append(dx2_list)
        dy2_list = [k2_params[i * 5 + 1] for i in range(n_components)]
        dy2_params_list.append(dy2_list)
        sig2_list = [k2_params[i * 5 + 2] for i in range(n_components)]
        sig2_params_list.append(sig2_list)
        q2_list = [k2_params[i * 5 + 3] for i in range(n_components)]
        q2_params_list.append(q2_list)
        pa2_list = [k2_params[i * 5 + 4] for i in range(n_components)]
        pa2_params_list.append(pa2_list)
        weight2_list = params[
            2 + 2 * param_offset + n_components : 2
            + 2 * param_offset
            + 2 * n_components
        ]
        weight_2_params_list.append(weight2_list)

        # Create multimodal Gaussian kernels
        kernel1 = twodgauss_multimodal(
            dx1_list,
            dy1_list,
            sig1_list,
            q1_list,
            pa1_list,
            weight1_list,
            cen=size,
            device=device,
        )
        kernel2 = twodgauss_multimodal(
            dx2_list,
            dy2_list,
            sig2_list,
            q2_list,
            pa2_list,
            weight2_list,
            cen=size,
            device=device,
        )
        offsets_dict[tile_ct] = [s1, o1]
        kernel1_dict[tile_ct] = kernel1
        kernel2_dict[tile_ct] = kernel2

    return (
        dx1_params_list,
        dy1_params_list,
        sig1_params_list,
        q1_params_list,
        pa1_params_list,
        weight_1_params_list,
        dx2_params_list,
        dy2_params_list,
        sig2_params_list,
        q2_params_list,
        pa2_params_list,
        weight_2_params_list,
        offsets_dict,
        kernel1_dict,
        kernel2_dict,
    )


def extract_values_at_position(
    interpolated_list: dict, key: str, i: torch.Tensor, j: torch.Tensor
):
    """
    Extract values from a list of 2D tensors at specified (i, j) positions.

    This function retrieves values at corresponding positions (i, j) from each
    tensor in `interpolated_list[key]`. If the lengths of `i` and `j` differ,
    the shorter tensor is padded by repeating its last value to match the longer one.
    Indices are clamped to ensure they fall within valid bounds of the tensor shape.

    Parameters
    ----------
    interpolated_list : dict
        A dictionary where `key` maps to a list of 2D PyTorch tensors of the same shape.
    key : str
        The key to access the list of tensors from `interpolated_list`.
    i : torch.Tensor
        A 1D tensor containing row indices.
    j : torch.Tensor
        A 1D tensor containing column indices.

    Returns
    -------
    List[torch.Tensor]
        A list containing values extracted at (i[k], j[k]) from each tensor in `interpolated_list[key]`.
        The result is a list of scalars, one from each tensor in the list.
    """
    len_i, len_j = i.size(0), j.size(0)

    if len_i > len_j:
        j = torch.cat([j, j[-1].expand(len_i - len_j)])
    elif len_j > len_i:
        i = torch.cat([i, i[-1].expand(len_j - len_i)])

    max_i = interpolated_list[key][0].size(0) - 1
    max_j = interpolated_list[key][0].size(1) - 1
    i = torch.clamp(i, 0, max_i)
    j = torch.clamp(j, 0, max_j)

    # Extract values
    return [tensor[i, j] for tensor in interpolated_list[key]]


def extract_kernels(
    interpolated_list: dict,
    cen: int,
    i: torch.Tensor,
    j: torch.Tensor,
    device: str = "cpu",
):
    """
    Extract a batch of multimodal Gaussian kernels from interpolated parameter maps.

    This function generates two sets of multimodal 2D Gaussian kernels (components 1 and 2)
    by extracting spatially-varying parameters at positions (i, j) from `interpolated_list`,
    and then using a vectorized Gaussian generator. The resulting kernel tensors are stacked
    along a new dimension.

    Parameters
    ----------
    interpolated_list : dict
        Dictionary of spatially interpolated parameter maps. Keys should include:
        'dx1', 'dy1', 'sig1', 'q1', 'pa1', 'weight1',
        'dx2', 'dy2', 'sig2', 'q2', 'pa2', 'weight2'.
    cen : int or tuple
        Center position of the Gaussian kernel(s), typically an integer or 2D coordinate.
    i : torch.Tensor
        1D tensor of row indices (x positions) for parameter extraction.
    j : torch.Tensor
        1D tensor of column indices (y positions) for parameter extraction.

    Returns
    -------
    torch.Tensor
        A tensor of shape (2, batch_size, kernel_size, kernel_size), where the first
        dimension indexes the Gaussian components (e.g., component 1 and 2).
    """
    kernel1 = twodgauss_multimodal_vectorized(
        extract_values_at_position(interpolated_list, "dx1", i, j),
        extract_values_at_position(interpolated_list, "dy1", i, j),
        extract_values_at_position(interpolated_list, "sig1", i, j),
        extract_values_at_position(interpolated_list, "q1", i, j),
        extract_values_at_position(interpolated_list, "pa1", i, j),
        extract_values_at_position(interpolated_list, "weight1", i, j),
        cen=cen,
        device=device,
    )
    kernel2 = twodgauss_multimodal_vectorized(
        extract_values_at_position(interpolated_list, "dx2", i, j),
        extract_values_at_position(interpolated_list, "dy2", i, j),
        extract_values_at_position(interpolated_list, "sig2", i, j),
        extract_values_at_position(interpolated_list, "q2", i, j),
        extract_values_at_position(interpolated_list, "pa2", i, j),
        extract_values_at_position(interpolated_list, "weight2", i, j),
        cen=cen,
        device=device,
    )

    return torch.stack((kernel1, kernel2), dim=0)


def extract_region(image, i_batch, j_batch, cen):
    """
    Extract regions in batch
    Args:
        image: Image for extraction with appropriate padding
        i_batch: batch of x coordinates
        j_batch: batch of y coordinates
        cen: center of the convolutional kernel

    Returns:
    batches of regions
    """
    region_indices = torch.arange(-cen, cen + 1)
    len_i = i_batch.shape[0]
    len_j = j_batch.shape[0]

    if len_i > len_j:
        j_batch = torch.cat([j_batch, j_batch[-1].expand(len_i - len_j)])
    elif len_j > len_i:
        i_batch = torch.cat([i_batch, i_batch[-1].expand(len_j - len_i)])
    # Create a grid of indices for the regions
    i_grid, j_grid = torch.meshgrid(i_batch, j_batch, indexing="ij")
    # Create offsets for the region indices
    i_offsets = region_indices[None, None, :, None]  # Shape: (1, 1, 2*cen+1, 1)
    j_offsets = region_indices[None, None, None, :]  # Shape: (1, 1, 1, 2*cen+1)
    # Create the full grid of indices
    i_indices = i_grid[:, :, None, None] + i_offsets  # Shape: (N*N, 2*cen+1, 1)
    j_indices = j_grid[:, :, None, None] + j_offsets  # Shape: (N*N, 1, 2*cen+1)
    return image[i_indices, j_indices]


def apply_convolution_batch(kernels, regions):
    """
    Apply batched convolution with local normalization to match non-batched behavior.

    Args:
        kernels: (H, W, K, K) tensor
        regions: (H, W, K, K) tensor

    Returns:
        convolution: (H, W) tensor, normalized per pixel
    """
    # Compute raw convolution result
    conv = torch.einsum("ijkl,ijkl->ij", kernels, regions)

    # Compute kernel weights to normalize locally
    weights = kernels.sum(dim=(-2, -1))  # (H, W)

    # Normalize the result
    normalized_conv = conv / torch.clamp(weights, min=1e-6)

    return normalized_conv


def apply_convolution(
    image_clean_torch, interpolated_list, size, batch_size=128, device="cpu"
):
    image_clean_padded = F.pad(
        image_clean_torch, pad=(size, size, size, size), mode="constant", value=0
    )
    H, W = image_clean_torch.shape
    result_image = torch.zeros_like(
        torch.tensor(image_clean_torch)
    )  # Initialize convolution result
    for i in tqdm(range(0, H, batch_size)):  # Step through height
        i_end = min(i + batch_size, H)
        i_batch = torch.arange(i, i_end)  # Create batch of the correct size
        for j in range(0, W, batch_size):  # Step through width
            j_end = min(j + batch_size, W)
            j_batch = torch.arange(j, j_end)  # Create batch of the correct size
            kernel_results = extract_kernels(
                interpolated_list, size, i_batch, j_batch, device=device
            )  # Extract kernels
            regions = extract_region(
                image_clean_padded, i_batch, j_batch, size
            )  # Extract region
            convolution = apply_convolution_batch(
                kernel_results[0], regions
            )  # Apply  convolution
            result_image[i:i_end, j:j_end] = convolution[: len(i_batch), : len(j_batch)]
    return result_image
