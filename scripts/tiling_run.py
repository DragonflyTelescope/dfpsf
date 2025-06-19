# pragma: no cover

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import torch
import matplotlib.pyplot as plt
from astropy.io import fits
from dfreproject import calculate_reprojection
from ccdproc import cosmicray_lacosmic
import pickle
from psf_matching.logger import setup_logger
import logging
from scipy.ndimage import rotate

setup_logger("log.log")
logger = logging.getLogger(__name__)
from psf_matching.tiling.utils import (
    estimate_rotation_angle,
    visualize_tiles,
    create_image_tiles,
    collect_params,
    set_global_seed,
    process_all_tiles,
    run_multiprocessing,
    interpolate_from_tiles,
    plot_pkc,
    apply_convolution
)
import warnings

warnings.filterwarnings('ignore', module='photutils')

# Set constant configurations
GLOBAL_SEED = 42


def solve_psf_matching(image1_path, image2_path, output_dir='./solutions', save_intermediate=True, kernel_size=3, grid_size_x=5, grid_size_y=7, tile_size=800, num_workers=4, device='cpu'):
    """
    Perform PSF matching between two astronomical images using SGLD-optimized kernel fitting.

    This function:
    - Loads and preprocesses two FITS images (including reprojection and cosmic ray removal),
    - Splits them into tiles,
    - Extracts PSFs from each tile,
    - Solves for convolution kernels using a stochastic optimizer (SGLD),
    - Interpolates the resulting kernel parameters across the full field,
    - Applies the interpolated kernels to convolve the images,
    - Saves visualizations and resulting convolved images to disk.

    Parameters
    ----------
    image1_path : str
        File path to the first input FITS image (e.g., [O III] science image).
    image2_path : str
        File path to the second input FITS image (e.g., [O III] notch-filtered PSF reference).
    output_dir : str, optional
        Directory where results, plots, and convolved images will be saved. Defaults to './solutions'.
    save_intermediate : bool, optional
        Boolean to determine whether or not to save intermediate files. Defaults to True.
    kernel_size : int, optional
        Half the size of the convolutional kernel to solve for. Defaults to 3.
    grid_size_x : int, optional
        Number of tiles in the horizontal direction. Defaults to 5.
    grid_size_y : int, optional
        Number of tiles in the vertical direction. Defaults to 7.
    tile_size : int, optional
        Pixel size (square) of each tile used for PSF extraction. Defaults to 800.
    num_workers : int, optional
        Number of parallel workers to use for PSF matching optimization. Defaults to 4.
    device: str, optional
        Torch device to use. Defaults to 'cpu'.

    Returns
    -------
    None
        All intermediate results and final convolved images are written to disk in the specified output directory.

    Notes
    -----
    - The function assumes the `GLOBAL_SEED` is defined.
    - Uses multiprocessing to accelerate PSF matching across tiles.
    - Produces kernel comparison plots and a pickle file containing the interpolated kernel parameters.
    - Final output FITS files include PSF-matched versions of both input images.

    """
    # Set the global seed at the beginning of execution
    set_global_seed(GLOBAL_SEED)

    logger.info("#--- Loading and Preprocessing Data ---#")


    # Load images
    image1 = fits.open(image1_path)[0]
    image2 = fits.open(image2_path)[0]

    image1_name = image1_path.split('/')[-1].replace('.fits','')
    image2_name = image2_path.split('/')[-1].replace('.fits', '')

    # Preprocess images
    image1_resampled = calculate_reprojection(
        image1, image2.header, shape_out=image1.data.shape, order='bilinear', device=device
    )

    # Rotate images to be on a simple grid. We will unrotate them after convolution.
    image1_rotation_angle = estimate_rotation_angle(image1.header)
    image1_rotated = rotate(image1_resampled, angle=-image1_rotation_angle, reshape=True,
                            order=3)  # Rotate the image to "untilt" (clockwise = negative)
    image2_rotation_angle = estimate_rotation_angle(image2.header)
    image2_rotated = rotate(image2.data, angle=-image2_rotation_angle, reshape=True, order=3)

    # Remove hot pixels
    image1_clean, _ = cosmicray_lacosmic(image1_rotated, gain=0.04, readnoise=1)
    image2_clean, _ = cosmicray_lacosmic(image2_rotated, gain=0.04, readnoise=1)

    # Define tiling parameters
    grid_size = (grid_size_x, grid_size_y)
    num_tiles = grid_size[0] * grid_size[1]
    tile_size = (tile_size, tile_size)

    # Create output directories
    os.makedirs(f'{output_dir}/tiles', exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Create image tiles
    cutouts, positions = create_image_tiles(
        image1_clean,
        image2.header,
        output_dir=output_dir,
        output_prefix="image1",
        tile_size=tile_size,
        positions=None,
        grid_size=grid_size,
        buffer_size=400,
        save_intermediate=save_intermediate
    )
    cutouts2, _ = create_image_tiles(
        image2_clean,
        image2.header,
        output_dir=output_dir,
        output_prefix="image2",
        tile_size=tile_size,
        positions=positions,
        grid_size=grid_size,
        buffer_size=400,
        save_intermediate=save_intermediate
    )

    # Visualize tiles for reference
    visualize_tiles(
        image1_path,
        tile_size=tile_size,
        positions=positions,
        grid_size=grid_size,
        output_folder=output_dir
    )

    logger.info("#--- Calculating ePSFs ---#")
    # Extract PSFs from tiles
    psf1_list, psf2_list = process_all_tiles(num_tiles, n_jobs=num_workers)

    logger.info("#--- Running SGLD Solver ---#")
    # Prepare PSF pairs for processing
    psf_pairs = [(i, psf1_list[i], psf2_list[i]) for i in range(num_tiles)]

    # Choose processing method:
    results = run_multiprocessing(psf_pairs, max_workers=num_workers)

    logger.info("#--- Collecting Parameters ---#")
    best_params_dict = {tile_ct: params for tile_ct, params in results}

    # Extract parameters from results
    dx1_params_list, dy1_params_list, sig1_params_list, q1_params_list, pa1_params_list, weight_1_params_list, \
        dx2_params_list, dy2_params_list, sig2_params_list, q2_params_list, pa2_params_list, weight_2_params_list, \
        offsets_dict, kernel1_dict, kernel2_dict = collect_params(
        best_params_dict, num_tiles, n_components=3, size=kernel_size, device=device
    )
    offset_list = list(offsets_dict.values())
    s1_params_list = [offset[0].item() for offset in offset_list]
    o1_params_list = [offset[1].item() for offset in offset_list]
    if save_intermediate:
        logger.info("#--- Saving Kernel Comparison Plots ---#")
        # Create visualization plots
        for tile_ct in range(num_tiles):
            psf1 = torch.tensor(psf1_list[tile_ct], dtype=torch.float32, device=device)
            psf1 = psf1 - psf1.min()
            psf2 = torch.tensor(psf2_list[tile_ct], dtype=torch.float32, device=device)
            psf2 = psf2 - psf2.min()
            kernel1 = kernel1_dict[tile_ct]
            kernel2 = kernel2_dict[tile_ct]
            s, o = offsets_dict[tile_ct]
            plot_pkc(psf1, psf2, kernel1, kernel2, s, o)
            plt.savefig(f"{output_dir}/solution_{tile_ct}.png")
            plt.close()

        # Get original image shape for interpolation
    with fits.open(image1_path) as hdul:
        original_shape = hdul[0].data.shape

    logger.info("#--- Running interpolation ---#")
    # Interpolate parameters across the full image
    interpolated_list = interpolate_from_tiles(
        original_shape, positions,
        s1=s1_params_list,
        o1=o1_params_list,
        dx1=dx1_params_list,
        dy1=dy1_params_list,
        sig1=sig1_params_list,
        q1=q1_params_list,
        pa1=pa1_params_list,
        weight1=weight_1_params_list,
        dx2=dx2_params_list,
        dy2=dy2_params_list,
        sig2=sig2_params_list,
        q2=q2_params_list,
        pa2=pa2_params_list,
        weight2=weight_2_params_list,
    )

    # Save results
    if save_intermediate:
        with open(f"{output_dir}/interpolated_list.pkl", "wb") as f:
            pickle.dump(interpolated_list, f)

    logger.info("#--- Running Convolution ---#")
    image1_convolved = apply_convolution(image1_clean, interpolated_list, size=kernel_size, batch_size=128)
    image2_convolved = apply_convolution(image2_clean, interpolated_list, size=kernel_size, batch_size=128)
    # Rotate back to original orientation
    image1_convolved = rotate(image1_convolved, angle=image1_rotation_angle, reshape=True, order=3)
    image2_convolved = rotate(image2_convolved, angle=image2_rotation_angle, reshape=True, order=3)

    fits.writeto(f'{output_dir}/{image1_name}-convolved.fits', image1_convolved.cpu().numpy(), overwrite=True)
    fits.writeto(f'{output_dir}/{image2_name}-convolved.fits', image2_convolved.cpu().numpy(), overwrite=True)

    logger.info("✅ Done!")


