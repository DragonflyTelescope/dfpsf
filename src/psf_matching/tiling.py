import torch
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from PIL import Image
from astropy.nddata import Cutout2D
from ccdproc import cosmicray_lacosmic
from psf_matching.create_espf import create_epsf
from psf_matching.doubleKernel.matchingPSF import optimize_psf_langevin, convolve
from psf_matching.utils import twodgauss_vectorized
from joblib_progress import joblib_progress
from joblib import Parallel, delayed
import cmcrameri.cm as cmc
from psf_matching.utils import twodgauss_multimodal
from tqdm import tqdm
import torch.nn.functional as F
from astropy.utils.exceptions import AstropyDeprecationWarning
import warnings
warnings.filterwarnings('ignore', category=AstropyDeprecationWarning)

def resize_image_array(img_array, width, height):
    img = Image.fromarray((img_array * 255).astype(np.uint8) if img_array.max() <= 1 else img_array.astype(np.uint8))  # Convert to PIL Image
    img_resized = img.resize((width, height))  # Resize
    return np.array(img_resized)


def create_image_tiles(fits_file, output_prefix, tile_size=(1000, 1000), positions=None, grid_size=(3, 3)):
    """
    Create cutouts from a FITS image at specific positions or in a grid pattern.

    Parameters:
    -----------
    fits_file : str
        Path to the FITS file
    output_prefix : str
        Prefix for output files (will be saved as {output_prefix}_tile_{idx}.fits)
    tile_size : tuple of int
        Size of each tile in pixels (width, height)
    positions : list of tuples or None
        List of (x, y) positions for the center of each tile
        If None, positions will be created based on grid_size
    grid_size : tuple of int
        Number of tiles in grid (rows, columns) if positions is None

    Returns:
    --------
    list of Cutout2D objects
    """
    # Open the FITS file
    hdul = fits.open(fits_file)
    data = hdul[0].data
    header = hdul[0].header

    # Get WCS if available (for proper coordinate handling)
    try:
        wcs = WCS(header)
    except:
        wcs = None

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

    # Create cutouts
    cutouts = []

    for idx, (center_x, center_y) in enumerate(positions):

            # Create the cutout
            cutout = Cutout2D(data, position=(center_x, center_y),
                             size=tile_size, wcs=wcs, mode='trim')

            cutouts.append(cutout)

            # Create a new FITS HDU with the cutout data
            new_hdu = fits.PrimaryHDU(cutout.data)

            # Update the header with WCS info if available
            if wcs is not None and cutout.wcs is not None:
                new_hdu.header.update(cutout.wcs.to_header())

            # Save the cutout
            new_hdul = fits.HDUList([new_hdu])
            output_file = f"data/{output_prefix}_tile_{idx}.fits"
            new_hdul.writeto(output_file, overwrite=True)

    hdul.close()
    return cutouts, positions

def visualize_tiles(fits_file, tile_size=(1000, 1000), positions=None, grid_size=(3, 3)):
    """
    Visualize the tiling of a FITS image.

    Parameters:
    -----------
    fits_file : str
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
    hdul = fits.open(fits_file)
    data = hdul[0].data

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
    plt.imshow(data, cmap=cmc.lipari, origin='lower')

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
        plt.plot([left, right, right, left, left],
                 [bottom, bottom, top, top, bottom], 'r-', linewidth=2)

        # Draw center
        plt.plot(center_x, center_y, 'ko')

        # Add tile number
        plt.text(center_x, center_y, f"{idx+1}", color='white',
                 fontsize=12, ha='center', va='center',
                 bbox=dict(facecolor='black', alpha=0.7, pad=2))

    rows, cols = grid_size if positions is None else (1, len(positions))
    plt.title(f"FITS Image Tiling - {rows}x{cols} Grid with {tile_size[0]}x{tile_size[1]} pixel tiles")

    plt.title(f"FITS Image Tiling - {grid_size[0]}x{grid_size[1]} Grid")
    plt.colorbar(label='Flux')
    plt.tight_layout()
    plt.show()

    hdul.close()



def create_epsf_tile(tile_ct):
    """
    Create ePSF for a single tile
    Before running create_epsf we remove any hotpixels

    """
    image1_path = f'./data/image1_tile_{tile_ct}.fits'
    image2_path = f'./data/image2_tile_{tile_ct}.fits'
    image1 = fits.open(image1_path)[0]
    image2 = fits.open(image2_path)[0]

    image1_clean, _ = cosmicray_lacosmic(image1.data, gain=0.04, readnoise=1)
    image2_clean, _ = cosmicray_lacosmic(image2.data, gain=0.04, readnoise=1)
    try:
        psf1, _ = create_epsf(image1_clean, maxiters=20)
        psf2, _ = create_epsf(image2_clean, maxiters=20)
        psf1 = psf1[1:-1, 1:-1]
        psf2 = psf2[1:-1, 1:-1]
        fits.writeto(f'./data/epsf_tile_{tile_ct}_narrow.fits', psf1, overwrite=True)
        fits.writeto(f'./data/epsf_tile_{tile_ct}_continuum.fits', psf2, overwrite=True)
    except ValueError:  # No stars found
        psf1, psf2 = None, None
    return tile_ct, psf1, psf2


# Process tiles in parallel with progress tracking
def process_all_tiles(num_tiles, n_jobs=-1):
    psf1_list = {}
    psf2_list = {}

    # Use joblib_progress for displaying progress
    with joblib_progress("Processing EPSF tiles", total=num_tiles):
        results = Parallel(n_jobs=n_jobs)(
            delayed(create_epsf_tile)(tile_ct) for tile_ct in range(num_tiles)
        )

    # Process results
    for tile_ct, psf1, psf2 in results:
        psf1_list[tile_ct] = psf1
        psf2_list[tile_ct] = psf2

    return psf1_list, psf2_list


def process_psf_pair(tile_ct, psf1, psf2, cen, n_components, device):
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
    """
    # Use CPU for processing

    psf1_tensor = torch.tensor(psf1, dtype=torch.float32, device=device)
    psf2_tensor = torch.tensor(psf2, dtype=torch.float32, device=device)

    best_params, _ = optimize_psf_langevin(
        psf1_tensor,
        psf2_tensor,
        cen=cen,
        n_steps=5000,
        use_multimodal=True,
        n_components=n_components,
        device=device
    )

    return tile_ct, best_params



def plot_pkc(psf1, psf2, kernel1, kernel2, s1, o1):
    """
    Plot psf, kernel, and convolution for both psf1 and psf2
    """
    best_fit1 = s1*convolve(psf1, kernel1) + o1
    best_fit2 = convolve(psf2, kernel2)
    fig, axs = plt.subplots(3, 2, figsize=(8,8))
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
        img2, title2 = images[i+1]
        img1 = img1 #/ img1.max()
        img2 = img2 #/ img2.max()
        if i == 1:
            img1 = s1* img1 + o1
        # Find shared min and max for the pair
        vmin = min(img1.min(), img2.min())
        vmax = max(img1.max(), img2.max())

        # Plot both images with shared limits
        try:
            im1 = axs[i//2, 0].imshow(img1.cpu().numpy(), origin="lower", vmin=vmin, vmax=vmax, cmap=cmc.lipari)
            im2 = axs[i//2, 1].imshow(img2.cpu().numpy(), origin="lower", vmin=vmin, vmax=vmax, cmap=cmc.lipari)
        except AttributeError:
            im1 = axs[i//2, 0].imshow(img1, origin="lower", vmin=vmin, vmax=vmax, cmap=cmc.lipari)
            im2 = axs[i//2, 1].imshow(img2, origin="lower", vmin=vmin, vmax=vmax, cmap=cmc.lipari)

        # Set titles
        axs[i//2, 0].set_title(title1)
        axs[i//2, 1].set_title(title2)

        # Add colorbars
        fig.colorbar(im1, ax=axs[i//2, 0], fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=axs[i//2, 1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()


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
    results = [torch.zeros(original_shape, dtype=torch.float32) for _ in range(num_values)]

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
        k1_params = params[2:2 + param_offset]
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
        weight1_list = params[2 + param_offset:2 + param_offset + n_components]
        weight_1_params_list.append(weight1_list)

        # Extract parameters for kernel 2 (multimodal)
        k2_params = params[2 + param_offset + n_components:2 + 2 * param_offset + n_components]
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
        weight2_list = params[2 + 2 * param_offset + n_components:2 + 2 * param_offset + 2 * n_components]
        weight_2_params_list.append(weight2_list)

        # Create multimodal Gaussian kernels
        kernel1 = twodgauss_multimodal(
            dx1_list, dy1_list, sig1_list, q1_list, pa1_list,
            weight1_list, cen=size, device=device
        )
        kernel2 = twodgauss_multimodal(
            dx2_list, dy2_list, sig2_list, q2_list, pa2_list,
            weight2_list, cen=size, device=device
        )
        offsets_dict[tile_ct] = [s1, o1]
        kernel1_dict[tile_ct] = kernel1
        kernel2_dict[tile_ct] = kernel2

    return dx1_params_list, dy1_params_list, sig1_params_list, q1_params_list, pa1_params_list, weight_1_params_list, dx2_params_list, dy2_params_list, sig2_params_list, q2_params_list, pa2_params_list, weight_2_params_list, offsets_dict, kernel1_dict, kernel2_dict


def interpolate_from_tiles(original_shape, positions, **param_dict):
    """
    Interpolate values of kernel over the entire field

    Parameters
    ----------
    original_shape : tuple
        Shape of the original image
    positions : list
        List of positions where we have kernel values already
    ** param_dict: dict
        Dictionaries for variables to interpolate over
    """
    import torch
    import numpy as np
    from scipy.interpolate import RBFInterpolator

    points = np.array(positions)
    grid_y, grid_x = np.mgrid[0:original_shape[0], 0:original_shape[1]]
    grid_coords = np.vstack((grid_x.flatten(), grid_y.flatten())).T

    results = {}

    for param_name, vals_tiles in param_dict.items():  # For each tile
        num_values = len(vals_tiles[0])
        param_results = []

        for i in range(num_values):
            values = np.array([
                vals[i].cpu().numpy() if isinstance(vals[i], torch.Tensor) else vals[i]
                for vals in vals_tiles
            ])  # Collect values in each tile

            rbf = RBFInterpolator(points, values, kernel='linear', epsilon=10)  # Set up interpolator
            interpolated = rbf(grid_coords).reshape(original_shape)  # Interpolate

            if any(isinstance(vals[0], torch.Tensor) for vals in vals_tiles):
                interpolated = torch.tensor(interpolated, dtype=torch.float32)

            param_results.append(interpolated)

        results[param_name] = param_results

    return results


def extract_kernel_and_convolution(image, interpolated_list, position, cen, kernel_num, device):
    """
    Extract the kernel at one position and convolution at the position

    Parameters:
        image: torch.Tensor
        Image tensor
        interpolated_list: dictionary
            dictionary of interpolated values
        position: tuple
            Position in the image to extract the kernel at (x,y)
        cen: int
            center of the kernel
        kernel_num: int
            Kernel number (either 1 or 2)
        device: str
        Device to use (cuda or cpu)
    """
    i, j = position
    # Create the kernel
    if kernel_num == 1:
        kernel = twodgauss_multimodal(
            interpolated_list['dx1'][0][j, i], interpolated_list['dy1'][0][j, i], interpolated_list['sig1'][0][j, i], interpolated_list['q1'][0][j, i],
            interpolated_list['pa1'][0][j, i],interpolated_list['weight1'][0][j, i],
            cen=cen, device=device
        )
    elif kernel_num == 2:
        kernel = twodgauss_multimodal(
            interpolated_list['dx2'][0][j, i], interpolated_list['dy2'][0][j, i], interpolated_list['sig2'][0][j, i], interpolated_list['q2'][0][j, i],
            interpolated_list['pa2'][0][j, i],interpolated_list['weight2'][0][j, i],
            cen=cen, device=device
        )
    else:
        print("Kernel number must be 1 or 2")
    region = image[j-cen:j+cen+1, i-cen:i+cen+1]
    conv = torch.tensordot(region, kernel).item()
    return kernel, conv

def create_kernel_mosaic(image_data, interpolated_list, cen, device):
    """
    Function to create mosaic image of kernels across the field

    Parameters
    ----------
    image_data: torch.Tensor
        Image tensor
    interpolated_list: dictionary
        Interpolated value dictionary
    cen: int
        Center of the kernel
    device: str
        Device to use (cuda or cpu)

    """
    # Create a figure with a specific size in pixels
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    ax.set_xlim(0, 6000)
    ax.set_ylim(0, 4000)
    # Function to place an image at specific coordinates
    def add_image(img_array, x, y, zoom=1):
        im = OffsetImage(img_array, zoom=zoom, cmap=cmc.lipari)
        ab = AnnotationBbox(im, (x, y), frameon=False, pad=0, xycoords='data')
        ax.add_artist(ab)
    for i in np.linspace(500, 5500, 5):
        for j in np.linspace(500, 3500, 5):
            i = int(i)
            j = int(j)
            test_kernel, test_conv = extract_kernel_and_convolution(image_data, interpolated_list, (i, j), cen, 1, device=device)
            img_array = resize_image_array(test_kernel.cpu().numpy(), 80, 80)
            add_image(img_array, i, j)

    plt.show()


def extract_kernels(image, interpolated_list, cen, kernel_num, device, batch_size=256):
    """
    Extract spatially varying kernels for the whole image in batches to avoid memory overflow.
    """
    if kernel_num == 1:
        params = {k: interpolated_list[k + '1'][0] for k in ['dx', 'dy', 'sig', 'q', 'pa', 'weight']}
    elif kernel_num == 2:
        params = {k: interpolated_list[k + '2'][0] for k in ['dx', 'dy', 'sig', 'q', 'pa', 'weight']}
    else:
        raise ValueError("Kernel number must be 1 or 2")

    H, W = params['dx'].shape
    K = 2 * cen + 1

    # Empty tensor to hold results (on CPU to avoid OOM issues)
    kernels = torch.zeros((H, W, K, K), dtype=torch.float32, device="cpu")

    print("Extracting kernels in batches...")

    # Process rows in mini-batches
    for i in tqdm(range(0, H, batch_size), desc="Kernel Batches", unit="batch"):
        i_end = min(i + batch_size, H)  # Handle last batch

        # Extract batch slice
        batch_dx = params['dx'][i:i_end].to(device)
        batch_dy = params['dy'][i:i_end].to(device)
        batch_sig = params['sig'][i:i_end].to(device)
        batch_q = params['q'][i:i_end].to(device)
        batch_pa = params['pa'][i:i_end].to(device)

        # Compute kernels for this batch
        batch_kernels = twodgauss_vectorized(batch_dx, batch_dy, batch_sig, batch_q, batch_pa, cen=cen, device=device)

        # Move batch result back to CPU (avoid GPU memory overflow)
        kernels[i:i_end] = batch_kernels.to("cpu")

        # Free up GPU memory
        del batch_dx, batch_dy, batch_sig, batch_q, batch_pa, batch_kernels
        torch.cuda.empty_cache()

    return kernels  # Stored on CPU, move to GPU later as needed

def convolve_spatially_varying(image, kernels, cen, batch_size=128, stride=1):
    """
    Efficiently apply spatially varying convolution using batch processing to avoid OOM errors.
    """
    device = image.device
    H, W = image.shape
    K = 2 * cen + 1  # Kernel size

    # Prepare output tensor (store on CPU to avoid OOM)
    convolved = torch.zeros((H, W), dtype=torch.float32, device="cpu")

    print("Extracting image patches in batches...")

    # Compute output dimensions
    out_H = (H - K + 2*cen) // stride + 1
    out_W = (W - K + 2*cen) // stride + 1

    for i in tqdm(range(0, H, batch_size), desc="Convolution Batches", unit="batch"):
        i_end = min(i + batch_size, H)  # Handle last batch
        batch_size_actual = i_end - i

        # Extract batch with padding
        batch_image = image[i:i_end].unsqueeze(0).unsqueeze(0)  # (1, 1, batch_size, W)
        batch_image = F.pad(batch_image, (cen, cen, cen, cen), mode='reflect')

        # Extract corresponding kernels
        batch_kernels = kernels[i:i_end].to(device=device)

        # Extract patches for entire batch at once
        patches = F.unfold(
            batch_image,
            kernel_size=(K, K),
            stride=(stride, stride)
        )

        # Reshape patches to match kernel shape
        patches = patches.view(1, K*K, -1)
        patches = patches.permute(0, 2, 1).reshape(batch_size_actual, out_W, K, K)

        # Crop kernels to match patches width if necessary
        batch_kernels = batch_kernels[:, :out_W]
        # Perform convolution
        batch_convolved = (patches * batch_kernels).sum(dim=(2, 3))

        # Store results, being careful about dimensions
        convolved[i:i_end, :out_W] = batch_convolved.to("cpu")

        # Memory management
        del batch_image, batch_kernels, batch_convolved, patches
        torch.cuda.empty_cache()

    return convolved
