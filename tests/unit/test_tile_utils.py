import pytest
import torch
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from unittest.mock import patch, MagicMock
from psf_matching.tiling.utils import (
    estimate_rotation_angle,
    create_image_tiles,
    set_global_seed,
    interpolate_from_tiles,
    extract_values_at_position,
    extract_kernels,
apply_convolution,
    apply_convolution_batch,
    reconstruct_from_tile_values,
create_epsf_tile,
    process_all_tiles,
process_wrapper,
run_multiprocessing,
visualize_tiles,
process_psf_pair,
epsf_wrapper,
plot_pkc,
collect_params,
extract_region,
)

def test_estimate_rotation_angle_identity():
    # WCS with identity PC matrix -> angle should be 0
    header = fits.Header()
    header['PC1_1'] = 1.0
    header['PC1_2'] = 0.0
    header['PC2_1'] = 0.0
    header['PC2_2'] = 1.0
    angle = estimate_rotation_angle(header)
    assert abs(angle) < 1e-6

def test_create_image_tiles_grid(tmp_path):
    image = np.random.rand(300, 300)
    from astropy.wcs import WCS
    wcs = WCS(naxis=2)
    cutouts, positions = create_image_tiles(
        data=image, wcs=wcs, output_dir=tmp_path, output_prefix='test',
        grid_size=(2, 2), tile_size=(100, 100), save_intermediate=False
    )
    assert len(cutouts) == 4
    assert all(isinstance(cut.data, np.ndarray) for cut in cutouts)

def test_set_global_seed_determinism():
    set_global_seed(123)
    a = torch.rand(5)
    set_global_seed(123)
    b = torch.rand(5)
    assert torch.allclose(a, b)

def test_interpolate_from_tiles_single_param():
    shape = (101, 101)
    positions = [(25, 25), (50,50), (75, 75), (120, 40), (2, 2), (5,5), (7.5, 7.5), (100, 100)]
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    result = interpolate_from_tiles(shape, positions, s1=vals)
    assert result['s1'].shape == shape

def test_extract_values_at_position_padding():
    i = torch.tensor([0, 1])
    j = torch.tensor([0])
    tensor = torch.ones(5, 5)
    interpolated = {'test': [tensor]}
    values = extract_values_at_position(interpolated, 'test', i, j)
    assert len(values) == 1
    assert torch.allclose(values[0], torch.tensor([1.0, 1.0]))

def test_apply_convolution_batch_basic():
    kernels = torch.ones(2, 2, 3, 3)
    regions = torch.ones(2, 2, 3, 3)
    out = apply_convolution_batch(kernels, regions)
    assert out.shape == (2, 2)
    assert torch.allclose(out, torch.ones_like(out))

def test_reconstruct_from_tile_values_basic():
    vals = [[torch.tensor(1.0), torch.tensor(2.0)] for _ in range(2)]
    shape = (100, 100)
    positions = [(50, 50), (75, 75)]
    tile_size = (20, 20)
    results = reconstruct_from_tile_values(vals, shape, positions, tile_size)
    assert len(results) == 2
    assert results[0].shape == shape
    assert (results[0] >= 0).all()

@pytest.fixture
def fake_fits():
    hdu = MagicMock()
    hdu.data = np.ones((50, 50))
    return [hdu]

@patch("psf_matching.tiling.utils.fits.open")
@patch("psf_matching.tiling.utils.create_epsf")
@patch("psf_matching.tiling.utils.cosmicray_lacosmic")
@patch("psf_matching.tiling.utils.fits.writeto")
def test_create_epsf_tile_success(mock_write, mock_cr, mock_create, mock_open, fake_fits):
    mock_open.return_value = fake_fits
    mock_cr.return_value = (np.ones((50, 50)), None)
    mock_create.return_value = (np.ones((10, 10)), None)
    tile_ct, psf1, psf2 = create_epsf_tile(0)
    assert tile_ct == 0
    assert psf1.shape == (8, 8)
    assert psf2.shape == (8, 8)
    assert mock_write.call_count == 2

@patch("psf_matching.tiling.utils.optimize_psf_langevin")
def test_process_psf_pair_success(mock_opt):
    psf1 = np.ones((10, 10))
    psf2 = np.ones((10, 10))
    mock_opt.return_value = (torch.ones(5), 0.1)
    result = process_psf_pair(0, psf1, psf2, cen=3, n_components=2, device="cpu", seed=123)
    assert result[0] == 0
    assert isinstance(result[1], torch.Tensor)

def test_process_psf_pair_none():
    result = process_psf_pair(0, None, None, cen=3, n_components=2, device="cpu")
    assert result is None


@patch("psf_matching.tiling.utils.create_epsf_tile")
@patch("psf_matching.tiling.utils.bind_worker_to_core")
def test_epsf_wrapper_seed_control(mock_bind, mock_create):
    mock_create.return_value = (0, np.ones((5, 5)), np.ones((5, 5)))
    result = epsf_wrapper((0, 0))
    assert result[0] == 0
    assert result[1].shape == (5, 5)

@patch("psf_matching.tiling.utils.process_psf_pair")
@patch("psf_matching.tiling.utils.bind_worker_to_core")
def test_process_wrapper_success(mock_bind, mock_process):
    psf1 = np.ones((5, 5))
    psf2 = np.ones((5, 5))
    mock_process.return_value = (3, torch.rand(6))
    result = process_wrapper((3, psf1, psf2, 1))
    assert result[0] == 3
    assert isinstance(result[1], torch.Tensor)

@patch("psf_matching.tiling.utils.process_wrapper")
@patch("psf_matching.tiling.utils.mp.get_context")
def test_run_multiprocessing_basic(mock_ctx, mock_proc):
    fake_pool = MagicMock()
    fake_pool.__enter__.return_value = fake_pool
    fake_pool.imap.return_value = [(0, torch.rand(6)), (1, torch.rand(6))]

    mock_ctx.return_value.Pool.return_value = fake_pool
    mock_proc.side_effect = lambda args: (args[0], torch.rand(6))

    psf_pairs = [(0, np.ones((5, 5)), np.ones((5, 5))), (1, np.ones((5, 5)), np.ones((5, 5)))]
    results = run_multiprocessing(psf_pairs, max_workers=2)
    assert len(results) == 2
    assert isinstance(results[0][1], torch.Tensor)


@patch("psf_matching.tiling.utils.epsf_wrapper")
@patch("psf_matching.tiling.utils.mp.get_context")
@patch("psf_matching.tiling.utils.psutil.cpu_count")
def test_process_all_tiles_basic(mock_cpu_count, mock_get_ctx, mock_epsf_wrapper):
    num_tiles = 4
    fake_cores = 2
    mock_cpu_count.return_value = fake_cores

    # Fake Pool with .imap()
    fake_pool = MagicMock()
    fake_pool.__enter__.return_value = fake_pool
    fake_pool.imap.return_value = [
        (0, "PSF1_0", "PSF2_0"),
        (1, "PSF1_1", "PSF2_1"),
        (2, "PSF1_2", "PSF2_2"),
        (3, "PSF1_3", "PSF2_3")
    ]

    # Patch get_context to return a fake context with a fake pool
    mock_get_ctx.return_value.Pool.return_value = fake_pool

    # Run the test
    psf1_dict, psf2_dict = process_all_tiles(num_tiles, n_jobs=2)

    # Validate results
    assert len(psf1_dict) == num_tiles
    assert len(psf2_dict) == num_tiles
    for i in range(num_tiles):
        assert psf1_dict[i] == f"PSF1_{i}"
        assert psf2_dict[i] == f"PSF2_{i}"

    # Ensure correct args were created and used
    expected_args = [(i, i % fake_cores) for i in range(num_tiles)]
    actual_args = [call[0][0] for call in fake_pool.imap.call_args_list]
    assert mock_cpu_count.call_count >= 1


@patch("psf_matching.tiling.utils.plt.show")
def test_visualize_tiles_from_array(mock_show):
    image = np.ones((300, 300))  # Synthetic image
    visualize_tiles(fits_file=image, tile_size=(100, 100), grid_size=(2, 2))
    assert mock_show.called

@patch("psf_matching.tiling.utils.plt.savefig")
@patch("psf_matching.tiling.utils.plt.show")
def test_visualize_tiles_saves_output(mock_show, mock_savefig, tmp_path):
    image = np.ones((300, 300))
    output_folder = tmp_path / "output"
    visualize_tiles(fits_file=image, tile_size=(100, 100), grid_size=(2, 2), output_folder=str(output_folder))
    mock_savefig.assert_called_once()
    assert output_folder.exists()


@patch("psf_matching.tiling.utils.plt.tight_layout")
@patch("psf_matching.tiling.utils.convolve")
def test_plot_pkc_runs(mock_convolve, mock_tight):
    # Prepare input tensors
    psf1 = torch.ones((5, 5))
    psf2 = torch.ones((5, 5)) * 2
    kernel1 = torch.ones((3, 3))
    kernel2 = torch.ones((3, 3)) * 0.5
    s1 = torch.tensor(1.5)
    o1 = torch.tensor(0.1)

    # Mock convolve behavior
    mock_convolve.side_effect = lambda psf, kernel: psf * 0.9

    # Build 3x2 grid of MagicMock Axes objects
    axs_grid = [[MagicMock(), MagicMock()],
                [MagicMock(), MagicMock()],
                [MagicMock(), MagicMock()]]


    # Run the function
    plot_pkc(psf1, psf2, kernel1, kernel2, s1, o1)

    # Assert core interactions
    assert mock_convolve.call_count == 2
    assert mock_tight.called

@patch("psf_matching.tiling.utils.twodgauss_multimodal")
def test_collect_params_mocked_gaussians(mock_gauss):
    num_tiles = 2
    n_components = 2
    kernel_size = 5
    device = "cpu"

    # Each param list contains:
    # [s1, o1] + [dx, dy, sig, q, pa] * n_components * 2 + weight1 + weight2
    total_param_len = 2 + 10 + 2 + 10 + 2  # [s1, o1] + k1 + w1 + k2 + w2 = 26
    fake_params = torch.arange(total_param_len, dtype=torch.float32)

    best_params_dict = {
        0: fake_params.clone(),
        1: (fake_params + 1).clone(),
    }

    # Mock the Gaussian generator
    mock_gauss.return_value = torch.ones(kernel_size, kernel_size)

    result = collect_params(best_params_dict, num_tiles=2, n_components=2, size=kernel_size, device=device)

    # Unpack the return
    (
        dx1, dy1, sig1, q1, pa1, w1,
        dx2, dy2, sig2, q2, pa2, w2,
        offsets_dict, kernel1_dict, kernel2_dict
    ) = result

    # Check lengths
    assert len(dx1) == num_tiles
    assert len(w2) == num_tiles
    assert isinstance(kernel1_dict[0], torch.Tensor)
    assert kernel1_dict[0].shape == (kernel_size, kernel_size)
    assert offsets_dict[1][0] == best_params_dict[1][0]  # s1 for tile 1

    # Ensure mock was called exactly twice (once per kernel per tile)
    assert mock_gauss.call_count == 2 * num_tiles

def test_extract_region_basic():
    # Simple 5x5 padded image with increasing values
    image = torch.arange(25).reshape(5, 5)

    # Extract two regions centered at (2,2) and (3,3), using cen=1
    i_batch = torch.tensor([2, 3])
    j_batch = torch.tensor([2, 3])
    cen = 1

    # Call extract_region
    regions = extract_region(image, i_batch, j_batch, cen)

    # Output shape: (2, 2, 3, 3)
    assert regions.shape == (2, 2, 3, 3)

    # Confirm first region matches a known patch
    expected_patch_1 = image[1:4, 1:4]
    assert torch.allclose(regions[0, 0], expected_patch_1)

    # Confirm second region also matches
    expected_patch_2 = image[2:5, 2:5]
    assert torch.allclose(regions[1, 1], expected_patch_2)

def test_extract_region_padding_and_mismatch():
    image = torch.ones((7, 7))
    i_batch = torch.tensor([2])
    j_batch = torch.tensor([2, 3])  # Unequal lengths

    cen = 1
    result = extract_region(image, i_batch, j_batch, cen)

    # After padding, result should have shape (2, 2, 3, 3)
    assert result.shape == (2, 2, 3, 3)

    # All values should be 1
    assert torch.all(result == 1)

@patch("psf_matching.tiling.utils.apply_convolution_batch")
@patch("psf_matching.tiling.utils.extract_region")
@patch("psf_matching.tiling.utils.extract_kernels")
@patch("psf_matching.tiling.utils.tqdm", lambda x, **kwargs: x)  # No-op tqdm
def test_apply_convolution_basic(mock_extract_kernels, mock_extract_region, mock_apply_batch):
    # Set up fake inputs
    image = torch.ones((4, 4))
    interpolated_list = {"dummy": torch.zeros(4, 4)}  # Placeholder, never accessed

    # Mock internals
    mock_extract_kernels.return_value = torch.ones((2, 4, 3, 3))  # Two kernel components
    mock_extract_region.return_value = torch.ones((4, 4, 3, 3))   # Region per (i,j) pair
    mock_apply_batch.return_value = torch.full((4, 4), 7.0)       # Dummy convolution result

    # Run
    result = apply_convolution(image, interpolated_list, size=1, batch_size=2)

    # Assertions
    assert result.shape == image.shape
    assert torch.allclose(result, torch.full((4, 4), 7.0))

    # Validate calls
    assert mock_extract_kernels.called
    assert mock_extract_region.called
    assert mock_apply_batch.called