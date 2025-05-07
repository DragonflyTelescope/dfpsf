import unittest
import torch
import pytest
from torch.fft import fft2, ifft2
import torch.nn.functional as F
from psf_matching.utils import get_device, convolve, twodgauss, twodgauss_np, twodgauss_grid, fit_gaussian_to_psf, \
    twodgauss_grid_vectorized, twodgauss_vectorized, twodgauss_multimodal_vectorized, unpack_params, twodgauss_multimodal, \
    loss_fn, get_bounds, fit_multimodal_gaussian_to_psf, deconvolve_psfs, torch_simple_fit_gaussian
from math import isclose

def test_get_device_returns_valid_device():
    device = get_device()
    assert isinstance(device, torch.device), "Returned object is not a torch.device"
    assert device.type in ["cpu", "cuda"], f"Device type {device.type} is not valid"
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA device returned but torch.cuda.is_available() is False"


class TestConvolution(unittest.TestCase):
    def setUp(self):
        """Set up test cases"""
        # Create a simple 5x5 test image
        self.test_image = torch.tensor([
            [0., 0., 0., 0., 0.],
            [0., 0., 1., 0., 0.],
            [0., 1., 2., 1., 0.],
            [0., 0., 1., 0., 0.],
            [0., 0., 0., 0., 0.]
        ])

        # Create a simple 3x3 kernel
        self.test_kernel = torch.tensor([
            [0., 1., 0.],
            [1., 1., 1.],
            [0., 1., 0.]
        ])

        # Create an asymmetric kernel to test orientation preservation
        self.asymmetric_kernel = torch.tensor([
            [0., 1., 0.],
            [0., 1., 1.],
            [0., 0., 0.]
        ])

        # Create image with known background
        self.background_image = self.test_image + 2.0

    def test_flux_conservation(self):
        """Test if total flux is conserved after convolution"""
        result = convolve(self.test_image, self.test_kernel)

        original_flux = torch.sum(self.test_image)
        convolved_flux = torch.sum(result)

        # Check if fluxes are equal within numerical precision
        torch.testing.assert_close(original_flux, convolved_flux, rtol=1e-4, atol=1e-4)

    def test_kernel_normalization(self):
        """Test if kernel is properly normalized"""
        # Create unnormalized kernel
        unnorm_kernel = self.test_kernel * 2.0
        result = convolve(self.test_image, unnorm_kernel)

        # Result should be the same regardless of kernel scaling
        torch.testing.assert_close(
            convolve(self.test_image, self.test_kernel),
            result,
            rtol=1e-4, atol=1e-4
        )

    def test_background_handling(self):
        """Test if background is properly subtracted and added back"""
        result = convolve(self.background_image, self.test_kernel)

        # Check if minimum value is preserved (background level)
        torch.testing.assert_close(
            torch.min(self.background_image),
            torch.min(result),
            rtol=1e-4, atol=1e-4
        )

        # Check if relative structure is preserved
        background_subtracted = result - torch.min(result)
        original_subtracted = self.background_image - torch.min(self.background_image)

        # The structures should be similar after background subtraction
        torch.testing.assert_close(
            torch.sum(background_subtracted),
            torch.sum(original_subtracted),
            rtol=1e-4, atol=1e-4
        )

    def test_data_type_handling(self):
        """Test if function handles different input data types correctly"""
        # Test with float64
        image_64 = self.test_image.to(torch.float64)
        kernel_64 = self.test_kernel.to(torch.float64)
        result = convolve(image_64, kernel_64)
        self.assertEqual(result.dtype, torch.float64)

        # Test with float16
        image_16 = self.test_image.to(torch.float16)
        kernel_16 = self.test_kernel.to(torch.float16)
        result = convolve(image_16, kernel_16)
        self.assertEqual(result.dtype, torch.float16)

    def test_shape_preservation(self):
        """Test if output shape matches input shape"""
        result = convolve(self.test_image, self.test_kernel)
        self.assertEqual(self.test_image.shape, result.shape)

    def test_asymmetric_kernel(self):
        """Test if convolution preserves kernel orientation"""
        result = convolve(self.test_image, self.asymmetric_kernel)

        # Create a test point source and verify the asymmetric response
        point_source = torch.zeros_like(self.test_image)
        point_source[2, 2] = 1.0
        point_result = convolve(point_source, self.asymmetric_kernel)

        # Verify asymmetry is preserved (more flux in correct direction)
        right_flux = point_result[2, 3]
        left_flux = point_result[2, 1]
        self.assertLess(right_flux, left_flux)

    def test_edge_handling(self):
        """Test if edges are handled correctly with 'same' padding"""
        # Create image with structure at the edges
        edge_image = torch.zeros((7, 7))
        edge_image[0, :] = 1.0  # Top edge

        result = convolve(edge_image, self.test_kernel)

        # Check if output size matches input
        self.assertEqual(edge_image.shape, result.shape)

        # Check if edge features are preserved (not zero)
        self.assertGreater(torch.sum(result[0, :]), 0.0)


class TestTwoDGauss(unittest.TestCase):
    def setUp(self):
        """Set up test cases"""
        self.cen = 7  # Default center value
        self.X, self.Y = twodgauss_grid(self.cen)

    def test_grid_shape(self):
        """Test if grid has correct shape and dimensions"""
        X, Y = twodgauss_grid(self.cen)

        # Check shapes
        self.assertEqual(X.shape, (2 * self.cen + 1,))
        self.assertEqual(Y.shape, (2 * self.cen + 1, 1))

        # Check if Y is properly transposed version of X
        self.assertTrue(torch.allclose(X, Y.T[0]))

    def test_grid_values(self):
        """Test if grid values are correct"""
        X, Y = twodgauss_grid(self.cen)

        # Check if values range from 0 to 2*cen
        self.assertEqual(X[0], 0)
        self.assertEqual(X[-1], 2 * self.cen)
        self.assertEqual(Y[0][0], 0)
        self.assertEqual(Y[-1][0], 2 * self.cen)

        # Check if step size is 1
        self.assertTrue(torch.all(X[1:] - X[:-1] == 1))
        self.assertTrue(torch.all(Y[1:] - Y[:-1] == 1))

    def test_grid_dtype(self):
        """Test if grid has correct data type"""
        X, Y = twodgauss_grid(self.cen)
        self.assertEqual(X.dtype, torch.float32)
        self.assertEqual(Y.dtype, torch.float32)

class TestTwoDGauss(unittest.TestCase):
    def setUp(self):
        """Set up test cases"""
        self.cen = 7  # Default center value
        self.X, self.Y = twodgauss_grid(self.cen)

    def test_grid_shape(self):
        """Test if grid has correct shape and dimensions"""
        X, Y = twodgauss_grid(self.cen)

        # Check shapes
        self.assertEqual(X.shape, (2 * self.cen + 1,))
        self.assertEqual(Y.shape, (2 * self.cen + 1, 1))

        # Check if Y is properly transposed version of X
        self.assertTrue(torch.allclose(X, Y.T[0]))

    def test_grid_values(self):
        """Test if grid values are correct"""
        X, Y = twodgauss_grid(self.cen)

        # Check if values range from 0 to 2*cen
        self.assertEqual(X[0], 0)
        self.assertEqual(X[-1], 2 * self.cen)
        self.assertEqual(Y[0][0], 0)
        self.assertEqual(Y[-1][0], 2 * self.cen)

        # Check if step size is 1
        self.assertTrue(torch.all(X[1:] - X[:-1] == 1))
        self.assertTrue(torch.all(Y[1:] - Y[:-1] == 1))

    def test_grid_dtype(self):
        """Test if grid has correct data type"""
        X, Y = twodgauss_grid(self.cen)
        self.assertEqual(X.dtype, torch.float32)
        self.assertEqual(Y.dtype, torch.float32)

    def test_circular_gaussian(self):
        """Test creation of circular Gaussian (q=1, pa=0)"""
        kernel = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(1.0),
            pa=torch.tensor(0.0),
            cen=self.cen,
            device='cpu')

        # Check normalization
        self.assertAlmostEqual(torch.sum(kernel).item(), 1.0, places=6)

        # Check symmetry
        center_x = center_y = self.cen
        self.assertTrue(torch.allclose(
            kernel[center_y - 1:center_y + 2, center_x - 1:center_x + 2],
            kernel[center_y - 1:center_y + 2, center_x - 1:center_x + 2].T
        ))

    def test_shifted_gaussian(self):
        """Test if Gaussian peak moves correctly with dx, dy"""
        dx, dy = torch.tensor(1.0), torch.tensor(-1.0)
        kernel = twodgauss(
            dx=dx,
            dy=dy,
            sig=torch.tensor(1.0),
            q=torch.tensor(1.0),
            pa=torch.tensor(0.0),
            cen=self.cen,
            device='cpu')

        # Find peak position
        peak_idx = torch.argmax(kernel)
        peak_y, peak_x = np.unravel_index(peak_idx.item(), kernel.shape)

        # Check if peak is at expected position (allowing for discretization)
        self.assertAlmostEqual(peak_x - self.cen, dx, delta=0.5)
        self.assertAlmostEqual(peak_y - self.cen, dy, delta=0.5)

    def test_elliptical_gaussian(self):
        """Test properties of elliptical Gaussian"""
        q = torch.tensor(0.5)  # Axis ratio
        kernel = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=q,
            pa=torch.tensor(0.0),
            cen=self.cen, device='cpu')

        # Check normalization
        self.assertAlmostEqual(torch.sum(kernel).item(), 1.0, places=6)

        # For pa=0, spread in y should be less than in x
        # Create coordinate grids relative to center
        x_coords = torch.arange(kernel.shape[1]) - self.cen
        y_coords = torch.arange(kernel.shape[0]) - self.cen

        # Calculate second moments
        x_moment = torch.sum(x_coords ** 2 * kernel.sum(dim=0))
        y_moment = torch.sum(y_coords ** 2 * kernel.sum(dim=1))

        # For q=0.5 and pa=0, y variance should be less than x variance
        self.assertLess(y_moment, x_moment)

    def test_gaussian_bounds(self):
        """Test if Gaussian handles extreme parameters gracefully"""
        # Test tiny sigma
        kernel_small = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(0.1),
            q=torch.tensor(1.0),
            pa=torch.tensor(0.0),
            cen=self.cen, device='cpu')
        self.assertAlmostEqual(torch.sum(kernel_small).item(), 1.0, places=6)

        # Test large sigma
        kernel_large = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(5.0),
            q=torch.tensor(1.0),
            pa=torch.tensor(0.0),
            cen=self.cen, device='cpu')
        self.assertAlmostEqual(torch.sum(kernel_large).item(), 1.0, places=6)

        # Test extreme ellipticity
        kernel_ellip = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(0.1),
            pa=torch.tensor(0.0),
            cen=self.cen, device='cpu')
        self.assertAlmostEqual(torch.sum(kernel_ellip).item(), 1.0, places=6)

    def test_pa_periodicity(self):
        """Test if PA=0 and PA=360 produce the same Gaussian"""
        kernel_0 = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(0.5),
            pa=torch.tensor(0.0),
            cen=self.cen, device='cpu')
        kernel_360 = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(0.5),
            pa=torch.tensor(360.0),
            cen=self.cen, device='cpu')

        self.assertTrue(torch.allclose(kernel_0, kernel_360))

    def test_different_centers(self):
        """Test if function works with different center values"""
        # Test with a different center value
        new_cen = 10
        X_new, Y_new = twodgauss_grid(new_cen)
        kernel = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(1.0),
            pa=torch.tensor(0.0),
            cen=new_cen, device='cpu')

        expected_size = 2 * new_cen + 1
        # Check normalization and shape
        self.assertAlmostEqual(torch.sum(kernel).item(), 1.0, places=6)
        self.assertEqual(kernel.shape, (expected_size, expected_size))

        # Verify the kernel is centered properly
        peak_idx = torch.argmax(kernel)
        peak_y, peak_x = np.unravel_index(peak_idx.item(), kernel.shape)
        self.assertAlmostEqual(peak_x, new_cen, delta=0.5)
        self.assertAlmostEqual(peak_y, new_cen, delta=0.5)

    def test_numpy_torch_consistency(self):
        """Test that numpy and torch implementations give consistent results"""
        # Set up test parameters
        dx = 0.5
        dy = -0.3
        sig = 0.5
        q = 0.8
        pa = 30.0
        cen = 5

        # Generate numpy version
        psf_np = twodgauss_np(dx, dy, sig, q, pa, cen)

        # Generate torch version with same parameters
        psf_torch = twodgauss(
            dx=torch.tensor(dx, dtype=torch.float32),
            dy=torch.tensor(dy, dtype=torch.float32),
            sig=torch.tensor(sig, dtype=torch.float32),
            q=torch.tensor(q, dtype=torch.float32),
            pa=torch.tensor(pa, dtype=torch.float32),
            cen=torch.tensor(cen, dtype=torch.float32), device='cpu'
        )

        # Convert torch tensor to numpy for comparison
        psf_torch_np = psf_torch.numpy()

        # Print diagnostic information
        print("\nDiagnostic Information:")
        print(f"Shapes - Numpy: {psf_np.shape}, Torch: {psf_torch_np.shape}")
        print(f"Max absolute difference: {np.max(np.abs(psf_np - psf_torch_np))}")
        print(f"Mean absolute difference: {np.mean(np.abs(psf_np - psf_torch_np))}")

        # Compare the outputs
        self.assertTrue(
            np.allclose(psf_np, psf_torch_np, rtol=1e-2, atol=1e-2),
            "Numpy and PyTorch implementations produce different results"
        )

        # Verify shapes match
        self.assertEqual(
            psf_np.shape,
            psf_torch_np.shape,
            "Output shapes differ between implementations"
        )

        # Verify normalization
        self.assertTrue(
            np.abs(np.sum(psf_np) - 1.0) < 1e-6,
            "Numpy implementation not normalized to 1.0"
        )
        self.assertTrue(
            np.abs(np.sum(psf_torch_np) - 1.0) < 1e-6,
            "PyTorch implementation not normalized to 1.0"
        )


class TestTwoDGaussFit(unittest.TestCase):
    def setUp(self):
        """Set up common test parameters"""
        self.cen = torch.tensor(5, dtype=torch.float32)
        self.rtol = 0.2  # relative tolerance for comparisons
        self.atol = 0.05  # absolute tolerance for position parameters

    def test_basic_fitting(self):
        """Test basic functionality with simple parameters"""
        # Set up test parameters as tensors
        dx_true = torch.tensor(0.5, dtype=torch.float32)
        dy_true = torch.tensor(-0.3, dtype=torch.float32)
        sig_true = torch.tensor(0.5, dtype=torch.float32)
        q_true = torch.tensor(0.6, dtype=torch.float32)
        pa_true = torch.tensor(30.0, dtype=torch.float32)

        # Create test PSF using twodgauss
        psf = twodgauss(dx_true, dy_true, sig_true, q_true, pa_true, self.cen, device='cpu')

        # Fit the Gaussian
        dx, dy, sig, q, pa = fit_gaussian_to_psf(psf, self.cen, device='cpu')

        # Convert to numpy for easier assertions
        dx, dy = dx.item(), dy.item()
        sig, q = sig.item(), q.item()
        pa = pa.item()

        # Test parameters
        # Use absolute tolerance for position parameters
        self.assertTrue(abs(dx - dx_true) <= self.atol,
                        f"dx: {dx} differs from {dx_true} by more than {self.atol}")
        self.assertTrue(abs(dy - dy_true) <= self.atol,
                        f"dy: {dy} differs from {dy_true} by more than {self.atol}")

        # Use relative tolerance for shape parameters
        self.assertTrue(isclose(sig, sig_true, rel_tol=self.rtol),
                        f"sig: {sig} != {sig_true}")




    def test_normalization(self):
        """Test that the function handles different PSF normalizations correctly"""
        # Create base PSF
        psf = twodgauss(
            dx=torch.tensor(0.2, dtype=torch.float32),
            dy=torch.tensor(0.2, dtype=torch.float32),
            sig=torch.tensor(0.5, dtype=torch.float32),
            q=torch.tensor(0.8, dtype=torch.float32),
            pa=torch.tensor(30.0, dtype=torch.float32),
            cen=self.cen, device='cpu'
        )

        # Create scaled version
        psf_scaled = psf * 1000

        # Get fits for both
        dx1, dy1, sig1, q1, pa1 = fit_gaussian_to_psf(psf, self.cen, device='cpu')
        dx2, dy2, sig2, q2, pa2 = fit_gaussian_to_psf(psf_scaled, self.cen, device='cpu')

        # Check results are the same
        self.assertTrue(
            torch.allclose(
                torch.tensor([dx1, dy1, sig1, q1, pa1]),
                torch.tensor([dx2, dy2, sig2, q2, pa2]),
                rtol=1e-5
            ),
            "Results should be identical regardless of PSF scaling"
        )


@pytest.mark.parametrize("cen, shape", [
    (1, (2, 2)),
    (2, (1, 3)),
    (0, (5, 5)),
])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_twodgauss_grid_vectorized(cen, shape, device):
    x, y = twodgauss_grid_vectorized(cen, shape, device=device)

    K = 2 * cen + 1
    expected_shape = shape + (K, K)

    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)

    assert x.shape == expected_shape
    assert y.shape == expected_shape

    assert x.device.type == device
    assert y.device.type == device

    # Optional: check that x and y are indeed coordinate grids (monotonicity test)
    assert torch.all(x[0, 0, :, 0] <= x[0, 0, :, -1])
    assert torch.all(y[0, 0, 0, :] <= y[0, 0, -1, :])


@pytest.mark.parametrize("cen", [1, 2])
@pytest.mark.parametrize("shape", [(2, 2), (3, 3)])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_twodgauss_vectorized(cen, shape, device):
    H, W = shape

    # Create input tensors
    dx = torch.zeros((H, W), dtype=torch.float32)
    dy = torch.zeros((H, W), dtype=torch.float32)
    sig = torch.ones((H, W), dtype=torch.float32) * 0.5
    q = torch.ones((H, W), dtype=torch.float32) * 0.8
    pa = torch.zeros((H, W), dtype=torch.float32)  # No rotation

    g = twodgauss_vectorized(dx, dy, sig, q, pa, cen, device=device)

    # Check shape
    K = 2 * cen + 1
    expected_shape = (H, W, K, K)
    assert g.shape == expected_shape, f"Expected shape {expected_shape}, got {g.shape}"

    # Check device
    assert g.device.type == device

    # Check normalization (sum should be ~1 for each kernel)
    kernel_sums = g.sum(dim=(-1, -2))
    assert torch.allclose(kernel_sums, torch.ones_like(kernel_sums), atol=1e-4), "Kernels are not normalized"

    # Optional: check values are non-negative and not NaN
    assert torch.all(g >= 0), "Negative values found in Gaussian kernel"
    assert not torch.isnan(g).any(), "NaNs found in Gaussian kernel"

@pytest.mark.parametrize("cen", [2])
@pytest.mark.parametrize("batch_size", [3])
@pytest.mark.parametrize("n_components", [2])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_twodgauss_multimodal_vectorized(cen, batch_size, n_components, device):
    shape = (batch_size,)
    kernel_size = 2 * cen + 1

    # Create lists of component parameters
    dx_list = [torch.zeros(shape, dtype=torch.float32) for _ in range(n_components)]
    dy_list = [torch.zeros(shape, dtype=torch.float32) for _ in range(n_components)]
    sig_list = [torch.ones(shape, dtype=torch.float32) * 0.5 for _ in range(n_components)]
    q_list = [torch.ones(shape, dtype=torch.float32) * 0.9 for _ in range(n_components)]
    pa_list = [torch.zeros(shape, dtype=torch.float32) for _ in range(n_components)]
    weight_list = [torch.ones(shape, dtype=torch.float32) for _ in range(n_components)]

    # Run the function
    result = twodgauss_multimodal_vectorized(
        dx_list, dy_list, sig_list, q_list, pa_list, weight_list, cen, batch_size, device=device
    )

    # Check shape
    assert result.shape == (batch_size, batch_size, kernel_size, kernel_size)

    # Check device
    assert result.device.type == device

    # Check values are non-negative and not NaN
    assert torch.all(result >= 0), "Negative values in multimodal Gaussian"
    assert not torch.isnan(result).any(), "NaNs in multimodal Gaussian"

def test_unpack_params_basic():
    n_components = 3
    # Create dummy parameters: 6*n_components = 18 values
    params = list(range(6 * n_components))  # [0, 1, 2, ..., 17]

    dx_list, dy_list, sig_list, q_list, pa_list, weight_list = unpack_params(params, n_components)

    assert dx_list == [0, 1, 2]
    assert dy_list == [3, 4, 5]
    assert sig_list == [6, 7, 8]
    assert q_list == [9, 10, 11]
    assert pa_list == [12, 13, 14]
    assert weight_list == [15, 16, 17]

import numpy as np

def test_loss_fn_returns_float():
    # Setup
    cen = 2
    n_components = 2
    kernel_size = 2 * cen + 1

    # Create synthetic parameters
    dx = [0.0, 0.1]
    dy = [0.0, -0.1]
    sig = [0.5, 0.4]
    q = [0.9, 0.85]
    pa = [0.0, 45.0]
    weights = [0.5, 0.5]

    # Flatten all into a param list
    params = dx + dy + sig + q + pa + weights

    # Generate synthetic observed_data
    dx_tensor = torch.tensor(dx, dtype=torch.float32)
    dy_tensor = torch.tensor(dy, dtype=torch.float32)
    sig_tensor = torch.tensor(sig, dtype=torch.float32)
    q_tensor = torch.tensor(q, dtype=torch.float32)
    pa_tensor = torch.tensor(pa, dtype=torch.float32)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)

    observed = twodgauss_multimodal(
        dx_tensor, dy_tensor, sig_tensor, q_tensor, pa_tensor, weight_tensor, cen
    )

    # Run loss function
    result = loss_fn(params, observed, cen, n_components)

    # Assertions
    assert isinstance(result, float), "Loss function should return a float"
    assert result < 1e-4, f"Loss should be small for perfect parameters but got {result}"

def test_get_bounds_structure():
    n_components = 3
    bounds = get_bounds(n_components)

    # Check correct total number of bounds
    assert len(bounds) == 6 * n_components, "Incorrect number of bounds returned"

    # Check all bounds are tuples of length 2
    for b in bounds:
        assert isinstance(b, tuple), "Bound is not a tuple"
        assert len(b) == 2, "Bound does not have length 2"
        assert all(isinstance(val, float) for val in b), "Bound values are not floats"

    # Check specific expected values
    expected = (
        [(-3.0, 3.0)] * 2 * n_components +     # dx, dy
        [(0.1, 2.0)] * n_components +          # sigma
        [(0.2, 1.0)] * n_components +          # q
        [(0.0, 180.0)] * n_components +        # pa
        [(0.01, 1.0)] * n_components           # weights
    )

    for b, exp in zip(bounds, expected):
        assert b == exp, f"Expected {exp}, got {b}"


def test_fit_multimodal_gaussian_to_psf_basic():
    torch.manual_seed(0)
    cen = 2
    kernel_size = 2 * cen + 1
    n_components = 2
    device = 'cpu'

    # Known synthetic parameters
    dx = torch.tensor([0.0, 0.2])
    dy = torch.tensor([0.0, -0.2])
    sig = torch.tensor([0.5, 0.6])
    q = torch.tensor([0.9, 0.8])
    pa = torch.tensor([0.0, 45.0])
    weights = torch.tensor([0.5, 0.5])

    # Create synthetic PSF
    psf = twodgauss_multimodal(dx, dy, sig * 5, q, pa, weights, cen)  # Apply inverse of division in final output

    # Fit it
    dx_fit, dy_fit, sig_fit, q_fit, pa_fit, weight_fit = fit_multimodal_gaussian_to_psf(psf, cen, n_components,
                                                                                        device=device)
    # Check lengths
    for param in [dx_fit, dy_fit, sig_fit, q_fit, pa_fit, weight_fit]:
        assert len(param) == n_components, f"Expected {n_components} components"

    # Optional: check if the fit is "good" by reconstructing and comparing
    dx_t = torch.tensor(dx_fit)
    dy_t = torch.tensor(dy_fit)
    sig_t = torch.tensor(sig_fit) * 5  # Re-inflate sigs
    q_t = torch.tensor(q_fit)
    pa_t = torch.tensor(pa_fit)
    wt_t = torch.tensor(weight_fit)

    psf_fit = twodgauss_multimodal(dx_t, dy_t, sig_t, q_t, pa_t, wt_t, cen)

    # Compute MSE between original and fitted PSFs
    mse = torch.mean((psf - psf_fit) ** 2).item()
    assert mse < 1e-3, f"Fit quality is poor (MSE = {mse})"

def gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    """Create a 2D Gaussian kernel."""
    ax = torch.arange(-size // 2 + 1., size // 2 + 1.)
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    return kernel / kernel.sum()

def test_deconvolve_psfs_reblurring():
    torch.manual_seed(0)
    size = 9
    cen = size // 2

    # Create base PSF (2D Gaussian)
    psf1 = torch.exp(-((torch.arange(size) - cen) ** 2).float() / 2).unsqueeze(0)
    psf1 = psf1.T @ psf1
    psf1 = psf1 / psf1.sum()

    # Apply Gaussian blur to create psf2
    g_kernel = gaussian_kernel(3, 0.5)
    g_kernel = g_kernel.to(psf1.dtype)
    g_kernel = g_kernel.unsqueeze(0).unsqueeze(0)  # shape (1,1,3,3)
    psf1_batch = psf1.unsqueeze(0).unsqueeze(0)  # shape (1,1,H,W)
    psf2 = F.conv2d(psf1_batch, g_kernel, padding=1).squeeze(0).squeeze(0)
    psf2 = psf2 / psf2.sum()

    # Deconvolve
    kernel = deconvolve_psfs(psf1, psf2)

    # Check shape
    assert kernel.shape == psf1.shape

    # Check it's real
    assert torch.isreal(kernel).all()

    # Check re-blurring
    psf1_fft = fft2(psf1)
    kernel_fft = fft2(kernel)
    recon_fft = psf1_fft * kernel_fft
    recon = torch.real(ifft2(recon_fft))
    recon = recon / recon.sum()

    mse = torch.mean((recon - psf2) ** 2).item()
    assert mse < 1e-2, f"Re-blurred PSF does not match (MSE = {mse})"

def test_torch_simple_fit_gaussian_accuracy():
    torch.manual_seed(0)
    device = "cpu"
    cen = 5

    # Ground truth parameters
    true_params = {
        "dx": torch.tensor(0.1),
        "dy": torch.tensor(-0.1),
        "sig": torch.tensor(0.8),
        "q": torch.tensor(0.9),
        "pa": torch.tensor(30.0)
    }

    # Generate synthetic kernel
    kernel = twodgauss(
        dx=true_params["dx"],
        dy=true_params["dy"],
        sig=true_params["sig"],
        q=true_params["q"],
        pa=true_params["pa"],
        cen=cen,
        device=device
    )

    # Fit the Gaussian
    fit_params = torch_simple_fit_gaussian(kernel, cen=cen, max_iter=200)

    # Check output structure
    assert isinstance(fit_params, list)
    assert len(fit_params) == 5
    assert all(isinstance(p, float) for p in fit_params)

    # Optionally validate parameter accuracy
    keys = ["dx", "dy", "sig", "q"]
    for i, key in enumerate(keys):
        error = abs(fit_params[i] - true_params[key])
        assert error < 0.15, f"{key} off by {error:.3f} (expected ~{true_params[key]})"

if __name__ == '__main__':
    unittest.main()