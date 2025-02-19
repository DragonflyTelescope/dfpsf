import unittest
import torch
import torch.nn.functional as F
import numpy as np
from psf_matching.utils import convolve, twodgauss, twodgauss_np, twodgauss_grid, fit_gaussian_to_psf  # Update with your actual import path
from math import isclose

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
        self.assertEqual(result.dtype, torch.float32)

        # Test with float16
        image_16 = self.test_image.to(torch.float16)
        kernel_16 = self.test_kernel.to(torch.float16)
        result = convolve(image_16, kernel_16)
        self.assertEqual(result.dtype, torch.float32)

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
            cen=self.cen)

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
            cen=self.cen)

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
            cen=self.cen)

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
            cen=self.cen)
        self.assertAlmostEqual(torch.sum(kernel_small).item(), 1.0, places=6)

        # Test large sigma
        kernel_large = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(5.0),
            q=torch.tensor(1.0),
            pa=torch.tensor(0.0),
            cen=self.cen)
        self.assertAlmostEqual(torch.sum(kernel_large).item(), 1.0, places=6)

        # Test extreme ellipticity
        kernel_ellip = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(0.1),
            pa=torch.tensor(0.0),
            cen=self.cen)
        self.assertAlmostEqual(torch.sum(kernel_ellip).item(), 1.0, places=6)

    def test_pa_periodicity(self):
        """Test if PA=0 and PA=360 produce the same Gaussian"""
        kernel_0 = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(0.5),
            pa=torch.tensor(0.0),
            cen=self.cen)
        kernel_360 = twodgauss(
            dx=torch.tensor(0.0),
            dy=torch.tensor(0.0),
            sig=torch.tensor(1.0),
            q=torch.tensor(0.5),
            pa=torch.tensor(360.0),
            cen=self.cen)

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
            cen=new_cen)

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
            cen=torch.tensor(cen, dtype=torch.float32)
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
        q_true = torch.tensor(0.8, dtype=torch.float32)
        pa_true = torch.tensor(30.0, dtype=torch.float32)

        # Create test PSF using twodgauss
        psf = twodgauss(dx_true, dy_true, sig_true, q_true, pa_true, self.cen)

        # Fit the Gaussian
        dx, dy, sig, q, pa = fit_gaussian_to_psf(psf, self.cen)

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
        self.assertTrue(isclose(q, q_true, rel_tol=self.rtol),
                        f"q: {q} != {q_true}")

        # Check PA with wraparound handling
        pa_diff = min(abs(pa - pa_true), abs(pa - pa_true + 360), abs(pa - pa_true - 360))
        self.assertLess(pa_diff, 5, f"pa: {pa} != {pa_true}")


    def test_normalization(self):
        """Test that the function handles different PSF normalizations correctly"""
        # Create base PSF
        psf = twodgauss(
            dx=torch.tensor(0.2, dtype=torch.float32),
            dy=torch.tensor(0.2, dtype=torch.float32),
            sig=torch.tensor(0.5, dtype=torch.float32),
            q=torch.tensor(0.8, dtype=torch.float32),
            pa=torch.tensor(30.0, dtype=torch.float32),
            cen=self.cen
        )

        # Create scaled version
        psf_scaled = psf * 1000

        # Get fits for both
        dx1, dy1, sig1, q1, pa1 = fit_gaussian_to_psf(psf, self.cen)
        dx2, dy2, sig2, q2, pa2 = fit_gaussian_to_psf(psf_scaled, self.cen)

        # Check results are the same
        self.assertTrue(
            torch.allclose(
                torch.tensor([dx1, dy1, sig1, q1, pa1]),
                torch.tensor([dx2, dy2, sig2, q2, pa2]),
                rtol=1e-5
            ),
            "Results should be identical regardless of PSF scaling"
        )




if __name__ == '__main__':
    unittest.main()