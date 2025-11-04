import unittest
import torch
import numpy as np
from unittest.mock import patch, Mock
from dfpsf.utils import (
    get_device,
    convolve,
    twodgauss_grid,
    twodgauss,
    twodgauss_np,
    twodgauss_multimodal,
    twodgauss_grid_vectorized,
    twodgauss_vectorized,
    twodgauss_multimodal_vectorized,
    fit_gaussian_to_psf,
    fit_multimodal_gaussian_to_psf,
    unpack_params,
    get_bounds,
    loss_fn,
    deconvolve_psfs,
    torch_simple_fit_gaussian,
)


class TestGetDevice(unittest.TestCase):
    """Tests for get_device function"""

    @patch("torch.cuda.is_available")
    @patch("torch.cuda.device_count")
    def test_cuda_available(self, mock_device_count, mock_is_available):
        """Test that CUDA device is returned when available"""
        mock_is_available.return_value = True
        mock_device_count.return_value = 1

        device = get_device()
        self.assertEqual(str(device), "cuda:0")

    @patch("torch.cuda.is_available")
    def test_cuda_not_available(self, mock_is_available):
        """Test that CPU device is returned when CUDA is not available"""
        mock_is_available.return_value = False

        device = get_device()
        self.assertEqual(str(device), "cpu")

    @patch("torch.cuda.is_available")
    @patch("torch.cuda.device_count")
    def test_cuda_exception_fallback(self, mock_device_count, mock_is_available):
        """Test fallback to CPU when CUDA raises an exception"""
        mock_is_available.side_effect = Exception("CUDA error")

        device = get_device()
        self.assertEqual(str(device), "cpu")


class TestConvolve(unittest.TestCase):
    """Tests for convolve function"""

    def test_convolve_basic(self):
        """Test basic convolution operation"""
        # Create a simple image and kernel
        image = torch.ones(10, 10) * 5.0
        kernel = torch.ones(3, 3) / 9.0  # Uniform kernel

        result = convolve(image, kernel)

        # Result should have same shape as input
        self.assertEqual(result.shape, image.shape)
        # Result should be a tensor
        self.assertIsInstance(result, torch.Tensor)

    def test_convolve_flux_conservation(self):
        """Test that convolution approximately conserves flux"""
        image = torch.randn(20, 20) + 10.0  # Add positive offset
        kernel = torch.randn(5, 5)
        kernel = kernel / kernel.sum()  # Normalize kernel

        result = convolve(image, kernel)

        # Check flux is approximately conserved (within numerical precision)
        self.assertAlmostEqual(
            result.sum().item(), image.sum().item(), delta=0.1 * image.sum().item()
        )

    def test_convolve_with_background(self):
        """Test convolution handles background subtraction"""
        image = torch.ones(10, 10) * 5.0
        image[0, 0] = 1.0  # Set minimum value
        kernel = torch.ones(3, 3) / 9.0

        result = convolve(image, kernel)

        # Result should have reasonable values
        self.assertTrue(torch.all(torch.isfinite(result)))


class TestTwodgaussGrid(unittest.TestCase):
    """Tests for twodgauss_grid function"""

    def test_grid_shape(self):
        """Test that grid has correct shape"""
        cen = 5
        x, y = twodgauss_grid(cen)

        expected_size = 2 * cen + 1
        self.assertEqual(x.shape, (expected_size,))
        self.assertEqual(y.shape, (expected_size, 1))

    def test_grid_values(self):
        """Test that grid contains correct values"""
        cen = 3
        x, y = twodgauss_grid(cen)

        # Check x ranges from 0 to 2*cen
        self.assertEqual(x[0].item(), 0.0)
        self.assertEqual(x[-1].item(), float(2 * cen))


class TestTwodgauss(unittest.TestCase):
    """Tests for twodgauss function"""

    def test_gaussian_normalization(self):
        """Test that Gaussian is normalized"""
        dx = torch.tensor(0.0)
        dy = torch.tensor(0.0)
        sig = torch.tensor(1.0)
        q = torch.tensor(1.0)
        pa = torch.tensor(0.0)
        cen = 5

        g = twodgauss(dx, dy, sig, q, pa, cen, device="cpu")

        # Gaussian should sum to 1
        self.assertAlmostEqual(g.sum().item(), 1.0, places=5)

    def test_gaussian_shape(self):
        """Test that Gaussian has correct shape"""
        dx = torch.tensor(0.0)
        dy = torch.tensor(0.0)
        sig = torch.tensor(1.0)
        q = torch.tensor(1.0)
        pa = torch.tensor(0.0)
        cen = 5

        g = twodgauss(dx, dy, sig, q, pa, cen, device="cpu")

        expected_size = 2 * cen + 1
        self.assertEqual(g.shape, (expected_size, expected_size))

    def test_gaussian_centered(self):
        """Test that Gaussian is centered when dx=dy=0"""
        dx = torch.tensor(0.0)
        dy = torch.tensor(0.0)
        sig = torch.tensor(1.0)
        q = torch.tensor(1.0)
        pa = torch.tensor(0.0)
        cen = 5

        g = twodgauss(dx, dy, sig, q, pa, cen, device="cpu")

        # Maximum should be at center
        max_idx = torch.argmax(g)
        max_i, max_j = max_idx // g.shape[1], max_idx % g.shape[1]
        self.assertEqual(max_i.item(), cen)
        self.assertEqual(max_j.item(), cen)

    def test_gaussian_parameter_clamping(self):
        """Test that parameters are clamped to safe ranges"""
        dx = torch.tensor(0.0)
        dy = torch.tensor(0.0)
        sig = torch.tensor(10.0)  # Very large sigma
        q = torch.tensor(0.0001)  # Very small q
        pa = torch.tensor(0.0)
        cen = 5

        # Should not raise an error
        g = twodgauss(dx, dy, sig, q, pa, cen, device="cpu")
        self.assertTrue(torch.all(torch.isfinite(g)))


class TestTwodgaussNp(unittest.TestCase):
    """Tests for twodgauss_np function"""

    def test_numpy_gaussian_normalization(self):
        """Test that NumPy Gaussian is normalized"""
        g = twodgauss_np(dx=0.0, dy=0.0, sig=1.0, q=1.0, pa=0.0, cen=5)

        # Gaussian should sum to approximately 1
        self.assertAlmostEqual(np.sum(g), 1.0, places=5)

    def test_numpy_gaussian_shape(self):
        """Test that NumPy Gaussian has correct shape"""
        cen = 5
        g = twodgauss_np(dx=0.0, dy=0.0, sig=1.0, q=1.0, pa=0.0, cen=cen)

        expected_size = 2 * cen + 1
        self.assertEqual(g.shape, (expected_size, expected_size))

    def test_numpy_vs_torch_consistency(self):
        """Test that NumPy and Torch versions give similar results"""
        dx, dy, sig, q, pa, cen = 0.5, 0.3, 1.2, 0.8, 45.0, 5

        g_np = twodgauss_np(dx, dy, sig, q, pa, cen)
        g_torch = twodgauss(
            torch.tensor(dx),
            torch.tensor(dy),
            torch.tensor(sig),
            torch.tensor(q),
            torch.tensor(pa),
            cen,
            device="cpu",
        ).numpy()

        # Results should be very similar
        np.testing.assert_allclose(g_np, g_torch, rtol=1e-5, atol=1e-6)


class TestTwodgaussMultimodal(unittest.TestCase):
    """Tests for twodgauss_multimodal function"""

    def test_multimodal_normalization(self):
        """Test that multimodal Gaussian is normalized"""
        dx_list = [torch.tensor(0.0), torch.tensor(0.5)]
        dy_list = [torch.tensor(0.0), torch.tensor(-0.5)]
        sig_list = [torch.tensor(1.0), torch.tensor(0.8)]
        q_list = [torch.tensor(1.0), torch.tensor(0.9)]
        pa_list = [torch.tensor(0.0), torch.tensor(45.0)]
        weight_list = torch.tensor([0.6, 0.4])

        g = twodgauss_multimodal(
            dx_list, dy_list, sig_list, q_list, pa_list, weight_list, cen=5
        )

        # Should sum to 1
        self.assertAlmostEqual(g.sum().item(), 1.0, places=5)

    def test_multimodal_single_component(self):
        """Test that multimodal with one component equals single Gaussian"""
        dx = torch.tensor(0.5)
        dy = torch.tensor(0.3)
        sig = torch.tensor(1.0)
        q = torch.tensor(0.8)
        pa = torch.tensor(30.0)

        g_single = twodgauss(dx, dy, sig, q, pa, cen=5, device="cpu")
        g_multi = twodgauss_multimodal(
            [dx], [dy], [sig], [q], [pa], torch.tensor([1.0]), cen=5
        )

        # Should be nearly identical
        torch.testing.assert_close(g_single, g_multi, rtol=1e-5, atol=1e-6)


class TestTwodgaussVectorized(unittest.TestCase):
    """Tests for vectorized Gaussian functions"""

    def test_vectorized_grid_shape(self):
        """Test vectorized grid shape"""
        cen = 3
        shape = (10, 10)
        x, y = twodgauss_grid_vectorized(cen, shape)

        K = 2 * cen + 1
        self.assertEqual(x.shape, (shape[0], shape[1], K, K))
        self.assertEqual(y.shape, (shape[0], shape[1], K, K))

    def test_vectorized_gaussian_batch(self):
        """Test vectorized Gaussian produces correct batch shape"""
        batch_size = 5
        dx = torch.zeros(batch_size)
        dy = torch.zeros(batch_size)
        sig = torch.ones(batch_size)
        q = torch.ones(batch_size)
        pa = torch.zeros(batch_size)
        cen = 3

        g = twodgauss_vectorized(dx, dy, sig, q, pa, cen, device="cpu")

        K = 2 * cen + 1
        self.assertEqual(g.shape, (batch_size, batch_size, K, K))


class TestFitGaussianToPsf(unittest.TestCase):
    """Tests for fit_gaussian_to_psf function"""

    def test_fit_gaussian_basic(self):
        """Test basic Gaussian fitting"""
        # Create a known Gaussian
        cen = 7
        dx_true = torch.tensor(0.5)
        dy_true = torch.tensor(0.3)
        sig_true = torch.tensor(0.8)
        q_true = torch.tensor(0.9)
        pa_true = torch.tensor(45.0)

        psf = twodgauss(dx_true, dy_true, sig_true, q_true, pa_true, cen, device="cpu")

        # Fit it
        dx, dy, sig, q, pa = fit_gaussian_to_psf(psf, cen, device="cpu")

        # Parameters should be reasonably close (moment analysis is approximate)
        self.assertAlmostEqual(dx.item(), dx_true.item(), delta=0.5)
        self.assertAlmostEqual(dy.item(), dy_true.item(), delta=0.5)
        self.assertAlmostEqual(sig.item(), sig_true.item(), delta=0.3)

    def test_fit_gaussian_returns_bounded_params(self):
        """Test that fit returns parameters within bounds"""
        psf = torch.randn(15, 15)
        psf = torch.abs(psf)  # Make positive
        psf = psf / psf.sum()

        dx, dy, sig, q, pa = fit_gaussian_to_psf(psf, cen=7, device="cpu")

        # Check bounds
        self.assertTrue(0.01 <= sig.item() <= 1.0)
        self.assertTrue(0.01 <= q.item() <= 1.0)
        self.assertTrue(0.0 <= pa.item() <= 360.0)


class TestUnpackParams(unittest.TestCase):
    """Tests for unpack_params function"""

    def test_unpack_two_components(self):
        """Test unpacking parameters for 2 components"""
        n_components = 2
        params = [
            0.1,
            0.2,  # dx
            0.3,
            0.4,  # dy
            1.0,
            1.1,  # sig
            0.8,
            0.9,  # q
            30.0,
            45.0,  # pa
            0.5,
            0.5,  # weight
        ]

        dx, dy, sig, q, pa, weight = unpack_params(params, n_components)

        self.assertEqual(len(dx), 2)
        self.assertEqual(len(dy), 2)
        self.assertEqual(dx[0], 0.1)
        self.assertEqual(weight[1], 0.5)


class TestGetBounds(unittest.TestCase):
    """Tests for get_bounds function"""

    def test_bounds_length(self):
        """Test that bounds has correct length"""
        n_components = 3
        bounds = get_bounds(n_components)

        # 6 parameters per component
        self.assertEqual(len(bounds), 6 * n_components)

    def test_bounds_structure(self):
        """Test that bounds are tuples with min/max"""
        bounds = get_bounds(2)

        for bound in bounds:
            self.assertIsInstance(bound, tuple)
            self.assertEqual(len(bound), 2)
            self.assertLess(bound[0], bound[1])


class TestLossFn(unittest.TestCase):
    """Tests for loss_fn function"""

    def test_loss_fn_returns_float(self):
        """Test that loss function returns a float"""
        psf = torch.randn(11, 11)
        psf = torch.abs(psf) / torch.sum(torch.abs(psf))
        params = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.8, 0.8, 0.0, 0.0, 0.5, 0.5]

        loss = loss_fn(params, psf, cen=5, n_components=2)

        self.assertIsInstance(loss, float)
        self.assertGreaterEqual(loss, 0.0)

    def test_loss_fn_perfect_match(self):
        """Test that perfect match gives near-zero loss"""
        # Create a Gaussian
        dx_list = [0.1, 0.2]
        dy_list = [0.15, -0.1]
        sig_list = [1.0, 0.8]
        q_list = [0.9, 0.85]
        pa_list = [30.0, 60.0]
        weight_list = [0.6, 0.4]

        psf = twodgauss_multimodal(
            [torch.tensor(x) for x in dx_list],
            [torch.tensor(x) for x in dy_list],
            [torch.tensor(x) for x in sig_list],
            [torch.tensor(x) for x in q_list],
            [torch.tensor(x) for x in pa_list],
            torch.tensor(weight_list),
            cen=5,
        )

        # Use same parameters
        params = dx_list + dy_list + sig_list + q_list + pa_list + weight_list
        loss = loss_fn(params, psf, cen=5, n_components=2)

        # Loss should be very small
        self.assertLess(loss, 1e-4)


class TestDeconvolvePsfs(unittest.TestCase):
    """Tests for deconvolve_psfs function"""

    def test_deconvolve_shape(self):
        """Test that deconvolution returns correct shape"""
        psf1 = torch.randn(15, 15)
        psf2 = torch.randn(15, 15)

        kernel = deconvolve_psfs(psf1, psf2)

        self.assertEqual(kernel.shape, psf1.shape)

    def test_deconvolve_returns_real(self):
        """Test that deconvolution returns real-valued tensor"""
        psf1 = torch.randn(15, 15)
        psf2 = torch.randn(15, 15)

        kernel = deconvolve_psfs(psf1, psf2)

        # Should be real (not complex)
        self.assertFalse(torch.is_complex(kernel))

    def test_deconvolve_with_regularization(self):
        """Test deconvolution with different regularization values"""
        psf1 = torch.randn(15, 15)
        psf2 = torch.randn(15, 15)

        kernel1 = deconvolve_psfs(psf1, psf2, regularization=1e-3)
        kernel2 = deconvolve_psfs(psf1, psf2, regularization=1e-1)

        # Different regularization should give different results
        self.assertFalse(torch.allclose(kernel1, kernel2))


class TestTorchSimpleFitGaussian(unittest.TestCase):
    """Tests for torch_simple_fit_gaussian function"""

    def test_fit_returns_five_parameters(self):
        """Test that fit returns 5 parameters"""
        kernel = torch.randn(11, 11)
        kernel = torch.abs(kernel) / torch.sum(torch.abs(kernel))

        params = torch_simple_fit_gaussian(kernel, cen=5, max_iter=10)

        self.assertEqual(len(params), 5)

    def test_fit_parameters_are_floats(self):
        """Test that returned parameters are floats"""
        kernel = torch.randn(11, 11)
        kernel = torch.abs(kernel) / torch.sum(torch.abs(kernel))

        params = torch_simple_fit_gaussian(kernel, cen=5, max_iter=10)

        for param in params:
            self.assertIsInstance(param, float)

    def test_fit_with_auto_center(self):
        """Test fitting with automatic center calculation"""
        kernel = torch.randn(20, 20)
        kernel = torch.abs(kernel) / torch.sum(torch.abs(kernel))

        params = torch_simple_fit_gaussian(kernel, cen=None, max_iter=10)

        # Should still return 5 parameters
        self.assertEqual(len(params), 5)


class TestFitMultimodalGaussianToPsf(unittest.TestCase):
    """Tests for fit_multimodal_gaussian_to_psf function"""

    def test_fit_returns_six_lists(self):
        """Test that fit returns 6 parameter lists"""
        psf = torch.randn(15, 15)
        psf = torch.abs(psf) / torch.sum(torch.abs(psf))

        result = fit_multimodal_gaussian_to_psf(psf, cen=7, n_components=2)

        self.assertEqual(len(result), 6)

    def test_fit_component_count(self):
        """Test that each list has correct number of components"""
        psf = torch.randn(15, 15)
        psf = torch.abs(psf) / torch.sum(torch.abs(psf))
        n_components = 3

        dx, dy, sig, q, pa, weight = fit_multimodal_gaussian_to_psf(
            psf, cen=7, n_components=n_components
        )

        self.assertEqual(len(dx), n_components)
        self.assertEqual(len(dy), n_components)
        self.assertEqual(len(sig), n_components)
        self.assertEqual(len(q), n_components)
        self.assertEqual(len(pa), n_components)
        self.assertEqual(len(weight), n_components)


class TestTwodgaussMultimodalVectorized(unittest.TestCase):
    """Tests for twodgauss_multimodal_vectorized function"""

    def test_vectorized_multimodal_shape(self):
        """Test that vectorized multimodal returns correct shape"""
        batch_size = 5
        dx_list = [torch.zeros(batch_size), torch.ones(batch_size)]
        dy_list = [torch.zeros(batch_size), torch.zeros(batch_size)]
        sig_list = [torch.ones(batch_size), torch.ones(batch_size) * 0.8]
        q_list = [torch.ones(batch_size), torch.ones(batch_size) * 0.9]
        pa_list = [torch.zeros(batch_size), torch.ones(batch_size) * 45]
        weight_list = [torch.ones(batch_size) * 0.5, torch.ones(batch_size) * 0.5]
        cen = 3

        g = twodgauss_multimodal_vectorized(
            dx_list, dy_list, sig_list, q_list, pa_list, weight_list, cen
        )

        K = 2 * cen + 1
        self.assertEqual(g.shape, (batch_size, batch_size, K, K))


if __name__ == "__main__":
    unittest.main()
