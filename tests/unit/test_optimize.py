import unittest
import numpy as np
import torch
from unittest.mock import patch, Mock
from dfpsf.optimize import optimize


class TestOptimizeDouble(unittest.TestCase):
    """Tests for optimize function with problem_type='double'"""

    @patch("dfpsf.optimize.optimize_double")
    def test_optimize_double_basic(self, mock_optimize_double):
        """Test basic double kernel optimization"""
        # Create mock PSFs
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        # Mock the optimizer to return simple parameters (non-multimodal)
        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        # Call optimize
        s1, o1, kernel1, kernel2 = optimize(
            psf1, psf2, cen=7, n_steps=100, problem_type="double", use_multimodal=False
        )

        # Verify optimizer was called
        mock_optimize_double.assert_called_once()

        # Check return types
        self.assertIsInstance(s1, float)
        self.assertIsInstance(o1, float)
        self.assertIsInstance(kernel1, np.ndarray)
        self.assertIsInstance(kernel2, np.ndarray)

        # Check kernel shapes
        self.assertEqual(kernel1.shape, (15, 15))
        self.assertEqual(kernel2.shape, (15, 15))

    @patch("dfpsf.optimize.optimize_double")
    def test_optimize_double_multimodal(self, mock_optimize_double):
        """Test double kernel optimization with multimodal Gaussians"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)
        n_components = 2

        # Create mock multimodal parameters
        # s1, o1, then 5 params * n_components for kernel1, n_components weights,
        # 5 params * n_components for kernel2, n_components weights
        mock_params = torch.tensor(
            [
                1.0,
                0.0,  # s1, o1
                # Kernel 1 components (dx, dy, sig, q, pa for each)
                0.1,
                0.1,
                0.5,
                0.8,
                45.0,
                0.2,
                0.15,
                0.6,
                0.85,
                30.0,
                # Kernel 1 weights
                0.6,
                0.4,
                # Kernel 2 components
                0.05,
                0.05,
                0.7,
                0.9,
                60.0,
                0.1,
                0.1,
                0.65,
                0.88,
                20.0,
                # Kernel 2 weights
                0.5,
                0.5,
            ]
        )
        mock_optimize_double.return_value = (mock_params, 0.3)

        s1, o1, kernel1, kernel2 = optimize(
            psf1,
            psf2,
            cen=7,
            n_steps=100,
            problem_type="double",
            use_multimodal=True,
            n_components=n_components,
        )

        # Check return types
        self.assertIsInstance(s1, float)
        self.assertIsInstance(o1, float)
        self.assertIsInstance(kernel1, np.ndarray)
        self.assertIsInstance(kernel2, np.ndarray)

        # Check kernels are normalized (should sum to ~1)
        self.assertAlmostEqual(np.sum(kernel1), 1.0, places=4)
        self.assertAlmostEqual(np.sum(kernel2), 1.0, places=4)

    @patch("dfpsf.optimize.optimize_double")
    def test_optimize_double_auto_center(self, mock_optimize_double):
        """Test that center is automatically calculated when cen=None"""
        psf1 = np.random.randn(20, 20).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        s1, o1, kernel1, kernel2 = optimize(
            psf1, psf2, cen=None, problem_type="double", use_multimodal=False
        )

        # Center should be max(20, 15) // 2 = 10
        # Check that optimizer was called with cen=10
        call_args = mock_optimize_double.call_args
        self.assertEqual(call_args[0][2], 10)  # Third positional arg is cen

    @patch("dfpsf.optimize.optimize_double")
    def test_optimize_double_with_seed(self, mock_optimize_double):
        """Test that seed is passed to optimizer"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        optimize(
            psf1,
            psf2,
            cen=7,
            problem_type="double",
            use_multimodal=False,
            seed=42,
        )

        # Check that seed was passed
        call_args = mock_optimize_double.call_args
        self.assertEqual(call_args[0][8], 42)  # seed is 9th positional arg

    @patch("dfpsf.optimize.optimize_double")
    def test_optimize_double_verbose_flag(self, mock_optimize_double):
        """Test that verbose flag is passed correctly"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        optimize(
            psf1,
            psf2,
            cen=7,
            problem_type="double",
            use_multimodal=False,
            verbose=False,
        )

        # Check verbose flag
        call_args = mock_optimize_double.call_args
        self.assertEqual(call_args[0][7], False)  # verbose is 8th positional arg


class TestOptimizeSingle(unittest.TestCase):
    """Tests for optimize function with problem_type='single'"""

    @patch("dfpsf.optimize.optimize_single")
    def test_optimize_single_basic(self, mock_optimize_single):
        """Test basic single kernel optimization"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        # Mock single kernel optimizer return
        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0])
        mock_optimize_single.return_value = (mock_params, 0.4)

        s1, o1, kernel1, kernel2 = optimize(psf1, psf2, cen=7, problem_type="single")

        # Verify optimizer was called
        mock_optimize_single.assert_called_once()

        # Check return types
        self.assertIsInstance(s1, float)
        self.assertIsInstance(o1, float)
        self.assertIsInstance(kernel1, np.ndarray)
        self.assertIsInstance(kernel2, np.ndarray)

        # For single kernel, kernel2 should be all ones
        np.testing.assert_array_equal(kernel2, np.ones_like(kernel1))

    @patch("dfpsf.optimize.optimize_single")
    def test_optimize_single_kernel_properties(self, mock_optimize_single):
        """Test that single kernel has correct properties"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0])
        mock_optimize_single.return_value = (mock_params, 0.4)

        s1, o1, kernel1, kernel2 = optimize(psf1, psf2, cen=7, problem_type="single")

        # Kernel1 should be normalized
        self.assertAlmostEqual(np.sum(kernel1), 1.0, places=4)

        # Kernel1 should have correct dtype
        self.assertEqual(kernel1.dtype, np.float64)

    @patch("dfpsf.optimize.optimize_single")
    def test_optimize_single_with_device(self, mock_optimize_single):
        """Test that device parameter is passed correctly"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0])
        mock_optimize_single.return_value = (mock_params, 0.4)

        optimize(psf1, psf2, cen=7, problem_type="single", device="cpu")

        # Verify device was passed
        call_kwargs = mock_optimize_single.call_args.kwargs
        self.assertEqual(call_kwargs["device"], "cpu")


class TestOptimizeErrorHandling(unittest.TestCase):
    """Tests for error handling in optimize function"""

    def test_invalid_problem_type(self):
        """Test that invalid problem_type raises ValueError"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        with self.assertRaises(ValueError) as context:
            optimize(psf1, psf2, cen=7, problem_type="invalid")

        self.assertIn("Invalid problem type", str(context.exception))
        self.assertIn("single", str(context.exception))
        self.assertIn("double", str(context.exception))

    @patch("dfpsf.optimize.optimize_double")
    def test_empty_psf_handling(self, mock_optimize_double):
        """Test behavior with empty PSFs"""
        psf1 = np.zeros((15, 15), dtype=np.float64)
        psf2 = np.zeros((15, 15), dtype=np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        # Should not raise an error
        s1, o1, kernel1, kernel2 = optimize(
            psf1, psf2, cen=7, problem_type="double", use_multimodal=False
        )

        self.assertIsNotNone(kernel1)
        self.assertIsNotNone(kernel2)


class TestOptimizeParameterValidation(unittest.TestCase):
    """Tests for parameter validation in optimize function"""

    @patch("dfpsf.optimize.optimize_double")
    def test_n_steps_parameter(self, mock_optimize_double):
        """Test that n_steps parameter is passed correctly"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        optimize(
            psf1,
            psf2,
            cen=7,
            n_steps=5000,
            problem_type="double",
            use_multimodal=False,
        )

        # Verify n_steps was passed
        call_args = mock_optimize_double.call_args
        self.assertEqual(call_args[0][3], 5000)

    @patch("dfpsf.optimize.optimize_double")
    def test_n_components_parameter(self, mock_optimize_double):
        """Test that n_components parameter is used correctly"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)
        n_components = 3

        # Create params for 3 components
        mock_params = torch.tensor(
            [
                1.0,
                0.0,  # s1, o1
                # Kernel 1: 3 components * 5 params each
                0.1,
                0.1,
                0.5,
                0.8,
                45.0,
                0.2,
                0.15,
                0.6,
                0.85,
                30.0,
                0.3,
                0.2,
                0.55,
                0.82,
                60.0,
                # Kernel 1 weights (3)
                0.4,
                0.3,
                0.3,
                # Kernel 2: 3 components * 5 params
                0.05,
                0.05,
                0.7,
                0.9,
                60.0,
                0.1,
                0.1,
                0.65,
                0.88,
                20.0,
                0.15,
                0.12,
                0.68,
                0.87,
                40.0,
                # Kernel 2 weights (3)
                0.35,
                0.35,
                0.3,
            ]
        )
        mock_optimize_double.return_value = (mock_params, 0.3)

        s1, o1, kernel1, kernel2 = optimize(
            psf1,
            psf2,
            cen=7,
            problem_type="double",
            use_multimodal=True,
            n_components=n_components,
        )

        # Verify n_components was passed
        call_args = mock_optimize_double.call_args
        self.assertEqual(call_args[0][5], n_components)

        # Kernels should still be valid
        self.assertAlmostEqual(np.sum(kernel1), 1.0, places=4)
        self.assertAlmostEqual(np.sum(kernel2), 1.0, places=4)


class TestOptimizeReturnValues(unittest.TestCase):
    """Tests for return value properties of optimize function"""

    @patch("dfpsf.optimize.optimize_double")
    def test_return_value_s1_range(self, mock_optimize_double):
        """Test that s1 scaling factor is within reasonable range"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        # Test with different s1 values
        for s1_val in [0.5, 1.0, 2.0]:
            mock_params = torch.tensor(
                [s1_val, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0]
            )
            mock_optimize_double.return_value = (mock_params, 0.5)

            s1, o1, kernel1, kernel2 = optimize(
                psf1, psf2, cen=7, problem_type="double", use_multimodal=False
            )

            self.assertEqual(s1, s1_val)
            self.assertIsInstance(s1, float)

    @patch("dfpsf.optimize.optimize_double")
    def test_return_value_o1_range(self, mock_optimize_double):
        """Test that o1 offset is within reasonable range"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        # Test with different o1 values
        for o1_val in [-0.5, 0.0, 0.5]:
            mock_params = torch.tensor(
                [1.0, o1_val, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0]
            )
            mock_optimize_double.return_value = (mock_params, 0.5)

            s1, o1, kernel1, kernel2 = optimize(
                psf1, psf2, cen=7, problem_type="double", use_multimodal=False
            )

            self.assertEqual(o1, o1_val)
            self.assertIsInstance(o1, float)

    @patch("dfpsf.optimize.optimize_double")
    def test_kernel_normalization(self, mock_optimize_double):
        """Test that returned kernels are properly normalized"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        s1, o1, kernel1, kernel2 = optimize(
            psf1, psf2, cen=7, problem_type="double", use_multimodal=False
        )

        # Both kernels should sum to approximately 1
        self.assertAlmostEqual(np.sum(kernel1), 1.0, places=4)
        self.assertAlmostEqual(np.sum(kernel2), 1.0, places=4)

        # Kernels should be non-negative
        self.assertTrue(np.all(kernel1 >= 0))
        self.assertTrue(np.all(kernel2 >= 0))


class TestOptimizeIntegration(unittest.TestCase):
    """Integration tests that check consistency between components"""

    @patch("dfpsf.optimize.optimize_double")
    def test_multimodal_vs_single_gaussian_consistency(self, mock_optimize_double):
        """Test that single component multimodal equals single Gaussian"""
        psf1 = np.random.randn(15, 15).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        # Single Gaussian parameters
        single_params = torch.tensor(
            [1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0]
        )

        # Multimodal with 1 component (should be similar to single Gaussian)
        multi_params = torch.tensor(
            [
                1.0,
                0.0,  # s1, o1
                0.1,
                0.1,
                0.5,
                0.8,
                45.0,  # kernel 1
                1.0,  # weight
                0.0,
                0.0,
                0.6,
                0.9,
                30.0,  # kernel 2
                1.0,  # weight
            ]
        )

        # Get single Gaussian result
        mock_optimize_double.return_value = (single_params, 0.5)
        s1_single, o1_single, k1_single, k2_single = optimize(
            psf1, psf2, cen=7, problem_type="double", use_multimodal=False
        )

        # Get multimodal result with 1 component
        mock_optimize_double.return_value = (multi_params, 0.5)
        s1_multi, o1_multi, k1_multi, k2_multi = optimize(
            psf1,
            psf2,
            cen=7,
            problem_type="double",
            use_multimodal=True,
            n_components=1,
        )

        # s1 and o1 should be the same
        self.assertEqual(s1_single, s1_multi)
        self.assertEqual(o1_single, o1_multi)

        # Kernels should be similar in shape and normalization
        self.assertEqual(k1_single.shape, k1_multi.shape)
        self.assertEqual(k2_single.shape, k2_multi.shape)

    @patch("dfpsf.optimize.optimize_double")
    def test_different_psf_sizes(self, mock_optimize_double):
        """Test optimization with different sized PSFs"""
        mock_params = torch.tensor([1.0, 0.0, 0.1, 0.1, 0.5, 0.8, 45.0, 0.6, 0.9, 30.0])
        mock_optimize_double.return_value = (mock_params, 0.5)

        # Test with different sizes
        psf1 = np.random.randn(20, 20).astype(np.float64)
        psf2 = np.random.randn(15, 15).astype(np.float64)

        s1, o1, kernel1, kernel2 = optimize(
            psf1, psf2, cen=None, problem_type="double", use_multimodal=False
        )

        # Should handle different sizes without error
        self.assertIsNotNone(kernel1)
        self.assertIsNotNone(kernel2)

        # Kernels should have consistent shape
        self.assertEqual(kernel1.shape, kernel2.shape)


if __name__ == "__main__":
    unittest.main()
