import unittest
import torch
import numpy as np
from unittest.mock import Mock, patch
import os

from psf_matching.doubleKernel.matchingPSF import LangevinOptimizer

class TestLangevinOptimizer(unittest.TestCase):
    def setUp(self):
        # Create sample input data
        self.img_size = 15
        self.img1 = torch.randn(self.img_size, self.img_size)
        self.img2 = torch.randn(self.img_size, self.img_size)
        self.noise1 = 0.1
        self.noise2 = 0.1
        self.cen = 7

        # Initialize optimizer with test parameters
        self.optimizer = LangevinOptimizer(
            img1=self.img1,
            img2=self.img2,
            cen=self.cen,
            n_steps=100,  # Reduced for testing
            step_size=1e-3,
            temperature=1e-2,
            noise_scale=1e-2,
            verbose=False,
            use_multimodal=False,
        )


    def test_initialization(self):
        """Test if the optimizer initializes correctly with given parameters"""
        self.assertEqual(self.optimizer.cen, 7)
        self.assertEqual(self.optimizer.n_steps, 100)
        self.assertEqual(self.optimizer.step_size, 1e-3)
        self.assertEqual(self.optimizer.initial_temperature, 1e-2)
        self.assertTrue(torch.equal(self.optimizer.img1, self.img1))
        self.assertTrue(torch.equal(self.optimizer.img2, self.img2))

    def test_parameter_bounds(self):
        """Test if parameter bounds are set correctly"""
        bounds = self.optimizer.bounds
        self.assertTrue(0.01 <= bounds['s1'][0] and bounds['s1'][1] <= 10)
        self.assertTrue(-1 <= bounds['o1'][0] and bounds['o1'][1] <= 1)
        self.assertTrue(-2.5 <= bounds['dx1'][0] and bounds['dx1'][1] <= 2.5)

    def test_apply_bounds(self):
        """Test if parameter constraints are applied correctly"""
        # Create test parameters
        test_params = torch.tensor([
            0.5,  # s1
            0.0,  # o1
            1.0,  # dx1
            1.0,  # dy1
            0.5,  # sig_k1
            0.5,  # q1
            180.0,  # pa_k1
            0.5,  # sig_k2
            0.5,  # q2
            180.0  # pa_k2
        ])

        constrained_params = self.optimizer.apply_bounds(test_params)

        # Check if parameters are within bounds
        self.assertTrue(torch.all(constrained_params >= torch.tensor([-float('inf')])))
        self.assertTrue(torch.all(constrained_params <= torch.tensor([float('inf')])))

        # Check specific bounds for some parameters
        self.assertTrue(0.01 <= constrained_params[0] <= 10)  # s1
        self.assertTrue(-1 <= constrained_params[1] <= 1)  # o1
        #self.assertTrue(0 <= constrained_params[6] <= 360)  # pa_k1

    def test_temperature_annealing(self):
        """Test if temperature annealing behaves as expected"""
        # Test initial temperature
        temp_0 = self.optimizer.get_temperature(0)
        self.assertGreater(temp_0, self.optimizer.min_temperature)

        # Test temperature decay
        temp_later = self.optimizer.get_temperature(1000)
        self.assertLess(temp_later, temp_0)

        # Test minimum temperature bound
        temp_very_late = self.optimizer.get_temperature(10000)
        self.assertGreaterEqual(temp_very_late, self.optimizer.min_temperature)

    @patch('psf_matching.doubleKernel.matchingPSF.loss_function')
    @patch('psf_matching.doubleKernel.matchingPSF.fit_gaussian_to_psf')
    def test_optimize_basic_run(self, mock_fit_gaussian, mock_loss):
        """Test if optimization runs without errors"""

        # Provide enough mocked return values for all internal calls
        mock_fit_gaussian.side_effect = [
            (0.1, 0.1, 0.5, 0.8, 45.0),
            (0.2, 0.2, 0.6, 0.9, 30.0),
        ]

        # Create dummy parameter tensor with gradients enabled
        dummy_params = torch.ones(10, requires_grad=True)

        # Use a real Adam optimizer so backward() updates .grad
        real_optimizer = torch.optim.Adam([dummy_params], lr=1e-3)

        # Define a dummy loss function that depends on the dummy params
        def mock_loss_with_grad(*args, **kwargs):
            return (dummy_params ** 2).sum()

        mock_loss.side_effect = mock_loss_with_grad

        # Mock scheduler
        mock_scheduler = Mock()

        with patch('torch.optim.Adam', return_value=real_optimizer), \
                patch('torch.optim.lr_scheduler.CosineAnnealingLR', return_value=mock_scheduler), \
                patch.object(self.optimizer, 'initialize_parameters', return_value=dummy_params):
            self.optimizer.n_steps = 5
            params, loss = self.optimizer.optimize()

            # Check return values
            self.assertIsNotNone(params)
            self.assertIsNotNone(loss)
            self.assertIsInstance(loss, float)

            # Make sure gradient was computed
            assert dummy_params.grad is not None


    @patch('psf_matching.doubleKernel.matchingPSF.fit_gaussian_to_psf')  # Replace 'your_module' with actual module name
    def test_initialize_parameters(self, mock_fit_gaussian):
        """Test if parameters are initialized correctly"""
        # Mock the Gaussian fitting function to return known values
        mock_fit_gaussian.side_effect = [
            (0.1, 0.1, 0.5, 0.8, 45.0),  # First call (for PSF2)
            (0.2, 0.2, 0.6, 0.9, 30.0)  # Second call (for PSF1)
        ]

        params = self.optimizer.initialize_parameters()

        # Check if params has the correct shape and type
        self.assertEqual(len(params), 10)  # Number of parameters
        self.assertTrue(params.requires_grad)
        self.assertEqual(params.dtype, torch.float32)


class TestLangevinOptimizerMultiModal(unittest.TestCase):
    def setUp(self):
        # Create sample input data
        self.img_size = 15
        self.img1 = torch.randn(self.img_size, self.img_size)
        self.img2 = torch.randn(self.img_size, self.img_size)
        self.noise1 = 0.1
        self.noise2 = 0.1
        self.cen = 7

        # Initialize optimizer with test parameters
        self.optimizer = LangevinOptimizer(
            img1=self.img1,
            img2=self.img2,
            cen=self.cen,
            n_steps=100,  # Reduced for testing
            step_size=1e-3,
            temperature=1e-2,
            noise_scale=1e-2,
            verbose=False,
            use_multimodal=True,
        )


    def test_initialization(self):
        """Test if the optimizer initializes correctly with given parameters"""
        self.assertEqual(self.optimizer.cen, 7)
        self.assertEqual(self.optimizer.n_steps, 100)
        self.assertEqual(self.optimizer.step_size, 1e-3)
        self.assertEqual(self.optimizer.initial_temperature, 1e-2)
        self.assertTrue(torch.equal(self.optimizer.img1, self.img1))
        self.assertTrue(torch.equal(self.optimizer.img2, self.img2))

    def test_parameter_bounds(self):
        """Test if parameter bounds are set correctly"""
        bounds = self.optimizer.bounds
        print(bounds)
        self.assertTrue(0.01 <= bounds['s1'][0] and bounds['s1'][1] <= 10)
        self.assertTrue(-1 <= bounds['o1'][0] and bounds['o1'][1] <= 1)
        self.assertTrue(-2.5 <= bounds['dx1_0'][0] and bounds['dx1_0'][1] <= 2.5)

    def test_apply_bounds(self):
        """Test if parameter constraints are applied correctly"""
        # Create test parameters
        test_params = torch.tensor([
            0.5,  # s1
            0.0,  # o1
            1.0,  # dx1
            1.0,  # dy1
            0.5,  # sig_k1
            0.5,  # q1
            180.0,  # pa_k1
            0.5,  # sig_k2
            0.5,  # q2
            180.0 , # pa_k2
            1.0,  # dx1
            1.0,  # dy1
            0.5,  # sig_k1
            0.5,  # q1
            180.0,  # pa_k1
            0.5,  # sig_k2
            0.5,  # q2
            180.0,  # pa_k2
            1.0,
            1.0,
            0.0,
            0.0,
            1.0,1.0, 1.0, 1.0
        ])

        print(len(test_params))
        constrained_params = self.optimizer.apply_bounds(test_params)

        # Check if parameters are within bounds
        self.assertTrue(torch.all(constrained_params >= torch.tensor([-float('inf')])))
        self.assertTrue(torch.all(constrained_params <= torch.tensor([float('inf')])))

        # Check specific bounds for some parameters
        self.assertTrue(0.01 <= constrained_params[0] <= 10)  # s1
        self.assertTrue(-1 <= constrained_params[1] <= 1)  # o1
        #self.assertTrue(0 <= constrained_params[6] <= 360)  # pa_k1

    def test_temperature_annealing(self):
        """Test if temperature annealing behaves as expected"""
        # Test initial temperature
        temp_0 = self.optimizer.get_temperature(0)
        self.assertGreater(temp_0, self.optimizer.min_temperature)

        # Test temperature decay
        temp_later = self.optimizer.get_temperature(1000)
        self.assertLess(temp_later, temp_0)

        # Test minimum temperature bound
        temp_very_late = self.optimizer.get_temperature(10000)
        self.assertGreaterEqual(temp_very_late, self.optimizer.min_temperature)

    @patch('psf_matching.doubleKernel.matchingPSF.loss_function')
    @patch('psf_matching.doubleKernel.matchingPSF.fit_multimodal_gaussian_to_psf')
    def test_optimize_basic_run(self, mock_fit_gaussian, mock_loss):
        """Test if optimization runs without errors"""

        # Provide enough mocked return values for all internal calls
        mock_fit_gaussian.side_effect = [
            (0.1, 0.1, 0.5, 0.8, 45.0),
            (0.2, 0.2, 0.6, 0.9, 30.0),
            (0.1, 0.1, 0.5, 0.8, 45.0),
            (0.2, 0.2, 0.6, 0.9, 30.0),
        ]

        # Create dummy parameter tensor with gradients enabled
        dummy_params = torch.ones(26, requires_grad=True)

        # Use a real Adam optimizer so backward() updates .grad
        real_optimizer = torch.optim.Adam([dummy_params], lr=1e-3)

        # Define a dummy loss function that depends on the dummy params
        def mock_loss_with_grad(*args, **kwargs):
            return (dummy_params ** 2).sum()

        mock_loss.side_effect = mock_loss_with_grad

        # Mock scheduler
        mock_scheduler = Mock()

        with patch('torch.optim.Adam', return_value=real_optimizer), \
                patch('torch.optim.lr_scheduler.CosineAnnealingLR', return_value=mock_scheduler), \
                patch.object(self.optimizer, 'initialize_parameters', return_value=dummy_params):
            self.optimizer.n_steps = 5
            params, loss = self.optimizer.optimize()

            # Check return values
            self.assertIsNotNone(params)
            self.assertIsNotNone(loss)
            self.assertIsInstance(loss, float)

            # Make sure gradient was computed
            assert dummy_params.grad is not None


    @patch('psf_matching.doubleKernel.matchingPSF.fit_gaussian_to_psf')  # Replace 'your_module' with actual module name
    def test_initialize_parameters(self, mock_fit_gaussian):
        """Test if parameters are initialized correctly"""
        # Mock the Gaussian fitting function to return known values
        mock_fit_gaussian.side_effect = [
            (0.1, 0.1, 0.5, 0.8, 45.0),  # First call (for PSF2)
            (0.2, 0.2, 0.6, 0.9, 30.0),  # Second call (for PSF1)
        ]

        params = self.optimizer.initialize_parameters()

        # Check if params has the correct shape and type
        self.assertEqual(len(params), 26)  # Number of parameters
        self.assertTrue(params.requires_grad)
        self.assertEqual(params.dtype, torch.float32)

if __name__ == '__main__':
    unittest.main()