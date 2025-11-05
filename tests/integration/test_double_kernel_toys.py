"""
Integration tests based on toy problem notebooks for double kernel PSF matching.

These tests verify that the double kernel optimization works correctly on
known test cases derived from the demo/doubleKernel/ notebooks.
"""

import unittest
import numpy as np
import torch
from dfpsf.utils import twodgauss_np, twodgauss, convolve
from dfpsf.doubleKernel.matchingPSF import optimize_psf_langevin


class TestDoubleKernelToy1(unittest.TestCase):
    """
    Toy Problem 1: Both PSFs are identical simple circles.

    Expected behavior:
    - Kernels should be nearly delta functions (very narrow)
    - s1 should be close to 1.0
    - o1 should be close to 0.0
    """

    def setUp(self):
        """Set up identical circular PSFs"""
        self.size = 7
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 1, 1, 0, cen=self.size), dtype=torch.float32
        )
        self.psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 1, 0, cen=self.size), dtype=torch.float32
        )
        self.device = "cpu"

    def test_identical_psfs_optimization(self):
        """Test that identical PSFs produce expected kernel parameters"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
            best_params
        )

        # For identical PSFs, scaling should be close to 1
        self.assertAlmostEqual(s1.item(), 1.0, delta=0.2)

        # Offset should be close to 0
        self.assertAlmostEqual(o1.item(), 0.0, delta=0.1)

        # Kernels should be very narrow (close to delta functions)
        self.assertLess(sig1_mc.item(), 0.5)
        self.assertLess(sig2_mc.item(), 0.5)

    def test_identical_psfs_reconstruction(self):
        """Test that convolution reconstructs the target PSF"""
        best_params, _ = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
            best_params
        )

        # Generate kernels
        kernel1 = twodgauss(
            dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, cen=self.size, device=self.device
        )
        kernel2 = twodgauss(
            torch.tensor(0),
            torch.tensor(0),
            sig2_mc,
            q2_mc,
            pa2_mc,
            cen=self.size,
            device=self.device,
        )

        # Reconstruct PSFs
        best_fit1 = s1 * convolve(self.psf1, kernel1) + o1
        best_fit2 = convolve(self.psf2, kernel2)

        # Check reconstruction quality
        mse1 = torch.mean((best_fit1 - self.psf2) ** 2).item()
        mse2 = torch.mean((best_fit2 - self.psf1) ** 2).item()

        # MSE should be small for good reconstruction
        self.assertLess(mse1, 0.01)
        self.assertLess(mse2, 0.01)

    def test_loss_convergence(self):
        """Test that optimization loss decreases during optimization"""
        _, final_loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        # Final loss should be reasonably small for identical PSFs
        self.assertLess(final_loss, 0.1)


class TestDoubleKernelToy2(unittest.TestCase):
    """
    Toy Problem 2: One PSF is a circle, the other is a puffier version.

    Expected behavior:
    - One kernel should be wider (representing the additional blur)
    - The other kernel should be close to a delta function
    """

    def setUp(self):
        """Set up PSFs where one is puffier than the other"""
        self.size = 7
        # PSF1: narrow circle
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 0.8, 1, 0, cen=self.size), dtype=torch.float32
        )
        # PSF2: wider circle (puffier)
        self.psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.2, 1, 0, cen=self.size), dtype=torch.float32
        )
        self.device = "cpu"

    def test_puffy_psf_optimization(self):
        """Test optimization with different PSF widths"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
            best_params
        )

        # One of the kernels should be wider to account for the difference
        kernel_sigs = [sig1_mc.item(), sig2_mc.item()]
        max_sig = max(kernel_sigs)

        # At least one kernel should be wider than a delta function
        self.assertGreater(max_sig, 0.2)

        # Loss should converge
        self.assertLess(loss, 0.2)

    def test_puffy_psf_reconstruction_quality(self):
        """Test that we can reconstruct the puffier PSF accurately"""
        best_params, _ = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
            best_params
        )

        kernel1 = twodgauss(
            dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, cen=self.size, device=self.device
        )

        # Reconstruct PSF2 from PSF1
        reconstructed = s1 * convolve(self.psf1, kernel1) + o1

        # Should closely match PSF2
        mse = torch.mean((reconstructed - self.psf2) ** 2).item()
        self.assertLess(mse, 0.05)


class TestDoubleKernelToy3(unittest.TestCase):
    """
    Toy Problem 3: One PSF is convolved with an elliptic kernel.

    Expected behavior:
    - Should recover the elliptic kernel parameters
    - Reconstruction should be accurate
    """

    def setUp(self):
        """Set up PSF with elliptic convolution"""
        self.size = 7
        # PSF1: circular
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 1.0, 0, cen=self.size), dtype=torch.float32
        )

        # Create elliptic kernel
        self.true_kernel = torch.tensor(
            twodgauss_np(0, 0, 0.5, 0.6, 45, cen=self.size), dtype=torch.float32
        )

        # PSF2: PSF1 convolved with elliptic kernel
        self.psf2 = convolve(self.psf1, self.true_kernel)
        self.device = "cpu"

    def test_elliptic_kernel_recovery(self):
        """Test that we can recover elliptic kernel parameters"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
            best_params
        )

        # One kernel should be elliptical (q < 1)
        kernel_qs = [q1_mc.item(), q2_mc.item()]
        min_q = min(kernel_qs)

        # Should detect ellipticity
        self.assertLess(min_q, 0.95)

        # Loss should be reasonable
        self.assertLess(loss, 0.2)

    def test_elliptic_reconstruction(self):
        """Test reconstruction quality with elliptic kernel"""
        best_params, _ = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=3000, verbose=False, seed=42
        )

        s1, o1, dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, sig2_mc, q2_mc, pa2_mc = (
            best_params
        )

        kernel1 = twodgauss(
            dx_mc, dy_mc, sig1_mc, q1_mc, pa1_mc, cen=self.size, device=self.device
        )

        reconstructed = s1 * convolve(self.psf1, kernel1) + o1

        # Reconstruction should be accurate
        correlation = torch.corrcoef(
            torch.stack([reconstructed.flatten(), self.psf2.flatten()])
        )[0, 1]
        self.assertGreater(correlation.item(), 0.95)


class TestDoubleKernelMultimodal(unittest.TestCase):
    """
    Test multimodal Gaussian fitting capability.

    This tests the use_multimodal=True functionality with multiple components.
    """

    def setUp(self):
        """Set up test PSFs"""
        self.size = 7
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 1.0, 0, cen=self.size), dtype=torch.float32
        )
        self.psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 0.8, 30, cen=self.size), dtype=torch.float32
        )
        self.device = "cpu"

    def test_multimodal_optimization(self):
        """Test optimization with multimodal Gaussians"""
        best_params, loss = optimize_psf_langevin(
            self.psf1,
            self.psf2,
            cen=self.size,
            n_steps=2000,
            use_multimodal=True,
            n_components=2,
            verbose=False,
            seed=42,
        )

        # Check that we got the right number of parameters
        # s1, o1, then (dx, dy, sig, q, pa) * n_components for each kernel, then weights
        n_components = 2
        expected_length = 2 + (5 * n_components + n_components) * 2
        self.assertEqual(len(best_params), expected_length)

        # Loss should converge
        self.assertLess(loss, 0.3)

    def test_multimodal_single_component_matches_single(self):
        """Test that multimodal with 1 component gives similar results to single Gaussian"""
        # Single Gaussian fit
        params_single, loss_single = optimize_psf_langevin(
            self.psf1,
            self.psf2,
            cen=self.size,
            n_steps=2000,
            use_multimodal=False,
            verbose=False,
            seed=42,
        )

        # Multimodal with 1 component
        params_multi, loss_multi = optimize_psf_langevin(
            self.psf1,
            self.psf2,
            cen=self.size,
            n_steps=2000,
            use_multimodal=True,
            n_components=1,
            verbose=False,
            seed=42,
        )

        # Losses should be comparable
        self.assertAlmostEqual(loss_single, loss_multi, delta=0.1)


class TestDoubleKernelRobustness(unittest.TestCase):
    """
    Test robustness of optimization to various conditions.
    """

    def test_reproducibility_with_seed(self):
        """Test that results are reproducible with same seed"""
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=7), dtype=torch.float32)
        psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.2, 0.9, 20, cen=7), dtype=torch.float32
        )

        # Run twice with same seed
        params1, loss1 = optimize_psf_langevin(
            psf1, psf2, cen=7, n_steps=1000, verbose=False, seed=123
        )
        params2, loss2 = optimize_psf_langevin(
            psf1, psf2, cen=7, n_steps=1000, verbose=False, seed=123
        )

        # Results should be identical
        torch.testing.assert_close(params1, params2)
        self.assertEqual(loss1, loss2)

    def test_with_noise(self):
        """Test optimization with noisy PSFs"""
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=7), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 1.2, 1.0, 0, cen=7), dtype=torch.float32)

        # Add noise
        noise_level = 0.01
        torch.manual_seed(42)  # Set seed for reproducible noise
        psf1_noisy = psf1 + torch.randn_like(psf1) * noise_level
        psf2_noisy = psf2 + torch.randn_like(psf2) * noise_level

        # Should still converge
        best_params, loss = optimize_psf_langevin(
            psf1_noisy, psf2_noisy, cen=7, n_steps=3000, verbose=False, seed=42
        )

        # Loss will be higher due to noise, but should still be reasonable
        # Relaxed threshold to account for noise variability
        self.assertLess(loss, 1.0)


if __name__ == "__main__":
    unittest.main()
