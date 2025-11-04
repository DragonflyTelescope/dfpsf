"""
Integration tests based on toy problem notebooks for single kernel PSF matching.

These tests verify that the single kernel optimization works correctly on
known test cases derived from the demo/singleKernel/ notebooks.
"""

import unittest
import numpy as np
import torch
from dfpsf.utils import twodgauss_np, twodgauss, convolve
from dfpsf.singleKernel.matchingPSF_single import optimize_psf_langevin


class TestSingleKernelToy1(unittest.TestCase):
    """
    Single Kernel Toy Problem 1: Both PSFs are identical simple circles.

    Expected behavior:
    - Kernel should be a delta function (very narrow)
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

    def test_identical_psfs_single_kernel(self):
        """Test that identical PSFs produce a delta-like kernel"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # For identical PSFs, scaling should be close to 1
        self.assertAlmostEqual(s1.item(), 1.0, delta=0.2)

        # Offset should be close to 0
        self.assertAlmostEqual(o1.item(), 0.0, delta=0.1)

        # Kernel should be very narrow (close to delta function)
        self.assertLess(sig.item(), 0.5)

        # Position offset should be minimal
        self.assertLess(abs(dx.item()), 0.5)
        self.assertLess(abs(dy.item()), 0.5)

    def test_single_kernel_reconstruction(self):
        """Test reconstruction quality with single kernel"""
        best_params, _ = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # Generate kernel
        kernel = twodgauss(dx, dy, sig, q, pa, cen=self.size, device=self.device)

        # Reconstruct PSF
        reconstructed = s1 * convolve(self.psf1, kernel) + o1

        # Check reconstruction quality
        mse = torch.mean((reconstructed - self.psf2) ** 2).item()
        self.assertLess(mse, 0.01)


class TestSingleKernelToy2(unittest.TestCase):
    """
    Single Kernel Toy Problem 2: One PSF is wider than the other.

    Expected behavior:
    - Kernel should capture the width difference
    - Good reconstruction of target PSF
    """

    def setUp(self):
        """Set up PSFs with different widths"""
        self.size = 7
        # Narrow PSF
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 0.8, 1, 0, cen=self.size), dtype=torch.float32
        )
        # Wider PSF
        self.psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.3, 1, 0, cen=self.size), dtype=torch.float32
        )
        self.device = "cpu"

    def test_width_difference_recovery(self):
        """Test that kernel captures width difference"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # Kernel should be wider to account for PSF width difference
        self.assertGreater(sig.item(), 0.3)

        # Loss should be low
        self.assertLess(loss, 0.1)

    def test_width_difference_reconstruction(self):
        """Test accurate reconstruction with width difference"""
        best_params, _ = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        kernel = twodgauss(dx, dy, sig, q, pa, cen=self.size, device=self.device)
        reconstructed = s1 * convolve(self.psf1, kernel) + o1

        # High correlation with target
        correlation = torch.corrcoef(
            torch.stack([reconstructed.flatten(), self.psf2.flatten()])
        )[0, 1]
        self.assertGreater(correlation.item(), 0.95)


class TestSingleKernelToy3(unittest.TestCase):
    """
    Single Kernel Toy Problem 3: Elliptical PSF difference.

    Expected behavior:
    - Should recover elliptical kernel parameters
    - q parameter should indicate ellipticity
    """

    def setUp(self):
        """Set up circular and elliptical PSFs"""
        self.size = 7
        # Circular PSF
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 1.0, 0, cen=self.size), dtype=torch.float32
        )

        # Create true elliptic kernel
        self.true_kernel = torch.tensor(
            twodgauss_np(0, 0, 0.6, 0.7, 45, cen=self.size), dtype=torch.float32
        )

        # Convolved PSF (elliptical)
        self.psf2 = convolve(self.psf1, self.true_kernel)
        self.device = "cpu"

    def test_ellipticity_recovery(self):
        """Test that elliptical kernel parameters are recovered"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # Should detect ellipticity (q < 1 for ellipse)
        self.assertLess(q.item(), 0.95)

        # Position angle should be reasonable
        self.assertTrue(0 <= pa.item() <= 360)

        # Loss should be reasonable
        self.assertLess(loss, 0.15)

    def test_elliptical_reconstruction_quality(self):
        """Test reconstruction quality with elliptical kernel"""
        best_params, _ = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        kernel = twodgauss(dx, dy, sig, q, pa, cen=self.size, device=self.device)
        reconstructed = s1 * convolve(self.psf1, kernel) + o1

        # Should closely match target
        mse = torch.mean((reconstructed - self.psf2) ** 2).item()
        self.assertLess(mse, 0.05)


class TestSingleKernelWithOffset(unittest.TestCase):
    """
    Test single kernel matching with spatial offset.
    """

    def setUp(self):
        """Set up PSFs with spatial offset"""
        self.size = 7
        # Centered PSF
        self.psf1 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 1.0, 0, cen=self.size), dtype=torch.float32
        )
        # Slightly offset PSF
        self.psf2 = torch.tensor(
            twodgauss_np(0.3, 0.2, 1.0, 1.0, 0, cen=self.size), dtype=torch.float32
        )
        self.device = "cpu"

    def test_spatial_offset_recovery(self):
        """Test that spatial offset is recovered"""
        best_params, loss = optimize_psf_langevin(
            self.psf1, self.psf2, cen=self.size, n_steps=2000, device=self.device
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # Should recover the offset
        # Note: exact values may differ due to convolution effects
        self.assertTrue(abs(dx.item()) > 0.1 or abs(dy.item()) > 0.1)

        # Loss should be reasonable
        self.assertLess(loss, 0.15)


class TestSingleKernelRobustness(unittest.TestCase):
    """
    Test robustness of single kernel optimization.
    """

    def test_convergence_with_different_initializations(self):
        """Test that optimization converges from different starting points"""
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=7), dtype=torch.float32)
        psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.2, 0.9, 30, cen=7), dtype=torch.float32
        )

        # Run multiple times (seeds provide different initializations)
        losses = []
        for seed in [42, 123, 456]:
            torch.manual_seed(seed)
            _, loss = optimize_psf_langevin(
                psf1, psf2, cen=7, n_steps=2000, device="cpu"
            )
            losses.append(loss)

        # All runs should achieve reasonable loss
        for loss in losses:
            self.assertLess(loss, 0.3)

    def test_with_noisy_psfs(self):
        """Test optimization with noisy PSFs"""
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=7), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 1.1, 1.0, 0, cen=7), dtype=torch.float32)

        # Add noise
        noise_level = 0.02
        torch.manual_seed(42)
        psf1_noisy = psf1 + torch.randn_like(psf1) * noise_level
        psf2_noisy = psf2 + torch.randn_like(psf2) * noise_level

        # Should still converge
        best_params, loss = optimize_psf_langevin(
            psf1_noisy, psf2_noisy, cen=7, n_steps=2000, device="cpu"
        )

        # Loss will be higher due to noise
        self.assertLess(loss, 0.5)
        self.assertIsNotNone(best_params)

    def test_parameter_bounds_enforcement(self):
        """Test that parameters stay within reasonable bounds"""
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=7), dtype=torch.float32)
        psf2 = torch.tensor(
            twodgauss_np(0.5, 0.3, 1.3, 0.8, 60, cen=7), dtype=torch.float32
        )

        best_params, _ = optimize_psf_langevin(
            psf1, psf2, cen=7, n_steps=2000, device="cpu"
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # Check parameter bounds
        self.assertGreater(s1.item(), 0.01)
        self.assertLess(s1.item(), 10.0)
        self.assertGreater(sig.item(), 0.01)
        self.assertLess(sig.item(), 2.0)
        self.assertGreater(q.item(), 0.01)
        self.assertLessEqual(q.item(), 1.0)
        self.assertGreaterEqual(pa.item(), 0.0)
        self.assertLess(pa.item(), 360.0)


class TestSingleKernelEdgeCases(unittest.TestCase):
    """
    Test edge cases and boundary conditions.
    """

    def test_zero_psf_difference(self):
        """Test with absolutely identical PSFs"""
        psf = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=7), dtype=torch.float32)

        best_params, loss = optimize_psf_langevin(
            psf, psf.clone(), cen=7, n_steps=1000, device="cpu"
        )

        s1, o1, dx, dy, sig, q, pa = best_params

        # Should find near-delta kernel
        self.assertAlmostEqual(s1.item(), 1.0, delta=0.2)
        self.assertAlmostEqual(o1.item(), 0.0, delta=0.1)
        self.assertLess(sig.item(), 0.5)
        self.assertLess(loss, 0.05)

    def test_auto_center_calculation(self):
        """Test automatic center calculation when cen=None"""
        psf1 = torch.tensor(
            twodgauss_np(0, 0, 1.0, 1.0, 0, cen=10), dtype=torch.float32
        )
        psf2 = torch.tensor(
            twodgauss_np(0, 0, 1.1, 1.0, 0, cen=10), dtype=torch.float32
        )

        # Should auto-calculate center
        best_params, loss = optimize_psf_langevin(
            psf1, psf2, cen=None, n_steps=1000, device="cpu"
        )

        # Should complete successfully
        self.assertIsNotNone(best_params)
        self.assertLess(loss, 1.0)


if __name__ == "__main__":
    unittest.main()
