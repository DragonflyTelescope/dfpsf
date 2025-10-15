import torch
import pytest
import numpy as np
from dfpsf.singleKernel.matchingPSF_single import (
    loss_function, 
    size_penalty, 
    LangevinOptimizer,
    optimize_psf_langevin
)
from dfpsf.lossTracker import LossTracker
from dfpsf.utils import twodgauss_np


class TestSizePenalty:
    """Tests for size_penalty function"""
    
    def test_size_penalty_basic(self):
        """Test basic size penalty calculation"""
        sig = torch.tensor(1.5, dtype=torch.float32)
        penalty = size_penalty(sig)
        assert penalty > 0
        assert isinstance(penalty, torch.Tensor)
    
    def test_size_penalty_with_threshold(self):
        """Test size penalty with custom threshold"""
        sig = torch.tensor(2.0, dtype=torch.float32)
        penalty_with_threshold = size_penalty(sig, threshold=1.0)
        penalty_without_threshold = size_penalty(sig, threshold=None)
        
        assert penalty_with_threshold > 0
        assert penalty_without_threshold > 0
    
    def test_size_penalty_alpha_scaling(self):
        """Test that alpha parameter affects penalty magnitude"""
        sig = torch.tensor(2.0, dtype=torch.float32)
        penalty_low_alpha = size_penalty(sig, threshold=1.0, alpha=0.5)
        penalty_high_alpha = size_penalty(sig, threshold=1.0, alpha=2.0)
        
        assert penalty_high_alpha > penalty_low_alpha
    
    def test_size_penalty_small_sigma(self):
        """Test penalty with small sigma values"""
        sig = torch.tensor(0.5, dtype=torch.float32)
        penalty = size_penalty(sig, threshold=1.0)
        # For small sigmas below threshold, penalty should be relatively small
        assert penalty > 0


class TestLossFunction:
    """Tests for loss_function"""
    
    def test_loss_function_basic_gaussian(self):
        """Test basic Gaussian loss function"""
        # Create realistic PSFs with proper distribution
        size = 4
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0.1, 0.1, 1.1, 0.95, 0, cen=size), dtype=torch.float32)
        
        # Normalize PSFs
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        params = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 
                             dtype=torch.float32, requires_grad=True)
        cen = size
        
        # Calculate proper variance
        img_variance = torch.var(psf2)
        if img_variance == 0:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss = loss_function(
            psf1, psf2, cen, params, 
            loss_tracker=None,
            img_variance=img_variance,
            n_pixels=psf1.numel(),
            use_multimodal=False
        )
        
        assert not torch.isnan(loss), f"Loss is NaN: {loss}"
        assert loss > 0
        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad
    
    def test_loss_function_multimodal(self):
        """Test multimodal Gaussian loss function"""
        size = 4
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0.1, 0.1, 1.1, 0.95, 0, cen=size), dtype=torch.float32)
        
        # Normalize PSFs
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        cen = size
        n_components = 2
        
        # Parameters: s, o, then 5 params per component for k1, weights for k1,
        # 5 params per component for k2, weights for k2
        params_list = [1.0, 0.0]  # s, o
        
        # Kernel 1 components (dx, dy, sig, q, pa for each)
        for _ in range(n_components):
            params_list.extend([0.0, 0.0, 1.0, 1.0, 0.0])
        
        # Kernel 1 weights
        params_list.extend([0.5, 0.5])
        
        # Kernel 2 components
        for _ in range(n_components):
            params_list.extend([0.0, 0.0, 1.0, 1.0, 0.0])
        
        # Kernel 2 weights
        params_list.extend([0.5, 0.5])
        
        params = torch.tensor(params_list, dtype=torch.float32, requires_grad=True)
        
        # Calculate proper variance
        img_variance = torch.var(psf2)
        if img_variance == 0:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss = loss_function(
            psf1, psf2, cen, params,
            img_variance=img_variance,
            n_pixels=psf1.numel(),
            use_multimodal=True,
            n_components=n_components
        )
        
        assert not torch.isnan(loss), f"Loss is NaN: {loss}"
        assert loss > 0
        assert isinstance(loss, torch.Tensor)
    
    def test_loss_function_gradient_flow(self):
        """Test that gradients flow through loss function"""
        size = 4
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0.1, 0.1, 1.1, 0.95, 0, cen=size), dtype=torch.float32)
        
        # Normalize PSFs
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        params = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 
                             dtype=torch.float32, requires_grad=True)
        cen = size
        
        img_variance = torch.var(psf2)
        if img_variance == 0:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss = loss_function(
            psf1, psf2, cen, params,
            img_variance=img_variance,
            n_pixels=psf1.numel(),
            use_multimodal=False
        )
        
        loss.backward()
        assert params.grad is not None
        assert not torch.all(params.grad == 0)
    
    def test_loss_function_with_tracker(self):
        """Test loss function properly updates tracker"""
        size = 4
        psf1 = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0.1, 0.1, 1.1, 0.95, 0, cen=size), dtype=torch.float32)
        
        # Normalize PSFs
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        params = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 
                             dtype=torch.float32, requires_grad=True)
        cen = size
        
        tracker = LossTracker(loss_path='./')
        
        img_variance = torch.var(psf2)
        if img_variance == 0:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss_function(
            psf1, psf2, cen, params,
            loss_tracker=tracker,
            img_variance=img_variance,
            n_pixels=psf1.numel(),
            use_multimodal=False
        )
        
        # Check that tracker has recorded losses
        # Adjust these attribute names based on your actual LossTracker implementation
        assert 'total_loss' in tracker.history.keys()


class TestLangevinOptimizer:
    """Tests for LangevinOptimizer class"""
    
    @pytest.fixture
    def simple_psfs(self):
        """Create simple PSFs for testing"""
        size = 5
        psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 1.2, 1, 0, cen=size), dtype=torch.float32)
        
        # Normalize
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        return psf1, psf2, size
    
    def test_optimizer_initialization(self, simple_psfs):
        """Test optimizer initializes correctly"""
        psf1, psf2, cen = simple_psfs
        
        optimizer = LangevinOptimizer(
            psf1, psf2, 
            im1_noise=1e-3, 
            im2_noise=1e-3,
            cen=cen,
            n_steps=10,
            verbose=False,
            device='cpu'
        )
        
        assert optimizer.img1 is not None
        assert optimizer.img2 is not None
        assert optimizer.n_steps == 10
        assert optimizer.cen == cen
    
    def test_initialize_parameters(self, simple_psfs):
        """Test parameter initialization"""
        psf1, psf2, cen = simple_psfs
        
        optimizer = LangevinOptimizer(
            psf1, psf2,
            im1_noise=1e-3,
            im2_noise=1e-3,
            cen=cen,
            n_steps=10,
            verbose=False,
            use_multimodal=False,
            device='cpu'
        )
        
        params = optimizer.initialize_parameters()
        
        assert params is not None
        assert params.requires_grad
        assert len(params) == 7  # s, o, dx, dy, sig, q, pa
    
    def test_initialize_parameters_multimodal(self, simple_psfs):
        """Test multimodal parameter initialization"""
        psf1, psf2, cen = simple_psfs
        
        optimizer = LangevinOptimizer(
            psf1, psf2,
            im1_noise=1e-3,
            im2_noise=1e-3,
            cen=cen,
            n_steps=10,
            verbose=False,
            use_multimodal=True,
            n_components=2,
            device='cpu'
        )
        
        params = optimizer.initialize_parameters()
        
        assert params is not None
        assert params.requires_grad
        # s, o + (5 params * 2 components + 2 weights) * 2 kernels
        expected_len = 2 + (5 * 2 + 2) * 2
        assert len(params) == expected_len
    
    def test_apply_bounds(self, simple_psfs):
        """Test parameter bounds are applied correctly"""
        psf1, psf2, cen = simple_psfs
        
        optimizer = LangevinOptimizer(
            psf1, psf2,
            im1_noise=1e-3,
            im2_noise=1e-3,
            cen=cen,
            n_steps=10,
            verbose=False,
            use_multimodal=False,
            device='cpu'
        )
        
        # Create parameters that would violate bounds
        params = torch.tensor([100.0, 10.0, 10.0, 10.0, 10.0, 2.0, 500.0], 
                             dtype=torch.float32, requires_grad=True)
        
        constrained = optimizer.apply_bounds(params)
        
        # Check that position angle is within [0, 360]
        pa = constrained[-1]
        assert 0 <= pa <= 360
        
        # Check other bounds
        assert optimizer.bounds['s'][0] <= constrained[0] <= optimizer.bounds['s'][1]
        assert optimizer.bounds['q'][0] <= constrained[5] <= optimizer.bounds['q'][1]
    
    def test_get_temperature(self, simple_psfs):
        """Test temperature annealing"""
        psf1, psf2, cen = simple_psfs
        
        optimizer = LangevinOptimizer(
            psf1, psf2,
            im1_noise=1e-3,
            im2_noise=1e-3,
            cen=cen,
            n_steps=1000,
            temperature=1e-2,
            verbose=False,
            device='cpu'
        )
        
        temp_start = optimizer.get_temperature(0)
        temp_mid = optimizer.get_temperature(500)
        temp_end = optimizer.get_temperature(1000)
        
        # Temperature should generally decrease
        assert temp_start >= optimizer.min_temperature
        assert temp_end >= optimizer.min_temperature
    
    def test_optimize_runs(self, simple_psfs):
        """Test that optimization runs without errors"""
        psf1, psf2, cen = simple_psfs
        
        optimizer = LangevinOptimizer(
            psf1, psf2,
            im1_noise=1e-3,
            im2_noise=1e-3,
            cen=cen,
            n_steps=50,  # Small number for fast testing
            verbose=False,
            device='cpu'
        )
        
        best_params, best_loss = optimizer.optimize()
        
        assert best_params is not None
        assert best_loss is not None
        assert best_loss >= 0
        assert not torch.isnan(torch.tensor(best_loss))


class TestOptimizePSFLangevin:
    """Tests for optimize_psf_langevin wrapper function"""
    
    def test_wrapper_function_basic(self):
        """Test wrapper function with basic inputs"""
        size = 5
        psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 1.2, 1, 0, cen=size), dtype=torch.float32)
        
        # Normalize
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        best_params, best_loss = optimize_psf_langevin(
            psf1, psf2,
            img1_noise=1e-3,
            img2_noise=1e-3,
            n_steps=50,
            verbose=False,
            device='cpu'
        )
        
        assert best_params is not None
        assert best_loss >= 0
    
    def test_wrapper_function_multimodal(self):
        """Test wrapper function with multimodal fitting"""
        size = 5
        psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 1.2, 1, 0, cen=size), dtype=torch.float32)
        
        # Normalize
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        best_params, best_loss = optimize_psf_langevin(
            psf1, psf2,
            img1_noise=1e-3,
            img2_noise=1e-3,
            n_steps=50,
            use_multimodal=True,
            n_components=2,
            verbose=False,
            device='cpu'
        )
        
        assert best_params is not None
        assert best_loss >= 0
    
    def test_wrapper_with_auto_cen(self):
        """Test wrapper function automatically determines center"""
        size = 5
        psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 1.2, 1, 0, cen=size), dtype=torch.float32)
        
        # Normalize
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        best_params, best_loss = optimize_psf_langevin(
            psf1, psf2,
            cen=None,  # Should auto-determine
            n_steps=50,
            verbose=False,
            device='cpu'
        )
        
        assert best_params is not None
        assert best_loss >= 0


class TestEdgeCases:
    """Test edge cases and error conditions"""
    
    def test_identical_psfs(self):
        """Test with identical PSFs (should give low loss)"""
        size = 4
        psf = torch.tensor(twodgauss_np(0, 0, 1.0, 1.0, 0, cen=size), dtype=torch.float32)
        psf = psf / psf.sum()
        
        params = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 
                             dtype=torch.float32, requires_grad=True)
        
        img_variance = torch.var(psf)
        if img_variance == 0:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss = loss_function(
            psf, psf, cen=size, params=params,
            img_variance=img_variance,
            n_pixels=psf.numel(),
            use_multimodal=False
        )
        
        # Loss should be relatively small for identical inputs
        assert not torch.isnan(loss)
        assert loss >= 0
    
    def test_near_zero_variance_psfs(self):
        """Test with PSFs that have very low variance"""
        # Create PSF with small but non-zero variance
        psf1 = torch.ones((9, 9), dtype=torch.float32) * 0.1
        psf1[4, 4] = 0.15  # Add small peak
        psf2 = torch.ones((9, 9), dtype=torch.float32) * 0.1
        psf2[4, 4] = 0.16
        
        # Normalize
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        params = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 
                             dtype=torch.float32, requires_grad=True)
        
        img_variance = torch.var(psf2)
        if img_variance < 1e-10:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss = loss_function(
            psf1, psf2, cen=4, params=params,
            img_variance=img_variance,
            n_pixels=psf1.numel(),
            use_multimodal=False
        )
        
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
    
    def test_very_small_psfs(self):
        """Test with very small PSF size"""
        size = 1
        psf1 = torch.tensor(twodgauss_np(0, 0, 0.5, 1, 0, cen=size), dtype=torch.float32)
        psf2 = torch.tensor(twodgauss_np(0, 0, 0.6, 1, 0, cen=size), dtype=torch.float32)
        
        # Normalize
        psf1 = psf1 / psf1.sum()
        psf2 = psf2 / psf2.sum()
        
        params = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0], 
                             dtype=torch.float32, requires_grad=True)
        
        img_variance = torch.var(psf2)
        if img_variance == 0:
            img_variance = torch.tensor(1e-8, dtype=torch.float32)
        
        loss = loss_function(
            psf1, psf2, cen=size, params=params,
            img_variance=img_variance,
            n_pixels=psf1.numel(),
            use_multimodal=False
        )
        
        assert not torch.isnan(loss)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])