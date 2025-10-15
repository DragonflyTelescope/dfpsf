import torch
import pytest
from dfpsf.loss import total_variation, l2_norm_penalty, size_penalty, loss_function
from dfpsf.lossTracker import LossTracker

def test_total_variation_zero_kernel():
    kernel = torch.zeros((5, 5))
    tv = total_variation(kernel)
    assert torch.isclose(tv, torch.tensor(0.0))


def test_total_variation_step_kernel():
    kernel = torch.zeros((5, 5))
    kernel[2:, :] = 1.0
    tv = total_variation(kernel)
    assert tv > 0
    assert isinstance(tv, torch.Tensor)


def test_l2_norm_penalty_zero_variance():
    dx = [0.5, 0.5, 0.5]
    dy = [0.2, 0.2, 0.2]
    penalty = l2_norm_penalty(dx, dy)
    assert torch.isclose(penalty, torch.tensor(0.0))


def test_l2_norm_penalty_nonzero():
    dx = [0.0, 1.0, 2.0]
    dy = [0.0, -1.0, -2.0]
    penalty = l2_norm_penalty(dx, dy)
    assert penalty > 0
    assert isinstance(penalty, torch.Tensor)


def test_size_penalty_no_excess():
    sig1 = torch.tensor(1.0)
    sig2 = torch.tensor(1.0)
    penalty = size_penalty(sig1, sig2, threshold=3.0)
    assert penalty < 3.0
    assert isinstance(penalty, torch.Tensor)


def test_size_penalty_excess():
    sig1 = torch.tensor(2.0)
    sig2 = torch.tensor(2.0)
    penalty = size_penalty(sig1, sig2, threshold=3.0)
    assert penalty > 3.0  # Includes log penalty
    assert isinstance(penalty, torch.Tensor)


def test_size_penalty_adaptive_threshold():
    sig1 = torch.tensor(1.5)
    sig2 = torch.tensor(1.5)
    penalty = size_penalty(sig1, sig2)
    assert penalty > 0
    assert isinstance(penalty, torch.Tensor)

@pytest.fixture
def dummy_psfs():
    psf1 = torch.zeros((21, 21))
    psf2 = torch.zeros((21, 21))
    psf1[10, 10] = 1.0
    psf2[10, 10] = 1.0
    return psf1, psf2


def test_loss_function_multimodal(dummy_psfs):
    psf1, psf2 = dummy_psfs
    device = psf1.device
    cen = 10
    n_components = 2

    # s1, o1
    base_params = [torch.tensor(1.0), torch.tensor(0.0)]

    # Each component: dx, dy, sig, q, pa
    k1 = [torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.5), torch.tensor(1.0), torch.tensor(0.0)] * n_components
    weights1 = [torch.tensor(0.5)] * n_components

    k2 = [torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0), torch.tensor(0.0)] * n_components
    weights2 = [torch.tensor(0.5)] * n_components

    # Flatten all params
    params = torch.stack(base_params + k1 + weights1 + k2 + weights2)

    loss_tracker = LossTracker('./tmp')
    loss = loss_function(
        psf1=psf1,
        psf2=psf2,
        cen=cen,
        params=params,
        loss_tracker=loss_tracker,
        use_multimodal=True,
        n_components=n_components,
        device=device,
        img_variance=1.0,
        n_pixels=psf1.numel()
    )

    assert isinstance(loss, torch.Tensor)
    assert loss > 0
    assert loss_tracker.history['total_loss'][-1] == loss

def test_loss_function_single_gaussian(dummy_psfs):
    """Test loss function with single Gaussian (use_multimodal=False)"""
    psf1, psf2 = dummy_psfs
    device = psf1.device
    cen = 10
    
    # Parameters for single Gaussian: s1, o1, dx1, dy1, sig_k1, q1, pa_k1, sig_k2, q2, pa_k2
    params = torch.tensor([
        1.0,   # s1
        0.0,   # o1
        0.0,   # dx1
        0.0,   # dy1
        1.5,   # sig_k1
        1.0,   # q1
        0.0,   # pa_k1
        1.0,   # sig_k2
        1.0,   # q2
        0.0    # pa_k2
    ])
    
    loss_tracker = LossTracker('./tmp')
    
    loss = loss_function(
        psf1=psf1,
        psf2=psf2,
        cen=cen,
        params=params,
        loss_tracker=loss_tracker,
        use_multimodal=False,
        device=device,
        img_variance=1.0,
        n_pixels=psf1.numel()
    )
    
    # Basic assertions
    assert isinstance(loss, torch.Tensor)
    assert loss > 0
    assert loss_tracker.history['total_loss'][-1] == loss

