import torch
import pytest
from psf_matching.singleKernel.matchingPSF_single import loss_function, size_penalty
from psf_matching.lossTracker import LossTracker


def test_loss_function_basic_gaussian():
    # Create dummy PSFs
    psf1 = torch.ones((9, 9)) * 0.1
    psf2 = torch.ones((9, 9)) * 0.2

    params = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], requires_grad=True)
    cen=3
    # Create loss tracker
    tracker = LossTracker(loss_path='./')

    # Call loss function
    loss = loss_function(
        psf1, psf2, cen, params, loss_tracker=tracker,
        img_variance=1,
        n_pixels=psf1.numel(),
        use_multimodal=False
    )




def test_size_penalty_basic():
    # Basic sigma value
    sig = torch.tensor(1.5)
    penalty = size_penalty(sig)
    assert penalty > 0
