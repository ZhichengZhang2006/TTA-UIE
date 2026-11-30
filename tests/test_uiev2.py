import copy

import torch

from uiev2.model import PRUIEV2, rec_loss, sample_eta, water_degrade


def test_full_model_backward_and_local_basis_learns():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    model = PRUIEV2(base=8).train()
    image = torch.rand(2, 3, 33, 41)
    target = torch.rand_like(image)
    result = model(image)
    assert result['output'].shape == image.shape
    loss = rec_loss(result['output'], target)
    loss.backward()
    assert model.color.local_basis.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.color.local_basis.weight.grad).all()
    assert result['condition'].shape == (2, 6)


def test_auxiliary_heads_receive_synthetic_gradients():
    model = PRUIEV2(base=8).train()
    reference = torch.rand(2, 3, 32, 32)
    eta = sample_eta(2, reference.device, reference.dtype)
    degraded = water_degrade(reference, eta)
    assert degraded.min() >= 0 and degraded.max() <= 1
    result = model(degraded)
    other = model(water_degrade(reference, sample_eta(2, reference.device, reference.dtype)))
    invariance = (result['content'] - other['content']).abs().mean()
    (rec_loss(result['output'], reference) + (result['condition'] - eta).abs().mean() + invariance).backward()
    assert model.condition[-1].weight.grad.abs().sum() > 0
    assert model.content[-1].weight.grad.abs().sum() > 0
    model.eval()
    prediction = model(reference)['output']
    restored = copy.deepcopy(model)
    assert torch.equal(prediction, restored(reference)['output'])


def test_chroma_correction_has_zero_channel_mean():
    model = PRUIEV2(base=8)
    image = torch.rand(2, 3, 32, 32).clamp_min(.01)
    features = torch.rand(2, 32, 8, 8)
    color, *_ = model.color(image, features)
    assert torch.allclose(image, color, atol=1e-6)
