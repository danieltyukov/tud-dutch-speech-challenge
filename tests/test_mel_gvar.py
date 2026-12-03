"""Checks for the Mel-GVar loss added to Piper by patches/piper-mel-gvar.patch.

Needs the training environment (torch and the patched editable Piper):
    python tests/test_mel_gvar.py
"""
import torch
import torch.nn.functional as F

from piper.train.vits.mel_gvar import mel_gvar_loss


def _mel(seed=0, batch=3, bins=80, frames=32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, bins, frames, generator=g) * 1.5 - 4.0  # roughly log-Mel range


def test_identical_spectrograms_give_zero():
    m = _mel()
    assert mel_gvar_loss(m, m.clone()).item() == 0.0


def test_smoothing_is_penalised_more_than_a_small_perturbation():
    m = _mel()
    blurred = F.avg_pool1d(m, kernel_size=5, stride=1, padding=2)  # smooth along time
    nudged = m + 0.01 * _mel(seed=1)
    loss_blur = mel_gvar_loss(blurred, m).item()
    loss_nudge = mel_gvar_loss(nudged, m).item()
    assert loss_blur > 0.5, loss_blur
    assert loss_nudge < 0.1 * loss_blur, (loss_nudge, loss_blur)


def test_gradient_reaches_the_prediction_only():
    pred = _mel(seed=2).requires_grad_(True)
    target = _mel(seed=3).requires_grad_(True)
    mel_gvar_loss(pred, target).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    assert target.grad is None


def test_constant_regions_stay_finite():
    pred = torch.full((3, 80, 32), -11.5, requires_grad=True)  # digital silence in log-Mel
    target = _mel(seed=4)
    loss = mel_gvar_loss(pred, target)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
