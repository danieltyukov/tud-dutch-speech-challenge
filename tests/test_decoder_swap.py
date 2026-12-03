"""Checks for the decoder swap added to Piper by patches/piper-decoder-swap.patch.

A voice keeps everything that turns text into the latent sequence and gets the waveform
decoder of another checkpoint; the decoder is then trained alone before the model is
trained as a whole. Needs the training environment (torch and the patched editable Piper):
    python tests/test_decoder_swap.py
"""
import tempfile
from pathlib import Path

import torch

from piper.train.vits.dataset import Batch
from piper.train.vits.lightning import VitsModel

SMALL = dict(num_symbols=40, inter_channels=16, hidden_channels=16, filter_channels=32, n_layers=1,
             segment_size=2048, mos_metric=None)
# the layouts of Piper's medium and high decoders, with fewer channels
MEDIUM = dict(resblock="2", resblock_kernel_sizes=(3, 5, 7), resblock_dilation_sizes=((1, 2), (2, 6), (3, 12)),
              upsample_rates=(8, 8, 4), upsample_initial_channel=32, upsample_kernel_sizes=(16, 16, 8))
HIGH = dict(resblock="1", resblock_kernel_sizes=(3, 7, 11), resblock_dilation_sizes=((1, 3, 5),) * 3,
            upsample_rates=(8, 8, 2, 2), upsample_initial_channel=64, upsample_kernel_sizes=(16, 16, 4, 4))


def _model(seed, **kw):
    torch.manual_seed(seed)
    return VitsModel(**SMALL, **kw)


def _save(model, folder, name):
    path = str(Path(folder) / name)
    torch.save({"state_dict": model.state_dict()}, path)
    return path


def _swapped(folder):
    voice, donor = _model(1, **MEDIUM), _model(2, **HIGH)
    new = _model(3, **HIGH)
    new._warmstart_from_ckpt(_save(voice, folder, "voice.ckpt"))
    new._warmstart_decoder_from_ckpt(_save(donor, folder, "donor.ckpt"))
    return voice, donor, new


def test_decoder_comes_from_the_donor_and_the_rest_from_the_voice():
    with tempfile.TemporaryDirectory() as d:
        voice, donor, new = _swapped(d)
    v, o, n = voice.state_dict(), donor.state_dict(), new.state_dict()
    dec = [k for k in n if k.startswith("model_g.dec.")]
    rest = [k for k in n if k.startswith("model_g.") and not k.startswith("model_g.dec.")]
    assert dec and rest
    assert all(torch.equal(n[k], o[k]) for k in dec)
    assert all(torch.equal(n[k], v[k]) for k in rest)
    # the last decoder layer has the same shape in both layouts, so the warm start from
    # the voice copies it too; the decoder warm start has to come after and win
    assert v["model_g.dec.conv_post.weight"].shape == o["model_g.dec.conv_post.weight"].shape
    assert not torch.equal(n["model_g.dec.conv_post.weight"], v["model_g.dec.conv_post.weight"])


def test_decoder_only_freezes_everything_else_in_the_generator():
    model = _model(4, **HIGH)
    frozen, trainable = model._freeze_all_but_decoder()
    assert frozen > 0 and trainable > 0
    for name, p in model.model_g.named_parameters():
        assert p.requires_grad == name.startswith("dec."), name
    assert all(p.requires_grad for p in model.model_d.parameters())


def _batch(seed=0, b=2, t_text=12, t_spec=40, hop=256, spec_bins=513):
    g = torch.Generator().manual_seed(seed)
    return Batch(
        phoneme_ids=torch.randint(1, 40, (b, t_text), generator=g),
        phoneme_lengths=torch.full((b,), t_text),
        spectrograms=torch.rand(b, spec_bins, t_spec, generator=g) + 0.01,
        spectrogram_lengths=torch.full((b,), t_spec),
        audios=torch.rand(b, 1, t_spec * hop, generator=g) * 0.2 - 0.1,
        audio_lengths=torch.full((b,), t_spec * hop),
    )


def test_a_training_step_moves_only_the_decoder():
    model = _model(5, **HIGH)
    model._freeze_all_but_decoder()
    before = {k: v.clone() for k, v in model.model_g.state_dict().items()}
    opt = torch.optim.AdamW(model.model_g.parameters(), lr=1e-3)
    loss_g, _loss_d, _metrics = model._compute_loss(_batch())
    opt.zero_grad()
    loss_g.backward()
    opt.step()
    after = model.model_g.state_dict()
    moved = {k for k in before if not torch.equal(before[k], after[k])}
    assert moved, "nothing was trained"
    assert all(k.startswith("dec.") for k in moved), sorted(k for k in moved if not k.startswith("dec."))[:5]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
