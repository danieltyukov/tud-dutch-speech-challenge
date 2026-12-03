"""Checks for resuming a run, added to Piper by patches/piper-resume.patch.

Lightning 2.6 changed two things a resumed run depends on, and both went wrong here on
22 Nov 2026:

1. `--ckpt_path` also loads the hyperparameters stored in the checkpoint, and they win
   over the command line. A warm-started run stores its warm-start paths, so every
   resume copied the starting weights over the trained ones, and
   `--model.train_decoder_only false` was ignored on a resume.
2. last.ckpt is rewritten only in a validation round that also saved a top-k checkpoint,
   so it can be hours older than the run.

Needs the training environment (torch, lightning and the patched editable Piper):
    python tests/test_resume.py
"""
import copy
import tempfile
from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from piper.train.__main__ import _DEFAULT_CALLBACKS, VitsLightningCLI
from piper.train.vits.dataset import VitsDataModule
from piper.train.vits.lightning import VitsModel

SMALL = dict(num_symbols=40, inter_channels=16, hidden_channels=16, filter_channels=32, n_layers=1,
             segment_size=2048, mos_metric=None, upsample_initial_channel=32)
QUIET = dict(accelerator="cpu", logger=False, enable_progress_bar=False, enable_model_summary=False)


def _loader():
    return DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=2)


def _model(seed, **kw):
    torch.manual_seed(seed)
    return VitsModel(**SMALL, **kw)


def _save(model, folder, name):
    path = str(Path(folder) / name)
    torch.save({"state_dict": model.state_dict()}, path)
    return path


def _same(a, b):
    a, b = a.model_g.state_dict(), b.model_g.state_dict()
    return all(torch.equal(a[k], b[k]) for k in a)


def _start(model, folder, ckpt_path=None):
    """Everything fit() does before the first batch, on_fit_start included."""
    trainer = L.Trainer(max_steps=0, enable_checkpointing=False, default_root_dir=folder, **QUIET)
    trainer.fit(model, _loader(), ckpt_path=ckpt_path)
    return trainer


def test_a_first_start_takes_the_warm_start_weights():
    with tempfile.TemporaryDirectory() as d:
        donor = _model(1)
        run = _model(2, warmstart_ckpt=_save(donor, d, "donor.ckpt"))
        assert not _same(run, donor)
        _start(run, d)
        assert _same(run, donor)


def test_a_resumed_run_keeps_its_weights():
    with tempfile.TemporaryDirectory() as d:
        donor, trained = _model(1), _model(2)
        donor_path = _save(donor, d, "donor.ckpt")
        ckpt = str(Path(d) / "run.ckpt")
        _start(trained, d).save_checkpoint(ckpt)
        # built as Lightning 2.6 builds it on a resume: with the warm-start paths of the first start
        again = _model(3, warmstart_ckpt=donor_path, decoder_warmstart_ckpt=donor_path)
        _start(again, d, ckpt_path=ckpt)
        assert _same(again, trained), "the warm start overwrote the resumed weights"
        assert not _same(again, donor)


class _Parsed(VitsLightningCLI):
    def _run_subcommand(self, subcommand):
        pass  # parse and build the model, do not train


def _cli(folder, *extra):
    ckpt = str(Path(folder) / "stored.ckpt")
    torch.save({"hyper_parameters": {"train_decoder_only": True, "warmstart_ckpt": "/first/start.ckpt", "c_kl": 0.5,
                                     "_instantiator": "lightning.pytorch.cli.instantiate_module"}}, ckpt)
    args = ["fit", "--data.voice_name", "x", "--data.csv_path", f"{folder}/m.csv", "--data.audio_dir", folder,
            "--data.espeak_voice", "nl", "--data.cache_dir", f"{folder}/c", "--data.config_path", f"{folder}/c.json",
            "--trainer.accelerator", "cpu", "--trainer.default_root_dir", folder, "--model.mos_metric", "null",
            "--model.hidden_channels", "16", "--model.inter_channels", "16", "--model.filter_channels", "32",
            "--model.n_layers", "1", "--model.upsample_initial_channel", "32", "--ckpt_path", ckpt, *extra]
    return _Parsed(VitsModel, VitsDataModule, trainer_defaults={"max_epochs": -1}, args=args).model


def test_the_command_line_defines_the_model_on_a_resume():
    with tempfile.TemporaryDirectory() as d:
        model = _cli(d)
        assert model.hparams.train_decoder_only is False
        assert model.hparams.warmstart_ckpt is None and model._warmstart_ckpt is None
        assert model.hparams.c_kl == 1.0
        model = _cli(d, "--model.train_decoder_only", "true", "--model.c_kl", "0.7")
        assert model.hparams.train_decoder_only is True and model.hparams.c_kl == 0.7


class _Toy(L.LightningModule):
    """Logs a val_mel and val_mos that are best early on, so that later rounds save no top-k checkpoint."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.rounds = 0

    def training_step(self, batch, i):
        return (self.w - 1).pow(2).sum()

    def validation_step(self, batch, i):
        late = self.rounds >= 5
        self.log("val_mel", 0.9 if late else 0.5 - 0.1 * self.rounds)
        self.log("val_mos", 3.0 if late else 3.5 + 0.1 * self.rounds)

    def on_validation_epoch_end(self):
        self.rounds += 1

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _last_epoch(every):
    with tempfile.TemporaryDirectory() as d:
        trainer = L.Trainer(max_epochs=9 * every, check_val_every_n_epoch=every, num_sanity_val_steps=0,
                            callbacks=copy.deepcopy(_DEFAULT_CALLBACKS), default_root_dir=d, **QUIET)
        trainer.fit(_Toy(), _loader(), _loader())
        files = sorted(p.name for p in Path(d, "checkpoints").iterdir())
        assert sum("val_mel" in f for f in files) == 5 and sum("val_mos" in f for f in files) == 5, files
        return torch.load(Path(d, "checkpoints", "last.ckpt"), map_location="cpu", weights_only=True)["epoch"]


def test_last_checkpoint_is_the_last_validation():
    # nine validations, the last four outside both top fives; Lightning 2.6 alone leaves last.ckpt at the fifth
    assert _last_epoch(every=2) == 17  # validation every second epoch, as in the training jobs
    assert _last_epoch(every=1) == 8   # validation every epoch: saved at the end of the epoch


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
