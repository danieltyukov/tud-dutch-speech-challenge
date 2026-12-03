"""Shared helpers for the challenge scripts."""
from __future__ import annotations

import glob
import pathlib

import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHARDS = DATA / "cml-tts-nl" / "dutch"
META = DATA / "metadata"
REPORTS = ROOT / "reports"
VOICES = ROOT / "voices"

META_COLS = [
    "wav_filesize",
    "text",
    "transcript_wav2vec",
    "levenshtein",
    "duration",
    "num_words",
    "speaker_id",
]


def load_voice(name):
    """PiperVoice for voices/NAME.onnx, the synthesis settings to pass, and the folder name for its output.

    NAME@OPTIONS sets what is chosen at synthesis time, comma separated: spk=N (speaker N of a
    voice with several; a bare number means the same), l=LENGTH_SCALE, n=NOISE_SCALE,
    w=NOISE_W_SCALE. NAME@2 is speaker 2, NAME@l=0.9,n=0.8 a faster and livelier setting.
    The output folder is NAME-spk2 or NAME-l0.9-n0.8. Anything not given comes from the
    voice's .onnx.json.
    """
    from piper import PiperVoice, SynthesisConfig

    base, _, options = name.partition("@")
    voice = PiperVoice.load(VOICES / f"{base}.onnx")
    if not options:
        return voice, None, base
    keys = {"spk": "speaker_id", "l": "length_scale", "n": "noise_scale", "w": "noise_w_scale"}
    settings, tag = {}, []
    for part in options.split(","):
        k, _, v = part.partition("=")
        if not v:
            k, v = "spk", k
        settings[keys[k]] = int(v) if k == "spk" else float(v)
        tag.append(f"{k}{v}")
    return voice, SynthesisConfig(**settings), base + "-" + "-".join(tag)


def local_shards(split: str | None = None) -> list[pathlib.Path]:
    pattern = f"{split}-*.parquet" if split else "*.parquet"
    return sorted(pathlib.Path(p) for p in glob.glob(str(SHARDS / pattern)))


def read_local_metadata(split: str):
    """Non-audio columns of the local shards of one split, as a DataFrame."""
    import pandas as pd

    frames = []
    for shard in local_shards(split):
        t = pq.read_table(shard, columns=META_COLS).to_pandas()
        t["shard"] = shard.name
        t["row"] = range(len(t))
        frames.append(t)
    if not frames:
        raise SystemExit(f"no local {split} shards under {SHARDS}; run scripts/download_shards.py")
    df = pd.concat(frames, ignore_index=True)
    df["split"] = split
    return df


def clean_mask(df, min_lev=0.9, min_dur=1.0, max_dur=15.0):
    return (df.levenshtein >= min_lev) & (df.duration >= min_dur) & (df.duration <= max_dur)
