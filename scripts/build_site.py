"""Builds the audio of the website (site/audio/*.mp3) and site/samples.json.

    python scripts/build_site.py --originals DIR

Two groups of samples are written:

voice     The first six sentences of dev-audio.zip in the model repository, in order. They
          were synthesised from the released files with the stored settings.
restored  Three training clips before and after restoration and text repair, chosen because
          their corpus text visibly differs from the audio. The restored side is a file of
          the published dataset; the original side is the corpus recording. The originals are
          read from the public corpus (ylacombe/cml-tts, one row of one shard each) into
          --originals on the first run and reused afterwards.

samples.json holds the text, the length and the level bars of every file. A bar is the RMS
level of 1/BARS of the clip in decibels, mapped from FLOOR..0 dB below the loudest bar to
0..1, so that noise between the words is visible. Needs ffmpeg, numpy, soundfile, pyarrow
and huggingface_hub.
"""

import argparse
import csv
import gzip
import io
import json
import pathlib
import subprocess
import tempfile
import zipfile

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "release" / "model"
DATASET = ROOT / "release" / "dataset"
SITE = ROOT / "site"

VOICE_FILES = 6
RESTORED_IDS = ["496_133_0094", "496_141_0113", "496_236_0525"]
BARS = 96
FLOOR = 60.0


def bars(y):
    y = y - y.mean()    # some corpus recordings carry a constant offset
    level = np.array([np.sqrt(np.mean(part**2) + 1e-12) for part in np.array_split(y, BARS)])
    db = 20 * np.log10(level / level.max())
    return [round(float(v), 2) for v in np.clip(1 + db / FLOOR, 0, 1)]


def add(source, name):
    """Encodes a WAV or FLAC file as MP3 and returns its entry for samples.json."""
    y, sr = sf.read(source)
    out = SITE / "audio" / f"{name}.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-ac", "1", "-b:a", "96k", "-map_metadata", "-1", str(out)],
        check=True,
    )
    return {"src": f"audio/{name}.mp3", "seconds": round(len(y) / sr, 1), "bars": bars(y)}


def original(row, folder):
    """The corpus recording of a clip, read from the public corpus unless it is there already."""
    path = folder / f"{row['id']}_original.wav"
    if not path.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        shard = HfFileSystem().open(f"datasets/ylacombe/cml-tts/dutch/{row['shard']}", block_size=2**20)
        table, n = pq.ParquetFile(shard), int(row["row"])
        for group in range(table.num_row_groups):
            size = table.metadata.row_group(group).num_rows
            if n < size:
                break
            n -= size
        record = table.read_row_group(group).slice(n, 1).to_pylist()[0]
        if record["text"] != row["text"]:
            raise SystemExit(f"{row['id']}: the corpus row holds another text")
        y, sr = sf.read(io.BytesIO(record["audio"]["bytes"]))
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(path, y, sr)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--originals", type=pathlib.Path, required=True, help="folder for the corpus recordings")
    a = p.parse_args()
    (SITE / "audio").mkdir(parents=True, exist_ok=True)

    samples = {"voice": [], "restored": []}
    with zipfile.ZipFile(MODEL / "dev-audio.zip") as z, tempfile.TemporaryDirectory() as tmp:
        files = json.loads(z.read("manifest.json"))
        listed = next(v for v in files.values() if isinstance(v, list))
        for item in listed[:VOICE_FILES]:
            wav = pathlib.Path(z.extract(item["file"], tmp))
            samples["voice"].append({"text": item["text"], **add(wav, f"voice-{wav.stem}")})

    with gzip.open(DATASET / "clips.csv.gz", "rt", encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f) if r["id"] in RESTORED_IDS}
    for clip in RESTORED_IDS:
        row = rows[clip]
        samples["restored"].append({
            "id": clip,
            "corpus_text": row["text"],
            "corrected_text": row["train_text"],
            "original": add(original(row, a.originals), f"{clip}-original"),
            "restored": add(DATASET / "audio" / f"{clip}.flac", f"{clip}-restored"),
        })

    (SITE / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(list((SITE / 'audio').glob('*.mp3')))} files, {sum(f.stat().st_size for f in (SITE / 'audio').glob('*.mp3')) // 1024} KB")


if __name__ == "__main__":
    main()
