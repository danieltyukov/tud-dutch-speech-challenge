#!/usr/bin/env python
"""Assemble the two folders that are uploaded for the submission.

    python scripts/build_release.py model --voice voices/NAME.onnx --checkpoint runs/RUN/.../last.ckpt \\
        --name nl_NL-cml496-medium --noise-scale 0.4 --length-scale 1.1 --texts data/test_sentences_nl.txt
    python scripts/build_release.py dataset --set r496-3h-v2 --speaker 496
    python scripts/build_release.py docs

model    release/model: NAME.onnx, NAME.onnx.json with the chosen inference settings (stock
         Piper reads them from there when no flag is given), NAME.ckpt, README.md (the
         model card), INFERENCE.md, requirements-inference.txt, synthesize.py, report.pdf, dev-audio.zip
         (with --texts: one WAV per line of that file, synthesised from the released files
         with their stored settings, plus the manifest) and SHA256SUMS.
dataset  release/dataset: audio/ID.flac (the clips of the set in the version the voice was
         trained on, without the padding), metadata.csv (file_name,text), clips.csv.gz
         (every clip of the speaker with its measurements, its text and whether it is in
         the set) and README.md (the dataset card).

docs     copies the cards, the report and the inference instructions again into release
         folders that exist, and rewrites their SHA256SUMS: for a change of wording after
         the large files were built and copied.

The two parts run where their inputs are: the checkpoint and the exported voice on the
training site, the curation tables and the restored clips where the data pipeline ran.
The cards and the report come from submission/; values still marked [[...]] in them are
listed, because a card with such a mark is not ready to upload.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys

# no import from the rest of the repository: the docs part also runs where only Python is
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUB = ROOT / "submission"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_card(src, dst):
    text = src.read_text(encoding="utf-8")
    dst.write_text(text, encoding="utf-8")
    open_marks = sorted(set(re.findall(r"\[\[.*?\]\]", text)))
    if open_marks:
        print(f"{src.relative_to(ROOT)}: {len(open_marks)} values still marked: {', '.join(open_marks)[:300]}")


def sums(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256(p)}  {p.relative_to(folder)}" for p in files]
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    size = sum(p.stat().st_size for p in files)
    print(f"{folder.relative_to(ROOT)}: {len(files)} files, {size / 1e6:.0f} MB")


def model(a):
    out = ROOT / a.out / "model"
    out.mkdir(parents=True, exist_ok=True)
    voice = pathlib.Path(a.voice)
    shutil.copyfile(voice, out / f"{a.name}.onnx")
    cfg = json.load(open(f"{voice}.json", encoding="utf-8"))
    inf = cfg.setdefault("inference", {})
    for key, value in (("noise_scale", a.noise_scale), ("length_scale", a.length_scale), ("noise_w", a.noise_w)):
        if value is not None:
            inf[key] = value
    json.dump(cfg, open(out / f"{a.name}.onnx.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{a.name}.onnx.json: inference {inf}, speakers {cfg.get('num_speakers')}, speaker ids {cfg.get('speaker_id_map') or 'none'}")
    if a.checkpoint:
        shutil.copyfile(a.checkpoint, out / f"{a.name}.ckpt")
    for name in ("INFERENCE.md", "requirements-inference.txt", "scripts/synthesize.py"):
        shutil.copyfile(ROOT / name, out / pathlib.Path(name).name)
    copy_card(SUB / "model-card.md", out / "README.md")
    report = SUB / "report" / "report.pdf"
    if report.exists():
        shutil.copyfile(report, out / "report.pdf")
    if a.texts:
        # from the released files, with no setting on the command line: what the organisers get
        tmp = out / "dev-audio"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "synthesize.py"), a.texts, "--voice", str(out / f"{a.name}.onnx"),
                        "--out", str(tmp), "--threads", "1", "--zip"], check=True)
        shutil.rmtree(tmp)
    sums(out)


def dataset(a):
    import pandas as pd
    import soundfile as sf

    out = ROOT / a.out / "dataset"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    wav = pathlib.Path(a.curation) / (f"wav-{a.version}" if a.version else "wav")
    rows, seconds = [], 0.0
    for line in (DATA / "piper" / a.set / "metadata.csv").read_text(encoding="utf-8").splitlines():
        fields = line.split("|")
        clip, text = pathlib.Path(fields[0]), fields[-1]
        if a.speaker and clip.parent.name != str(a.speaker):
            continue
        audio, rate = sf.read(wav / clip)
        assert rate == 22050, (clip, rate)
        sf.write(out / "audio" / f"{clip.stem}.flac", audio, rate, subtype="PCM_16")
        seconds += len(audio) / rate
        rows.append((f"audio/{clip.stem}.flac", text))
    with open(out / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("file_name", "text"))
        w.writerows(rows)
    print(f"{len(rows)} clips, {seconds / 3600:.2f} h, {seconds * 22050 * 2 / 1e6:.0f} MB as uncompressed 16-bit audio")

    # the table of every clip of the speaker, with the set marked
    table = out / "clips.csv.gz"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_manifest.py"), "--curation", a.curation, "--version", a.version,
                    "--sets", a.set, "--out", str(table.relative_to(ROOT))], check=True)
    df = pd.read_csv(table, low_memory=False)
    if a.speaker:
        df = df[df.speaker_id == a.speaker]
    df = df.rename(columns={f"in_{a.set}": "in_training_set"})
    df.to_csv(table, index=False)
    print(f"clips.csv.gz: {len(df)} clips of the speaker, {int(df.in_training_set.sum())} in the training set")
    copy_card(SUB / "dataset-card.md", out / "README.md")
    sums(out)


def docs(a):
    out = ROOT / a.out
    if (out / "model").is_dir():
        for name in ("INFERENCE.md", "requirements-inference.txt", "scripts/synthesize.py"):
            shutil.copyfile(ROOT / name, out / "model" / pathlib.Path(name).name)
        copy_card(SUB / "model-card.md", out / "model" / "README.md")
        shutil.copyfile(SUB / "report" / "report.pdf", out / "model" / "report.pdf")
        sums(out / "model")
    if (out / "dataset").is_dir():
        copy_card(SUB / "dataset-card.md", out / "dataset" / "README.md")
        sums(out / "dataset")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="part", required=True)
    m = sub.add_parser("model")
    m.add_argument("--voice", required=True, help="the exported .onnx; its .onnx.json sits next to it")
    m.add_argument("--checkpoint", help="the training checkpoint the voice was exported from")
    m.add_argument("--name", default="nl_NL-cml496-medium")
    m.add_argument("--noise-scale", type=float)
    m.add_argument("--length-scale", type=float)
    m.add_argument("--noise-w", type=float)
    m.add_argument("--texts", help="text file, one text per line, for dev-audio.zip")
    m.add_argument("--out", default="release")
    m.set_defaults(run=model)
    d = sub.add_parser("dataset")
    d.add_argument("--set", required=True, help="training set under data/piper")
    d.add_argument("--speaker", type=int, default=496)
    d.add_argument("--curation", default=str(DATA / "curation"))
    d.add_argument("--version", default="sidon", help="clip version the voice was trained on: wav-VERSION")
    d.add_argument("--out", default="release")
    d.set_defaults(run=dataset)
    c = sub.add_parser("docs")
    c.add_argument("--out", default="release")
    c.set_defaults(run=docs)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
