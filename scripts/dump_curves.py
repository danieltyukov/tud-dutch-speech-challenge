#!/usr/bin/env python
"""Validation curves of training runs, read from their TensorBoard event files.

  python scripts/dump_curves.py runs/s1724-mrd runs/s1724-plain --out reports/curves

Writes reports/curves/<run>.csv with one row per validation: the step, the trainer's epoch
counter, epochs done since this run started (a run resumed with --ckpt_path continues the
checkpoint's counter), every val_* scalar, and the mean of every other scalar since the
previous validation. Event files of all version_* folders of a run are read in order, so a
run that was resubmitted comes out as one curve.

The event files also hold the audio logged at each validation (hundreds of MB), so this
reads them as a stream and keeps only the scalars.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util import tensor_util


def scalars(event_file):
    """Yield (step, tag, value) for every scalar in one event file."""
    for event in EventFileLoader(str(event_file)).Load():
        for v in event.summary.value:
            if v.HasField("simple_value"):
                yield event.step, v.tag, v.simple_value
            elif v.metadata.plugin_data.plugin_name == "scalars":
                yield event.step, v.tag, float(tensor_util.make_ndarray(v.tensor).reshape(-1)[0])


def curve(run_dir):
    files = sorted(run_dir.glob("lightning_logs/version_*/events.out.tfevents.*"),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no event files under {run_dir}/lightning_logs")
    by_tag = defaultdict(list)
    for f in files:
        for step, tag, value in scalars(f):
            by_tag[tag].append((step, value))
    val_tags = sorted(t for t in by_tag if t.startswith("val_"))
    other_tags = sorted(t for t in by_tag if not t.startswith("val_") and t != "epoch")
    epoch_at = dict(by_tag.get("epoch", []))
    first_epoch = min(epoch_at.values()) if epoch_at else 0
    val_steps = sorted({s for t in val_tags for s, _ in by_tag[t]})
    val_at = {t: dict(by_tag[t]) for t in val_tags}

    rows, previous = [], -1
    for step in val_steps:
        epoch = epoch_at.get(step)
        row = {"step": step,
               "epoch": "" if epoch is None else int(epoch),
               "epochs_done": "" if epoch is None else int(epoch - first_epoch) + 1}
        for t in val_tags:
            row[t] = val_at[t].get(step, "")
        for t in other_tags:
            window = [v for s, v in by_tag[t] if previous < s <= step]
            row[t] = sum(window) / len(window) if window else ""
        rows.append(row)
        previous = step
    return rows, val_tags, other_tags


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/s1724-mrd")
    ap.add_argument("--out", type=Path, default=Path("reports/curves"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for run_dir in args.runs:
        rows, val_tags, other_tags = curve(run_dir)
        out = args.out / f"{run_dir.name}.csv"
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["step"])
            w.writeheader()
            for row in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
        best = max((r for r in rows if r.get("val_mos") != ""), key=lambda r: r["val_mos"], default=None)
        print(f"{run_dir.name}: {len(rows)} validations, tags {val_tags + other_tags} -> {out}")
        if best:
            print(f"  best val_mos {best['val_mos']:.3f} after {best['epochs_done']} epochs; "
                  f"last after {rows[-1]['epochs_done']} epochs")


if __name__ == "__main__":
    main()
