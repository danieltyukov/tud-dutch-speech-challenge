#!/usr/bin/env python
"""Add the clips of a second curation folder to the main one.

The candidate pool of 14 Nov 2026 holds three readers. A reader that is added later
(speaker 496, whom the organisers made the evaluated voice) is extracted, measured,
restored and transcribed in a folder of her own, with her own thresholds, so that nothing
of the first pool is touched or recomputed:

    python scripts/select_candidates.py --speakers 496 --min-lev 0 ... --out data/curation-496/candidates.parquet
    python scripts/extract_audio.py --candidates data/curation-496/candidates.parquet --out data/curation-496 ...
    python scripts/restore_audio.py --curation data/curation-496     (and score_utmos.py, transcribe_clips.py)
    python scripts/merge_curation.py data/curation-496

This script then appends her rows to every table of data/curation that both folders have
(candidates, metrics, utmos, asr, and the same for each restored version) and links her
clip folders (wav/496, wav-sidon/496) into it. After that scripts/build_trainset.py sees
one pool and can put her in a set with the other readers. Rows whose id is already in the
main table are left alone, so the script can be run again after more clips are processed;
only the table of scripts/repair_text.py is replaced row by row, because a rerun of that
script changes its decisions.
"""
import argparse
import pathlib

import pandas as pd

from common import DATA


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="curation folder to add, for example data/curation-496")
    ap.add_argument("--curation", default=str(DATA / "curation"))
    a = ap.parse_args()
    src, dst = pathlib.Path(a.source).resolve(), pathlib.Path(a.curation).resolve()

    for table in sorted(src.glob("*.parquet")):
        if ".part" in table.name:
            continue
        new = pd.read_parquet(table)
        if "id" not in new.columns:
            continue
        target = dst / table.name
        if target.exists():
            old = pd.read_parquet(target)
            if table.name.startswith("text_repair"):
                # a decision table, not a measurement: the newer decisions replace the older
                # ones, and the table takes the columns of the newer version of the script
                old = old[~old.id.isin(set(new.id))].reindex(columns=new.columns)
            add = new[~new.id.isin(set(old.id))]
            missing = [c for c in old.columns if c not in add.columns]
            if missing:
                print(f"{table.name}: skipped, the added rows lack the columns {missing}")
                continue
            out = pd.concat([old, add[old.columns]], ignore_index=True)
        else:
            add, out = new, new
        if len(add):
            tmp = target.with_suffix(".tmp")
            out.to_parquet(tmp, index=False)
            tmp.replace(target)
        print(f"{table.name}: {len(add)} rows added, {len(out)} in {target}")

    for folder in sorted(p for p in src.iterdir() if p.is_dir() and p.name.startswith("wav")):
        (dst / folder.name).mkdir(exist_ok=True)
        for speaker in sorted(p for p in folder.iterdir() if p.is_dir()):
            link = dst / folder.name / speaker.name
            if link.is_symlink() or link.exists():
                print(f"{folder.name}/{speaker.name}: already in {dst}")
                continue
            link.symlink_to(speaker)
            print(f"{folder.name}/{speaker.name}: linked, {sum(1 for _ in speaker.glob('*.wav'))} clips")


if __name__ == "__main__":
    main()
