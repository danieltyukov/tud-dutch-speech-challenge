#!/usr/bin/env python
"""Copy a training cache folder to another disk with many threads.

Piper's training cache is three small files per clip. On DelftBlue's scratch file system
(BeeGFS) one such file took 30 to 105 ms to read from a compute node on 22 Nov 2026, so a
batch of 32 clips kept an A100 waiting for seconds. jobs/delftblue_train.sh therefore
trains from a copy on the node's local disk; this script makes that copy when the cache
only exists as a folder on scratch (reads in parallel hide most of the latency).

    python scripts/stage_cache.py cache/s1724-3h-edge-pad $TMPDIR/dsc-cache/s1724-3h-edge-pad --threads 16
"""
import argparse
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    names = [n for n in os.listdir(a.src) if os.path.isfile(os.path.join(a.src, n))]
    have = set(os.listdir(a.dst))
    todo = [n for n in names if n not in have]
    t0 = time.time()

    def copy(n):
        tmp = os.path.join(a.dst, n + ".part")
        shutil.copyfile(os.path.join(a.src, n), tmp)
        os.replace(tmp, os.path.join(a.dst, n))
        return os.path.getsize(os.path.join(a.dst, n))

    with ThreadPoolExecutor(a.threads) as pool:
        size = sum(pool.map(copy, todo))
    dt = max(time.time() - t0, 1e-6)
    print(f"{len(todo)} files ({size / 1e9:.2f} GB) copied to {a.dst} in {dt:.0f} s, "
          f"{len(names) - len(todo)} already there", flush=True)


if __name__ == "__main__":
    main()
