#!/usr/bin/env python
"""Trainer time limit for one start of a run.

  python scripts/time_limit.py 00:22:30:00 [runs/RUN/lightning_logs/version_N/checkpoints/last.ckpt]

Lightning's timer stores the training time a run has used inside its checkpoints and counts
it against --trainer.max_time after a resume. A run that stopped on its time limit and is
started again with the same limit therefore stops at once. This prints the limit to pass
instead: the budget for this start plus the time the checkpoint already carries, as
DD:HH:MM:SS. Without a checkpoint it prints the budget.
"""
import sys


def seconds(text):
    days, hours, minutes, secs = (int(x) for x in text.split(":"))
    return ((days * 24 + hours) * 60 + minutes) * 60 + secs


def used(checkpoint):
    import torch

    # weights_only keeps this to tensors and plain containers; the callback states are dicts
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name, callback in state.get("callbacks", {}).items():
        if name.startswith("Timer"):
            return int(callback.get("time_elapsed", {}).get("train", 0))
    return 0


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    total = seconds(sys.argv[1]) + (used(sys.argv[2]) if len(sys.argv) == 3 else 0)
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    print(f"{days:02d}:{hours:02d}:{minutes:02d}:{secs:02d}")


if __name__ == "__main__":
    main()
