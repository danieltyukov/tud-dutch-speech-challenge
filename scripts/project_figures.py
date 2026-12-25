"""Figures for the project write-ups (danieltyukov.com, LinkedIn).

    sciviz python scripts/project_figures.py OUTDIR

The spectrograms are computed from the sample clips in site/audio. The other numbers are
the ones in submission/report/report.tex.
"""

import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import stft

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
PAPER, INK, MUTED, GRID, CLAY = "#faf9f5", "#1a1918", "#5e5d59", "#e8e6dc", "#c6613f"
RATE = 22050

plt.rcParams.update({
    "font.family": "Inter", "font.size": 13, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER, "axes.spines.top": False, "axes.spines.right": False,
})


def load(name):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(ROOT / "site/audio" / name), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def spectrograms(out):
    ramp = LinearSegmentedColormap.from_list("clay", [PAPER, "#f0cdbd", "#d97757", "#7a3320", "#1f1512"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True, layout="constrained")
    for ax, kind, title in zip(axes, ("original", "restored"), ("Original recording", "After restoration")):
        f, t, z = stft(load(f"496_133_0094-{kind}.mp3"), RATE, nperseg=1024, noverlap=832)
        db = 20 * np.log10(np.abs(z) + 1e-9)
        im = ax.pcolormesh(t, f / 1000, db - db.max(), cmap=ramp, vmin=-80, vmax=0, shading="gouraud", rasterized=True)
        ax.set_title(title, loc="left", fontsize=15, fontweight="semibold")
        ax.set_ylim(0, 8)
        ax.set_ylabel("Frequency (kHz)")
        ax.tick_params(length=0)
    axes[1].set_xlabel("Time (s)")
    bar = fig.colorbar(im, ax=axes, shrink=0.6, aspect=30, pad=0.015)
    bar.set_label("Level below the loudest point (dB)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.get_layout_engine().set(w_pad=0.18, h_pad=0.15)
    fig.savefig(out / "restoration-spectrograms.png", dpi=150)


def results(out):
    panels = [
        ("Errors, lower is better", (0, 13), [0, 4, 8, 12], "{:.1f}%", "Percent",
         [("Words", 10.5, 9.3), ("Phonemes", 8.2, 5.2)]),
        ("Predicted scores, higher is better", (1, 5.15), [1, 2, 3, 4, 5], "{:.2f}", "Score from 1 to 5",
         [("Naturalness", 3.04, 3.53), ("Audio quality", 3.62, 4.28)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, (title, limits, ticks, fmt, unit, rows) in zip(axes, panels):
        for y, (_, before, after) in zip((1, 0), rows):
            ax.plot([before, after], [y, y], color="#d1cfc5", lw=3, zorder=1, solid_capstyle="round")
            for value, colour, label in ((before, MUTED, "Trained on her original clips"),
                                         (after, CLAY, "Trained on the repaired clips")):
                # The baseline is a ring and the entry a disc, so colour is not the only cue.
                ax.scatter(value, y, s=130, zorder=2, label=label if y else None, linewidth=2.5,
                           facecolor=PAPER if colour == MUTED else CLAY, edgecolor=colour)
                side = 1 if (value > min(before, after)) else -1
                ax.annotate(fmt.format(value), (value, y), xytext=(13 * side, 0), textcoords="offset points",
                            ha="left" if side > 0 else "right", va="center", fontsize=13,
                            fontweight="semibold" if colour == CLAY else "normal")
        ax.set_yticks((1, 0), [r[0] for r in rows], fontsize=14, color=INK)
        ax.set_ylim(-0.55, 1.55)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_xlabel(unit)
        ax.set_title(title, loc="left", fontsize=15, fontweight="semibold", pad=14)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False,
               handletextpad=0.3, fontsize=13)
    fig.get_layout_engine().set(w_pad=0.18, h_pad=0.15)
    fig.savefig(out / "results.png", dpi=150)


def hours(out):
    rows = [("All her recordings", 9.4), ("Corpus text matches the audio", 4.4),
            ("Text matches after the repair", 6.8), ("Used for training", 3.0)]
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    for i, (_, value) in enumerate(rows):
        ax.barh(-i, value, height=0.46, color=CLAY if i == 2 else "#b0aea5")
        ax.annotate(f"{value:.1f} h", (value, -i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=14,
                    fontweight="semibold" if i == 2 else "normal")
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows], fontsize=14, color=INK)
    ax.set_xlim(0, 10.4)
    ax.set_xlabel("Hours of audio")
    ax.set_title("Repairing the texts keeps hours that filtering would drop", loc="left", fontsize=15,
                 fontweight="semibold", pad=14)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    fig.get_layout_engine().set(w_pad=0.18, h_pad=0.15)
    fig.savefig(out / "hours.png", dpi=150)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    spectrograms(target)
    results(target)
    hours(target)
