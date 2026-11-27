#!/usr/bin/env python3
"""Figures for journal/experiments/METRIC_VALIDATION.md and the 2026-11-27 results deck.

  ladder.pdf       paired metrics (root, mirex, jaccard) on the corruption ladder, mean over the 7 corpora, with the
                   models and "another song" as horizontal reference lines
  compression.pdf  unpaired metrics per corpus: real music vs GAPT vs MLE (mean of 3 seeds)

    python scripts/eval/plot_metric_validation.py [--out_dir journal/Docs/results_november_27/figures]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
SHORT = ["HT", "POP", "EMO", "NOT", "WIK", "CMD", "JAZ"]
COL = {"real": "#3b6fb6", "GAPT": "#d1495b", "MLE": "#6a994e", "other": "#888888"}


def ladder(paired, out):
    mets = ["root", "mirex", "jaccard"]
    fams = [("delay (frames)", [f"shift_{k}" for k in (1, 2, 4, 8)], ["1", "2", "4", "8"]),
            ("chords replaced, random (%)", [f"sub_rand_{p}" for p in (10, 25, 50, 100)], ["10", "25", "50", "100"]),
            ("replaced, related vs unrelated (%)", None, ["10", "25", "50", "100"])]
    avg = lambda name, m, key="vs_real": np.mean([paired[c][key][name][m][0] for c in paired])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, (title, keys, xt) in zip(axes, fams):
        x = np.arange(4)
        for m, ls in zip(mets, ["-", "--", ":"]):
            if keys:
                ax.plot(x, [avg(k, m) for k in keys], ls, marker="o", ms=4, color="#333333", label=m)
            else:
                ax.plot(x, [avg(f"sub_rel_{p}", m) for p in (10, 25, 50, 100)], ls, marker="o", ms=4, color="#3b6fb6",
                        label=f"{m}, related")
                ax.plot(x, [avg(f"sub_unrel_{p}", m) for p in (10, 25, 50, 100)], ls, marker="s", ms=4, color="#e09f3e",
                        label=f"{m}, unrelated")
        for name, col, lab in (("GAPT", COL["GAPT"], "GAPT vs real"), ("MLE", COL["MLE"], "MLE vs real")):
            v = np.mean([avg(f"{name}_s{s}", "root") for s in (42, 43, 44)])
            ax.axhline(v, color=col, lw=1.5, alpha=0.8)
            if ax is axes[0]:
                ax.text(-0.15, v + (0.015 if name == "GAPT" else -0.045), f"{lab} (root)", color=col, fontsize=7)
        ax.axhline(avg("other_song", "root"), color=COL["other"], lw=1.2, ls="-.")
        if ax is axes[0]:
            ax.text(1.6, avg("other_song", "root") - 0.045, "another song (root)", color=COL["other"], fontsize=7)
        ax.set_xticks(x, xt)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.5, loc="upper right", frameon=False)
    axes[0].set_ylabel("agreement with the real chords")
    fig.tight_layout()
    fig.savefig(out / "ladder.pdf")
    fig.savefig(out / "ladder.png", dpi=150)


def compression(unpaired, out):
    mets = [("note_in_chord", "note-in-chord"), ("single", None), ("on_beat_share", "on-beat share of changes"),
            ("fifth_share", "single-fifth share of root motions")]
    mets = [m for m in mets if m[1]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    x = np.arange(len(C))
    for ax, (m, title) in zip(axes, mets):
        real = [unpaired[c]["real"][m][0] for c in C]
        ax.plot(x, real, "o-", color=COL["real"], label="real music")
        for fam in ("GAPT", "MLE"):
            ax.plot(x, [np.mean([unpaired[c][f"{fam}_s{s}"][m][0] for s in (42, 43, 44)]) for c in C], "o-",
                    color=COL[fam], label=fam, ms=4)
        ax.set_xticks(x, SHORT, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "compression.pdf")
    fig.savefig(out / "compression.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="logs/eval/metric_validation/paired.json")
    ap.add_argument("--unpaired", default="logs/eval/metric_validation/unpaired.json")
    ap.add_argument("--out_dir", type=Path, default=Path("journal/Docs/results_november_27/figures"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ladder(json.load(open(a.paired)), a.out_dir)
    compression(json.load(open(a.unpaired)), a.out_dir)
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
