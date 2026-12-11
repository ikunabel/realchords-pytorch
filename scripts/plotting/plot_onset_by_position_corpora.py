#!/usr/bin/env python3
"""Probability of a chord change at each 16th of the bar, per corpus (journal/experiments/ONSET_TIMING.md, "Per corpus
at 16th resolution", 2026-12-11). Reads the newest analyze_chord_onset_timing.py result of each corpus
(logs/eval/chord_onset_timing/<corpus>/chord_onset_timing_*.json, teacher-forced, real songs) and draws one panel
per corpus: the models' mean P(onset) as bars and the real change rate as diamonds. Writes <out>.png and <out>.json
(the plotted values).

    python scripts/plotting/plot_onset_by_position_corpora.py \
        --out journal/experiments/figures/onset_by_position_corpora
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CORPORA = [("hooktheory", "Hooktheory"), ("pop909", "POP909"), ("emopia_plus", "EMOPIA+"),
           ("nottingham", "Nottingham"), ("wikifonia", "Wikifonia"), ("chord_melody_dataset", "Chord Melody Dataset"),
           ("jazzmus", "JAZZMUS")]
MODELS = [("Online MLE 7 datasets", "MLE 7 datasets", "#8a8a8a"), ("GAPT 7 datasets", "GAPT 7 datasets", "#e8693a")]
TICKS = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("logs/eval/chord_onset_timing"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    data = {}
    for c, _ in CORPORA:
        f = sorted((a.root / c).glob("chord_onset_timing_*.json"))[-1]
        res = [r for r in json.load(open(f))["results"] if r.get("mode", "real") == "real"]
        data[c] = {"file": str(f), "songs": res[0]["songs"],
                   "real": [b["gt_onset_rate"] for b in sorted(res[0]["bar_position"], key=lambda b: b["bucket"])]}
        for r in res:
            bp = sorted(r["bar_position"], key=lambda b: b["bucket"])
            data[c][r["model"]] = {"p_onset": [b["mean_p_onset"] for b in bp],
                                   "effective_choices": [2.718281828 ** b["mean_entropy"] for b in bp],
                                   "frames": [b["n_frames"] for b in bp]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(data, open(a.out.with_suffix(".json"), "w"), indent=1)

    fig, axes = plt.subplots(4, 2, figsize=(12, 11), sharey=True)
    axes = axes.flatten()
    x = list(range(16))
    w = 0.38
    for ax, (c, name) in zip(axes, CORPORA):
        d = data[c]
        for j, (m, lab, col) in enumerate(MODELS):
            ax.bar([i + (j - 0.5) * w for i in x], d[m]["p_onset"], w, color=col, label=lab)
        ax.scatter(x, d["real"], marker="D", s=22, color="black", zorder=3, label="real change rate")
        ax.set_title(f"{name} ({d['songs']} songs)", fontsize=10, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(TICKS, fontsize=8)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[::2]:
        ax.set_ylabel("P(chord change)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].axis("off")
    axes[-1].legend(handles, labels, loc="center", frameon=False, fontsize=10)
    fig.suptitle("Probability of a chord change at each 16th of a 4/4 bar, per corpus "
                 "(teacher-forced on real test songs, 4/4 only)", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out.with_suffix(".png"), dpi=150)
    print("wrote", a.out.with_suffix(".png"))
    for c, name in CORPORA:
        d = data[c]
        print(f"{name:<22} real   " + " ".join(f"{v:.2f}" for v in d["real"]))
        for m, lab, _ in MODELS:
            print(f"{'':<22} {lab[:6]} " + " ".join(f"{v:.2f}" for v in d[m]["p_onset"]))


if __name__ == "__main__":
    main()
