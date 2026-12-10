#!/usr/bin/env python3
"""Figure for the GAPT run with the hard-negative rhythm-discriminative reward (journal/experiments/REWARD_PROBE.md,
"Hard negatives", 2026-12-10): per model, the mean over the 7 corpora of changes per bar, melody-density coupling and
the share of one-beat chords (followup_summary.py output), and the share of chord changes on melody onsets
(onset_alignment.py output), with real music as a line.

    python scripts/eval/hardneg_rl_figure.py --summary logs/eval/reward_probe/hardneg_rl_summary.json \
        --onset logs/eval/reward_probe/hardneg_rl_onset_alignment.json --fig journal/experiments/figures/hardneg_rl.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [("mle_s42", "MLE", "#9a9a9a"),
        ("gapt_s42", "GAPT s42", "#c2453b"), ("gapt_s43", "GAPT s43", "#c2453b"), ("gapt_s44", "GAPT s44", "#c2453b"),
        ("gapt_hardneg_s42", "GAPT, hard-neg\nrhythm-D s42", "#2b6cb0"),
        ("gapt_kdloss_b1p0_s42", "GAPT + KD loss s42", "#3b8a4a"), ("gapt_kdloss_b1p0_s43", "GAPT + KD loss s43", "#3b8a4a"),
        ("gapt_kdloss_b1p0_s44", "GAPT + KD loss s44", "#3b8a4a")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--onset", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    a = ap.parse_args()
    s = json.load(open(a.summary))
    o = json.load(open(a.onset))["mean_over_corpora"]
    real_cpb = o["real"]["changes_per_bar"]
    panels = [("chord changes per bar", lambda m: o[m]["changes_per_bar"], real_cpb),
              ("melody-density coupling\n(model - real)", lambda m: s[m]["density_coupling"]["mean_minus_real"], 0.0),
              ("share of chords lasting one beat", lambda m: s[m]["duration_share"]["one beat"],
               s["real"]["duration_share"]["one beat"]),
              ("share of chord changes\non a melody onset", lambda m: o[m]["share_at_mel"], o["real"]["share_at_mel"])]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    y = list(range(len(ROWS)))[::-1]
    for ax, (title, f, ref) in zip(axes, panels):
        ax.barh(y, [f(m) for m, _, _ in ROWS], color=[c for _, _, c in ROWS], height=0.65)
        ax.axvline(ref, color="black", lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab, _ in ROWS], fontsize=8)
    fig.suptitle("GAPT with the hard-negative rhythm discriminator vs GAPT and GAPT + KD loss "
                 "(mean over 7 corpora; dashed: real music)", fontsize=10)
    fig.tight_layout()
    a.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.fig, dpi=150)
    print("wrote", a.fig)


if __name__ == "__main__":
    main()
