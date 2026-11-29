#!/usr/bin/env python3
"""Q5: does a weaker rhythm-discriminative weight fix GAPT's over-tracking without grid-locking? Tables and figure from
the comparison JSON (journal/experiments/REWARD_PROBE.md, "Rhythm-discriminative reweighting", 2026-11-29).

Input: logs/eval/reward_probe/rhythmdisc_weights.json, written by
    python scripts/eval/ablation_compare.py --root logs/custom_eval/gapt_loo_rhythmdisc_weights \
        --abl no_rhythmdisc_s42 rhythmdisc_w0p5_s42 rhythmdisc_w0p25_s42 --out logs/eval/reward_probe/rhythmdisc_weights.json
GAPT 7sets at rhythm-discriminative weight 1.0 (the default; seeds 42-44), 0.5, 0.25 and 0 (seed 42 each), real chords,
leave-one-out windows of each corpus.

Writes logs/eval/reward_probe/rhythmdisc_weights_summary.md (per corpus: real / normal seed range / each weight, bold =
outside the normal seeds' range; cells outside per weight; segment-length shares) and
journal/experiments/figures/rhythmdisc_weights.png (per metric, all seven: value minus real music against the weight, one thin line
per corpus, the mean over corpora bold, the normal seeds' range at weight 1).

    python scripts/eval/rhythmdisc_weights_summary.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
IN = REPO / "logs/eval/reward_probe/rhythmdisc_weights.json"
MD = REPO / "logs/eval/reward_probe/rhythmdisc_weights_summary.md"
FIG = REPO / "journal/experiments/figures/rhythmdisc_weights.png"
CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
SHORT = {"hooktheory": "Hooktheory", "pop909": "POP909", "emopia_plus": "EMOPIA+", "nottingham": "Nottingham",
         "wikifonia": "Wikifonia", "chord_melody_dataset": "CMD", "jazzmus": "JAZZMUS"}
NORMAL = ["7sets_s42", "7sets_s43", "7sets_s44"]
VAR = {0.5: "rhythmdisc_w0p5_s42", 0.25: "rhythmdisc_w0p25_s42", 0.0: "no_rhythmdisc_s42"}
METRICS = [("density_coupling", "melody-density coupling"), ("changes_per_bar", "changes per bar"),
           ("duration_entropy", "duration entropy"), ("on_beat_share", "on-beat share"),
           ("note_in_chord", "note-in-chord"), ("complexity", "complexity"), ("fifth_share", "single-fifth share")]


def val(r, c, s, m):
    x = r[c][s][m]
    return x if m == "density_coupling" else x[0]


def main():
    r = json.loads(IN.read_text())
    lines = ["# Rhythm-discriminative reweighting (Q5)", "",
             f"Source: `{IN.relative_to(REPO)}`. Cells: real / normal GAPT 7sets seeds 42-44 range (weight 1.0) / "
             "weight 0.5 / 0.25 / 0 (seed 42 each). Bold: outside the normal seeds' range.", "",
             "| corpus | " + " | ".join(n for _, n in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for c in CORPORA:
        cells = []
        for m, _ in METRICS:
            nv = [val(r, c, s, m) for s in NORMAL]
            lo, hi = min(nv), max(nv)
            vs = []
            for w in (0.5, 0.25, 0.0):
                x = val(r, c, VAR[w], m)
                vs.append(f"**{x:.2f}**" if (x < lo or x > hi) else f"{x:.2f}")
            cells.append(f"{val(r, c, 'real', m):.2f} / {lo:.2f}-{hi:.2f} / " + " / ".join(vs))
        lines.append(f"| {SHORT[c]} | " + " | ".join(cells) + " |")
    lines += ["", "Cells outside the normal seeds' range (of 49): " + ", ".join(
        f"weight {w}: {sum(v['outside_seed_range'] for c in CORPORA for v in r[c]['verdict'][VAR[w]].values())}"
        for w in (0.5, 0.25, 0.0)), "",
              "Share of chord segments lasting 4 / 8 / 16 frames (one beat / half bar / bar):", "",
              "| corpus | real | weight 1.0 (s42) | 0.5 | 0.25 | 0 |", "|---|---|---|---|---|---|"]
    for c in CORPORA:
        row = [r[c][s]["duration_share"] for s in ["real", "7sets_s42", VAR[0.5], VAR[0.25], VAR[0.0]]]
        lines.append(f"| {SHORT[c]} | " + " | ".join(" / ".join(f"{d[k]:.2f}" for k in ("4", "8", "16")) for d in row)
                     + " |")
    # mean over corpora of (value - real), per weight
    lines += ["", "Mean over the 7 corpora of (value - real), per weight (1.0 = mean of the normal seeds):", "",
              "| metric | 1.0 | 0.5 | 0.25 | 0 |", "|---|---|---|---|---|"]
    for m, n in METRICS:
        d = {1.0: np.mean([np.mean([val(r, c, s, m) for s in NORMAL]) - val(r, c, "real", m) for c in CORPORA])}
        d.update({w: np.mean([val(r, c, VAR[w], m) - val(r, c, "real", m) for c in CORPORA]) for w in VAR})
        lines.append(f"| {n} | " + " | ".join(f"{d[w]:+.3f}" for w in (1.0, 0.5, 0.25, 0.0)) + " |")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    ink, muted, accent = "#1f2328", "#8c959f", "#2f6fbd"
    show = METRICS
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), constrained_layout=True)
    W = [0.0, 0.25, 0.5, 1.0]
    for ax, (m, name) in zip(axes.flat, show):
        means, los, his = [], [], []
        for c in CORPORA:
            real = val(r, c, "real", m)
            ys = [val(r, c, VAR[w], m) - real for w in W[:3]] + [np.mean([val(r, c, s, m) for s in NORMAL]) - real]
            ax.plot(W, ys, color=muted, lw=1, alpha=0.6, marker="o", ms=3)
        for w in W:
            if w == 1.0:
                per = [[val(r, c, s, m) - val(r, c, "real", m) for c in CORPORA] for s in NORMAL]
                mm = [np.mean(p) for p in per]
                means.append(np.mean(mm))
                los.append(min(mm))
                his.append(max(mm))
            else:
                means.append(np.mean([val(r, c, VAR[w], m) - val(r, c, "real", m) for c in CORPORA]))
        ax.plot(W, means, color=accent, lw=2.2, marker="o", ms=6, zorder=3)
        ax.errorbar([1.0], [means[-1]], yerr=[[means[-1] - los[0]], [his[0] - means[-1]]], color=accent, lw=2,
                    capsize=5, zorder=4)
        ax.axhline(0, color=ink, lw=1, ls="--")
        ax.set_title(name, fontsize=11, color=ink)
        ax.set_xticks(W)
        ax.set_xticklabels(["0", "0.25", "0.5", "1\n(default)"])
        ax.grid(axis="y", color="#d0d7de", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes.flat[0].set_ylabel("model minus real music")
    axes.flat[4].set_ylabel("model minus real music")
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.02, 0.62, "x: rhythm-discriminative reward weight\n(GAPT 7 sets; 0 / 0.25 / 0.5 one seed,\n"
                       "1 = mean of seeds 42-44, bar = their range)\n\nthin grey: one corpus each (7)\n"
                       "blue: mean over corpora\ndashed: real music", fontsize=10, color=ink, va="top")
    fig.suptitle("Lowering the rhythm-discriminative weight: distance from real music", fontsize=12, color=ink)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print("wrote", MD, FIG)


if __name__ == "__main__":
    main()
