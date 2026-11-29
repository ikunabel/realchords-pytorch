#!/usr/bin/env python3
"""Rare-harmony probe: tables and figure from the reward half (rare_harmony_probe.py) and the policy half
(rare_harmony_policy.py, one JSON per model) (journal/experiments/REWARD_PROBE.md, "Rare harmony", 2026-11-30).

Inputs (the newest file of each pattern in logs/eval/reward_probe/):
  rare_harmony_7sets_all7_*.json, rare_harmony_hooktheory_hooktheory_*.json   reward score change, edited - real
  rare_harmony_policy_*.json (one per model; each with the same songs and the same "Real" reference)
Writes logs/eval/reward_probe/rare_harmony_summary.md and journal/experiments/figures/rare_harmony.png
(left: pooled shares of extended / non-triad / non-diatonic chord frames, real vs the five models; right: non-triad
share per corpus, real vs the 7-set MLE and GAPT).

    python scripts/eval/rare_harmony_summary.py
"""
import glob
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = REPO / "logs/eval/reward_probe"
MD = D / "rare_harmony_summary.md"
FIG = REPO / "journal/experiments/figures/rare_harmony.png"
CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
SHORT = {"hooktheory": "Hooktheory", "pop909": "POP909", "emopia_plus": "EMOPIA+", "nottingham": "Nottingham",
         "wikifonia": "Wikifonia", "chord_melody_dataset": "CMD", "jazzmus": "JAZZMUS"}
MODELS = ["Online MLE", "ReaLchords", "GAPT", "Online MLE 7 datasets", "GAPT 7 datasets"]
KEYS = [("extended", "extended"), ("non_triad", "non-triad"), ("slash", "slash"), ("nondiatonic", "non-diatonic*"),
        ("distinct", "distinct chords")]


def newest(pat):
    fs = sorted(glob.glob(str(D / pat)))
    assert fs, pat
    return Path(fs[-1])


def fmt(x):
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def main():
    lines = ["# Rare harmony", ""]
    # reward half
    for fam, pat in (("7-set", "rare_harmony_7sets_all7_*.json"), ("Hooktheory", "rare_harmony_hooktheory_hooktheory_*.json")):
        p = newest(pat)
        r = json.loads(p.read_text())
        lines += [f"## Reward models, {fam} family (`{p.name}`)", "",
                  "Score change edited - real (negative = the real, richer / borrowed harmony scores higher); "
                  "'at equal fit' = intercept of score change ~ note-in-chord change (> 0 = prefers the plainer "
                  "version beyond fit). Rhythm models: exactly 0 (they do not see chord identity).", "",
                  "| edit | songs | chord frames changed | note-in-chord change | contrastive | at equal fit | "
                  "discriminative | at equal fit |", "|---|---|---|---|---|---|---|---|"]
        for v, row in r["variants"].items():
            k = row["kinds"]
            cells = []
            for kind in ("contrastive", "discriminative"):
                x, bf = k[kind], k[kind]["beyond_fit"]
                cells += [f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]",
                          f"{bf['intercept']:+.4f} [{bf['lo']:+.4f}, {bf['hi']:+.4f}]"]
            lines.append(f"| {v} | {row['n_songs']} | {row['frames_changed']:.1%} | {row['nic_change']['mean']:+.3f} | "
                         + " | ".join(cells) + " |")
        lines.append("")
    # policy half
    runs = {}
    for p in sorted(glob.glob(str(D / "rare_harmony_policy_*.json"))):
        r = json.loads(Path(p).read_text())
        for m in r["summary"]:
            if m != "Real":
                runs[m] = (Path(p).name, r)
    songs = {tuple(r["songs"]) for _, r in runs.values()}
    assert len(songs) == 1, "policy runs scored different songs"
    real = next(iter(runs.values()))[1]["summary"]["Real"]
    lines += ["## Policies (free run against the real melody, beats 9-32, 2 seeds)", "",
              f"{len(next(iter(songs)))} songs (all 7 corpora; Hooktheory {real['by_corpus']['hooktheory']['extended'][3]}). "
              "Share of sounding chord frames; * non-diatonic only on Hooktheory songs with one annotated key. "
              "95% bootstrap intervals over songs. Files: " + ", ".join(f"`{runs[m][0]}`" for m in MODELS), "",
              "| source | " + " | ".join(n for _, n in KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for lab in ["Real"] + MODELS:
        s = real if lab == "Real" else runs[lab][1]["summary"][lab]
        lines.append(f"| {lab} | " + " | ".join(fmt(s["pooled"][k]) for k, _ in KEYS) + " |")
    lines += ["", "Non-triad share per corpus (real / Online MLE 7 datasets / GAPT 7 datasets; songs):", "",
              "| corpus | songs | real | MLE 7 | GAPT 7 | MLE (HT) | ReaLchords | GAPT (HT) |", "|---|---|---|---|---|---|---|---|"]
    for c in CORPORA:
        g = lambda lab: (real if lab == "Real" else runs[lab][1]["summary"][lab])["by_corpus"][c]["non_triad"][0]  # noqa: E731
        lines.append(f"| {SHORT[c]} | {real['by_corpus'][c]['non_triad'][3]} | {g('Real'):.3f} | "
                     f"{g('Online MLE 7 datasets'):.3f} | {g('GAPT 7 datasets'):.3f} | {g('Online MLE'):.3f} | "
                     f"{g('ReaLchords'):.3f} | {g('GAPT'):.3f} |")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    ink, grid = "#1f2328", "#d0d7de"
    col = {"Real": "#1f2328", "Online MLE": "#9ec5e8", "ReaLchords": "#e8a33d", "GAPT": "#d1495b",
           "Online MLE 7 datasets": "#2f6fbd", "GAPT 7 datasets": "#7a1f2b"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.4]})
    srcs = ["Real"] + MODELS
    ks = [("extended", "extended"), ("non_triad", "non-triad"), ("nondiatonic", "non-diatonic\n(Hooktheory, keyed)")]
    w = 0.13
    for i, lab in enumerate(srcs):
        s = real if lab == "Real" else runs[lab][1]["summary"][lab]
        xs = np.arange(len(ks)) + (i - 2.5) * w
        ys = [s["pooled"][k][0] for k, _ in ks]
        err = [[s["pooled"][k][0] - s["pooled"][k][1] for k, _ in ks], [s["pooled"][k][2] - s["pooled"][k][0] for k, _ in ks]]
        a.bar(xs, ys, w * 0.9, color=col[lab], label=lab, yerr=err, ecolor="#57606a", capsize=2, lw=0)
    a.set_xticks(np.arange(len(ks)))
    a.set_xticklabels([n for _, n in ks])
    a.set_ylabel("share of chord frames")
    a.set_title("All songs pooled (1,554; 78% Hooktheory)", fontsize=11, color=ink)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    a.grid(axis="y", color=grid, lw=0.6)
    xs = np.arange(len(CORPORA))
    for lab, mk, off in (("Real", "o", -0.2), ("Online MLE 7 datasets", "s", 0.0), ("GAPT 7 datasets", "D", 0.2)):
        s = real if lab == "Real" else runs[lab][1]["summary"][lab]
        v = [s["by_corpus"][c]["non_triad"] for c in CORPORA]
        b.errorbar(xs + off, [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], fmt=mk,
                   color=col[lab], ms=7, capsize=3, label=lab, lw=1.2)
    b.set_xticks(xs)
    b.set_xticklabels([f"{SHORT[c]}\n(n={real['by_corpus'][c]['non_triad'][3]})" for c in CORPORA], fontsize=9)
    b.set_ylabel("non-triad share of chord frames")
    b.set_title("Non-triad chords per corpus: real vs the 7-set models", fontsize=11, color=ink)
    b.legend(frameon=False, fontsize=9, loc="upper left")
    b.grid(axis="y", color=grid, lw=0.6)
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.savefig(FIG, dpi=150)
    print("wrote", MD, FIG)


if __name__ == "__main__":
    main()
