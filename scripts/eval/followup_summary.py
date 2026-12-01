#!/usr/bin/env python3
"""Compact summary of an ablation_compare.py output: per model, the mean over the 7 corpora of (model - real) for each
metric, the share of chord segments lasting one beat / two beats / one bar, and the sync EMD from the eval run's
means.json (journal/experiments/RL_COMPONENTS_7SETS.md, follow-ups, 2026-12-01).
    python scripts/eval/followup_summary.py --cmp logs/eval/rl_components/followup_b0p001.json \
        --root logs/custom_eval/rl_components_7sets_followup_b0p001 --out logs/eval/rl_components/followup_b0p001_summary
Writes <out>.json and <out>.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["note_in_chord", "complexity", "changes_per_bar", "on_beat_share", "duration_entropy", "fifth_share",
        "density_coupling"]
DUR = {"one beat": "4", "two beats": "8", "one bar": "16"}   # segment length in frames (4 frames per beat, 4/4)


def v(x):
    return x[0] if isinstance(x, list) else x   # ablation_compare stores [value, ci_low, ci_high] or a bare value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = json.load(open(a.cmp))
    corpora = list(r)
    models = ["real"] + [m for m in r[corpora[0]] if m not in ("windows", "real", "verdict")]
    res = {}
    for m in models:
        row = {}
        if m != "real":
            for k in KEYS:
                d = [v(r[c][m][k]) - v(r[c]["real"][k]) for c in corpora]
                d = [x for x in d if not np.isnan(x)]   # density coupling is undefined if a model never varies
                row[k] = {"mean_minus_real": float(np.mean(d)), "corpora": len(d)}
            row["sync_emd"] = float(np.mean([json.load(open(a.root / c / "means.json"))["models"][m]["sync_emd_vs_gt"]
                                             for c in corpora]))
        row["duration_share"] = {n: float(np.mean([r[c][m]["duration_share"][f] for c in corpora]))
                                 for n, f in DUR.items()}
        res[m] = row
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out.with_suffix(".json"), "w"), indent=1)
    lines = [f"# Summary of `{a.cmp}`", "",
             "Mean over the 7 corpora of (model - real); duration shares and sync EMD are means over the corpora.", "",
             "| model | " + " | ".join(KEYS) + " | sync EMD | " + " | ".join(DUR) + " |",
             "|---" * (len(KEYS) + 2 + len(DUR)) + "|"]
    for m in models:
        row = res[m]
        cells = ["" if m == "real" else f"{row[k]['mean_minus_real']:+.3f}" for k in KEYS]
        cells.append("" if m == "real" else f"{row['sync_emd']:.3f}")
        cells += [f"{row['duration_share'][n]:.2f}" for n in DUR]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    open(a.out.with_suffix(".md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
