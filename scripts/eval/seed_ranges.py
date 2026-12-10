#!/usr/bin/env python3
"""RL component variants over seeds 42-44 (journal/experiments/RL_COMPONENTS_7SETS.md, "Seeds 43 and 44", 2026-12-10).

Per variant and seed: the mean over the 7 corpora of (model - real) for each metric of ablation_compare.py, the share
of one-beat chords, and the sync EMD (eval run's means.json). Seed 42 comes from the earlier comparisons over the same
windows, seeds 43/44 from the new eval roots (references linked in by link_eval_refs.py). For each variant: the three
values, their range, and whether the range overlaps the GAPT seeds' range.

    python scripts/eval/seed_ranges.py --out logs/eval/rl_components/seed_ranges \
        --fig journal/experiments/figures/rl_components_seeds.png
Writes <out>.json and <out>.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

EV = Path("logs/eval/rl_components")
CE = Path("logs/custom_eval")
# comparison json -> eval root it was computed from
SRC42 = {"rl_components": CE / "rl_components_7sets", "kd_loss": CE / "rl_components_7sets_kdloss",
         "followup": CE / "rl_components_7sets_followup"}
VARIANTS = {  # variant -> comparison json holding seed 42
    "realchords": "rl_components", "rewards_only": "rl_components", "kd_harmony": "rl_components",
    "kd_rhythm": "rl_components", "kd_only": "rl_components", "kd_loss_b0p1": "kd_loss", "kd_loss_b1p0": "kd_loss",
    "realchords_kdloss_b1p0": "followup", "gapt_kdloss_b1p0": "followup", "kd_only_sampledkl_b0p001": "followup",
    "kd_only_sampledkl_b0p05": "followup"}
LABEL = {"gapt": "GAPT", "mle": "MLE (seed 42 only)", "realchords": "ReaLchords (KD as reward + rewards)",
         "rewards_only": "rewards only", "kd_harmony": "KD + harmony rewards", "kd_rhythm": "KD + rhythm rewards",
         "kd_only": "KD only (as reward)", "kd_loss_b0p1": "KD as loss 0.1", "kd_loss_b1p0": "KD as loss 1.0",
         "realchords_kdloss_b1p0": "ReaLchords + KD loss 1.0", "gapt_kdloss_b1p0": "GAPT + KD loss 1.0",
         "kd_only_sampledkl_b0p001": "KD only, sampled KL 0.001", "kd_only_sampledkl_b0p05": "KD only, sampled KL 0.05"}
KEYS = ["note_in_chord", "complexity", "changes_per_bar", "duration_entropy", "density_coupling"]


def v(x):
    return x[0] if isinstance(x, list) else x


def row(cmp, root, m):
    corpora = list(cmp)
    out = {}
    for k in KEYS:
        d = [v(cmp[c][m][k]) - v(cmp[c]["real"][k]) for c in corpora]
        d = [x for x in d if x is not None and not np.isnan(x)]
        out[k] = float(np.mean(d)) if d else float("nan")
    out["one_beat_share"] = float(np.mean([cmp[c][m]["duration_share"]["4"] for c in corpora]))
    se = [json.load(open(root / c / "means.json"))["models"][m]["sync_emd_vs_gt"] for c in corpora]
    out["sync_emd"] = float("nan") if any(x is None for x in se) else float(np.mean(se))  # None: no chord onsets
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=EV / "seed_ranges")
    ap.add_argument("--seed43", type=Path, default=EV / "seed43.json")
    ap.add_argument("--seed44", type=Path, default=EV / "seed44.json")
    ap.add_argument("--fig", type=Path, default=None)
    a = ap.parse_args()
    cmp = {k: json.load(open(EV / f"{k}.json")) for k in SRC42}
    new = {43: (json.load(open(a.seed43)), CE / "rl_components_7sets_seed43"),
           44: (json.load(open(a.seed44)), CE / "rl_components_7sets_seed44")}
    res = {"gapt": {s: row(cmp["rl_components"], SRC42["rl_components"], f"gapt_s{s}") for s in (42, 43, 44)},
           "mle": {42: row(cmp["rl_components"], SRC42["rl_components"], "mle_s42")}}
    real_cpb = float(np.mean([v(cmp["rl_components"][c]["real"]["changes_per_bar"]) for c in cmp["rl_components"]]))
    for var, src in VARIANTS.items():
        res[var] = {42: row(cmp[src], SRC42[src], f"{var}_s42")}
        for s, (c, root) in new.items():
            res[var][s] = row(c, root, f"{var}_s{s}")
    summ = {}
    for var, seeds in res.items():
        summ[var] = {}
        for k in KEYS + ["one_beat_share", "sync_emd"]:
            vals = [seeds[s][k] for s in sorted(seeds)]
            ok = [x for x in vals if not np.isnan(x)] or [float("nan")]
            g = [res["gapt"][s][k] for s in (42, 43, 44)]
            summ[var][k] = {"values": vals, "range": [min(ok), max(ok)],
                            "overlaps_gapt_range": bool(max(ok) >= min(g) and min(ok) <= max(g))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"real_changes_per_bar": real_cpb, "per_seed": {k: {str(s): x for s, x in d.items()} for k, d in res.items()},
               "summary": summ}, open(a.out.with_suffix(".json"), "w"), indent=1)
    cols = KEYS + ["one_beat_share", "sync_emd"]
    L = ["# RL component variants over seeds 42 / 43 / 44 (mean over the 7 corpora)", "",
         "Model minus real, except one-beat share (real 0.09) and sync EMD. Cells: seed 42 / 43 / 44. "
         "* = the variant's range overlaps the GAPT seeds' range.", "",
         "| variant | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for var in ["gapt", "mle"] + list(VARIANTS):
        cells = []
        for k in cols:
            s = summ[var][k]
            f = "{:.2f}" if k in ("one_beat_share", "sync_emd") else "{:+.3f}"
            cells.append(" / ".join("n/a" if np.isnan(x) else f.format(x) for x in s["values"]) + ("*" if s["overlaps_gapt_range"] and
                                                                          var != "gapt" else ""))
        L.append(f"| {LABEL[var]} | " + " | ".join(cells) + " |")
    open(a.out.with_suffix(".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if a.fig:
        figure(res, a.fig)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["mle", "gapt", "realchords", "rewards_only", "kd_harmony", "kd_rhythm", "kd_only",
             "kd_only_sampledkl_b0p001", "kd_only_sampledkl_b0p05", "kd_loss_b0p1", "kd_loss_b1p0",
             "realchords_kdloss_b1p0", "gapt_kdloss_b1p0"]
    panels = [("note_in_chord", "note-in-chord (model - real)", 0.0), ("changes_per_bar", "changes per bar (model - real)", 0.0),
              ("density_coupling", "density coupling (model - real)", 0.0), ("one_beat_share", "share of one-beat chords", 0.09)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), sharey=True)
    y = list(range(len(order)))[::-1]
    for ax, (k, title, ref) in zip(axes, panels):
        g = [res["gapt"][s][k] for s in (42, 43, 44)]
        ax.axvspan(min(g), max(g), color="#c2453b", alpha=0.15, lw=0)
        ax.axvline(ref, color="black", lw=1, ls="--")
        for yi, var in zip(y, order):
            vals = [res[var][s][k] for s in sorted(res[var])]
            col = "#3b8a4a" if "loss" in var else ("#c2453b" if var == "gapt" else "#555555")
            ax.scatter(vals, [yi] * len(vals), s=22, color=col, zorder=3)
            ok = [x for x in vals if not np.isnan(x)]
            if len(ok) > 1:
                ax.plot([min(ok), max(ok)], [yi, yi], color=col, lw=1, zorder=2)
            if len(ok) < len(vals):
                ax.annotate("1 seed n/a", (max(ok) if ok else ref, yi), xytext=(4, 3), textcoords="offset points",
                            fontsize=6, color="#555555")
        ax.set_title(title, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[v] for v in order], fontsize=8)
    fig.suptitle("RL component variants, seeds 42-44 (dots; mean over 7 corpora). Shaded: GAPT seed range; "
                 "dashed: real music", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    main()
