#!/usr/bin/env python3
"""Q9 summary: tables and figure from logs/custom_eval/gapt_ownrewards_grid.json (gapt_ownrewards_grid.py)
(journal/experiments/SHARED_REWARD_MODELS.md, "Whole grid with own reward models", 2026-11-30).

Writes logs/custom_eval/gapt_ownrewards_grid_summary.md:
  - per family: cells (corpus x metric) where own - shared has an interval below 0 (own closer to real music), above 0
    (own farther), or containing 0
  - the same per metric over all families and corpora
  - seed check (from the per-seed file): cells where the three own seeds and the three shared seeds do not overlap
    (all own seeds closer to real music, or all farther), per family and per metric
  - the leave-one-out damage (held-out model - 7sets, distance from real music) with shared and with own reward models
    on each family's held-out corpus, with intervals
and journal/experiments/figures/ownrewards_grid_damage.png (one panel per metric; per held-out row the damage with
shared and with own reward models, 95% intervals).

    python scripts/eval/custom_eval/gapt_ownrewards_grid_summary.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
IN = REPO / "logs/custom_eval/gapt_ownrewards_grid.json"
PS = REPO / "logs/custom_eval/gapt_ownrewards_grid_per_seed.json"   # gapt_ownrewards_grid.py --per_seed_out
MD = REPO / "logs/custom_eval/gapt_ownrewards_grid_summary.md"
FIG = REPO / "journal/experiments/figures/ownrewards_grid_damage.png"
M = ["note-in-chord", "chord complexity", "chord duration entropy", "sync EMD", "root-motion EMD", "chord placement TV"]
SHORT = {"hooktheory": "Hooktheory", "pop909": "POP909", "emopia_plus": "EMOPIA+", "nottingham": "Nottingham",
         "wikifonia": "Wikifonia", "chord_melody_dataset": "CMD", "jazzmus": "JAZZMUS"}


def fam_label(f):
    return "HT-only" if f == "hooktheory_only" else "no-" + SHORT[f[len("7sets_no_"):]]


def sign(x):
    lo, hi = x["ci95"]
    if not np.isfinite(x["estimate"]):
        return None
    return "closer" if hi < 0 else "farther" if lo > 0 else "unclear"


def main():
    r = json.loads(IN.read_text())["corpora"]
    fams = list(r["hooktheory"]["own - shared"])
    lines = ["# Own vs shared reward models over the whole leave-one-out grid (Q9)", "",
             f"Source `{IN.relative_to(REPO)}` ({json.loads(IN.read_text())['boot']} bootstrap resamples of windows). "
             "own - shared = difference in distance from real music, mean over seeds 42-44; closer = interval below 0.", "",
             "## own - shared, cells per family (7 corpora x 6 metrics; Nottingham has no chord placement)", "",
             "| family | own closer | own farther | unclear |", "|---|---|---|---|"]
    for f in fams:
        cnt = {"closer": 0, "farther": 0, "unclear": 0}
        for c in r:
            for m in M:
                s = sign(r[c]["own - shared"][f][m])
                if s:
                    cnt[s] += 1
        lines.append(f"| {fam_label(f)} | {cnt['closer']} | {cnt['farther']} | {cnt['unclear']} |")
    lines += ["", "## own - shared, cells per metric (8 families x 7 corpora)", "",
              "| metric | own closer | own farther | unclear |", "|---|---|---|---|"]
    for m in M:
        cnt = {"closer": 0, "farther": 0, "unclear": 0}
        for c in r:
            for f in fams:
                s = sign(r[c]["own - shared"][f][m])
                if s:
                    cnt[s] += 1
        lines.append(f"| {m} | {cnt['closer']} | {cnt['farther']} | {cnt['unclear']} |")
    ps = json.loads(PS.read_text())

    def seed_sep(c, f, m):
        o, sh = ps[c][f"own:{f}"][m], ps[c][f"shared:{f}"][m]
        if not all(np.isfinite(o + sh)):
            return None
        return "closer" if max(o) < min(sh) else "farther" if min(o) > max(sh) else "overlap"

    lines += ["", f"## Seed check (`{PS.relative_to(REPO)}`): own and shared seed ranges do not overlap", "",
              "| family | all own seeds closer | all own seeds farther | ranges overlap |", "|---|---|---|---|"]
    for f in fams:
        cnt = {"closer": 0, "farther": 0, "overlap": 0}
        for c in r:
            for m in M:
                x = seed_sep(c, f, m)
                if x:
                    cnt[x] += 1
        lines.append(f"| {fam_label(f)} | {cnt['closer']} | {cnt['farther']} | {cnt['overlap']} |")
    lines += ["", "| metric | all own seeds closer | all own seeds farther | ranges overlap |", "|---|---|---|---|"]
    for m in M:
        cnt = {"closer": 0, "farther": 0, "overlap": 0}
        for c in r:
            for f in fams:
                x = seed_sep(c, f, m)
                if x:
                    cnt[x] += 1
        lines.append(f"| {m} | {cnt['closer']} | {cnt['farther']} | {cnt['overlap']} |")
    lines += ["", "## Leave-one-out damage on the held-out corpus: shared -> own (held-out - 7sets, distance from real)", "",
              "| held-out corpus | family | " + " | ".join(M) + " |", "|---|---|" + "---|" * len(M)]
    rows = []
    for c, v in r.items():
        for f, d in v["damage"].items():
            rows.append((c, f, d))
            lines.append(f"| {SHORT[c]} | {fam_label(f)} | " + " | ".join(
                f"{d['shared'][m]['estimate']:+.3f} -> {d['own'][m]['estimate']:+.3f}" for m in M) + " |")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    ink, grid, c_sh, c_own = "#1f2328", "#d0d7de", "#8c959f", "#2f6fbd"
    fig, axes = plt.subplots(1, 6, figsize=(16, 5.6), sharey=True, constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    labels = [f"{SHORT[c]} ({fam_label(f)})" for c, f, _ in rows]
    for ax, m in zip(axes, M):
        for (c, f, d), yy in zip(rows, y):
            for key, col, off in (("shared", c_sh, 0.15), ("own", c_own, -0.15)):
                x = d[key][m]
                if not np.isfinite(x["estimate"]):
                    continue
                ax.errorbar(x["estimate"], yy + off, xerr=[[x["estimate"] - x["ci95"][0]], [x["ci95"][1] - x["estimate"]]],
                            fmt="o", color=col, ms=5, capsize=2, lw=1.2,
                            label=("shared 7-set reward models" if key == "shared" else "own reward models")
                            if yy == y[0] else None)
        ax.axvline(0, color=ink, lw=1, ls="--")
        ax.set_title(m, fontsize=10.5, color=ink)
        ax.grid(axis="x", color=grid, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.06))
    fig.supxlabel("leave-one-out damage: held-out model minus 7sets, distance from real music (> 0 = held-out farther)",
                  fontsize=10, color=ink)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print("wrote", MD, FIG)


if __name__ == "__main__":
    main()
