#!/usr/bin/env python3
"""Tables and figure of the off-beat forcing test (scripts/eval/offbeat_force.py; journal/experiments/OFFBEAT_FORCE.md).

Reads the summary block offbeat_force.py saved (means and paired differences condition - none, 95% bootstrap over songs)
and prints markdown tables; plots chord changes per bar in beats 18-21 (right after the forced chord) and 29-32 (three
bars later) per model and condition.

    python scripts/eval/offbeat_summary.py logs/eval/offbeat_force/offbeat_<tag>_<stamp>.json [...]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONDS = ["none", "on+0", "on+1", "on+2", "on+3"]
COLORS = {"Online MLE": "#7a8597", "ReaLchords": "#d08a2a", "GAPT": "#c2453b", "Online MLE 7 datasets": "#3d6fb0",
          "GAPT 7 datasets": "#7b3fa0"}
HT = {"Online MLE", "ReaLchords", "GAPT"}


def f(x, sign=False):
    return (f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]" if sign else f"{x[0]:.2f}")


for path in map(Path, sys.argv[1:]):
    d = json.load(open(path))
    s = d["summary"]
    n = len(d["songs"])
    lines = [f"# {path.name}: {n} songs ({', '.join(d['args']['datasets'])}), seeds {d['args']['seeds']}", ""]
    lines += ["## Chord changes per bar, beats 18-32 / 18-21 / 29-32 (none, then each forced condition)", "",
              "| model | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for m in s:
        lines.append(f"| {m} | " + " | ".join(
            f"{s[m][c]['changes_per_bar'][0]:.2f} / {s[m][c]['changes_per_bar_18_21'][0]:.2f} / "
            f"{s[m][c]['changes_per_bar_29_32'][0]:.2f}" for c in CONDS) + " |")
    for key, title in (("changes_per_bar_29_32", "Lasting change: changes per bar in beats 29-32, condition - none"),
                       ("changes_per_bar_18_21", "Local change: changes per bar in beats 18-21, condition - none"),
                       ("on_beat_share", "On-beat share of changes, beats 18-32, condition - none"),
                       ("phase_share_2", "Echo: share of changes on the 'and' (phase 2), beats 18-32, condition - none"),
                       ("next_beat_change", "Change on the next beat (frame 68), condition - none"),
                       ("nic_18_32", "Note-in-chord beats 18-32, condition - none")):
        lines += ["", f"## {title}", "", "| model | on+0 | on+1 | on+2 | on+3 |", "|---|---|---|---|---|"]
        for m in s:
            lines.append(f"| {m} | " + " | ".join(f(s[m][f'{c} - none'][key], True) for c in CONDS[1:]) + " |")
    lines += ["", "## Forced chord re-strikes the sounding chord (share) / another change in the same beat", "",
              "| model | on+0 | on+1 | on+2 | on+3 |", "|---|---|---|---|---|"]
    for m in s:
        lines.append(f"| {m} | " + " | ".join(
            f"{s[m][c]['restrike'][0]:.2f} / {s[m][c]['same_beat_change'][0]:.2f}" for c in CONDS[1:]) + " |")
    txt = "\n".join(lines) + "\n"
    out = path.with_name(path.stem + "_summary.md")
    out.write_text(txt)
    print(txt)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150, sharey=True)
    for ax, key, title in zip(axes, ("changes_per_bar_18_21", "changes_per_bar_29_32"),
                              ("beats 18-21 (right after the forced chord)", "beats 29-32 (three bars later)")):
        for m in s:
            y = [s[m][c][key][0] for c in CONDS]
            lo = [s[m][c][key][1] for c in CONDS]
            hi = [s[m][c][key][2] for c in CONDS]
            ax.plot(range(len(CONDS)), y, marker="o", ms=5, lw=2, color=COLORS.get(m), ls="--" if m in HT else "-",
                    label=m + (" (Hooktheory)" if m in HT else ""))
            ax.fill_between(range(len(CONDS)), lo, hi, color=COLORS.get(m), alpha=0.15, lw=0)
        ax.set_xticks(range(len(CONDS)), ["none", "on beat\n(+0)", "+1/16", "+1/8", "+3/16"])
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("chord changes per bar")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(f"One chord onset forced at beat 17 + offset; {n} songs ({path.stem.split('_')[1]})", fontsize=10)
    fig.tight_layout()
    png = REPO / "journal/experiments/figures" / (path.stem.rsplit("_", 2)[0] + ".png")
    fig.savefig(png)
    print("wrote", out, "and", png)
