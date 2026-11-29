#!/usr/bin/env python3
"""Tables and figure of the melody-agent quality check (scripts/eval/melody_agent_quality.py;
journal/experiments/MELODY_AGENT_QUALITY.md).

Pooled means with 95% bootstrap intervals (as saved by the script) and per-corpus means for Real / Melody MLE / Melody
GAPT; figure: six metrics as small multiples, one dot per model and corpus, pooled mean as a bar.

    python scripts/eval/melody_quality_summary.py logs/eval/melody_agent_quality/melody_quality_<stamp>.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
path = Path(sys.argv[1])
d = json.load(open(path))
S, BC = d["summary"], d["by_corpus"]
MODELS = list(next(iter(BC.values())))
METRICS = list(next(iter(S.values()))) if isinstance(next(iter(S.values())), dict) else None


def pooled(model, k):
    v = S[model][k] if model in S else S[k][model]
    return v if isinstance(v, (list, tuple)) else [v["mean"], v["lo"], v["hi"]]


keys = list(BC[next(iter(BC))][MODELS[0]])
lines = [f"# {path.name}: {len(d['songs'])} songs ({', '.join(BC)}), seeds {d['args'].get('seeds')}", "",
         "| metric | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
for k in keys:
    lines.append(f"| {k} | " + " | ".join(
        "{:.3f} [{:.3f}, {:.3f}]".format(*pooled(m, k)) for m in MODELS) + " |")
lines += ["", "Per corpus (Real / Melody MLE / Melody GAPT):", "", "| metric | " + " | ".join(BC) + " |",
          "|---|" + "---|" * len(BC)]
for k in keys:
    lines.append(f"| {k} | " + " | ".join(" / ".join(f"{BC[c][m][k]:.2f}" for m in MODELS) for c in BC) + " |")
lines.append("| n songs | " + " | ".join(str(sum(s.startswith(c) for s in d["songs"])) for c in BC) + " |")
txt = "\n".join(lines) + "\n"
out = path.with_name(path.stem + "_summary.md")
out.write_text(txt)
print(txt)

SHOW = [("note_in_chord", "note-in-chord"), ("onsets_per_bar", "onsets per bar"), ("silence", "silence share"),
        ("dur_entropy", "note-duration entropy"), ("leap_share", "leap share"), ("pitch_range", "pitch range (semitones)")]
COL = {"Real": "#222222", "Melody MLE": "#3d6fb0", "Melody GAPT": "#c2453b"}
fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), dpi=150)
for ax, (k, title) in zip(axes.flat, SHOW):
    for i, m in enumerate(MODELS):
        mu, lo, hi = pooled(m, k)
        ax.bar(i, mu, color=COL.get(m), alpha=0.25, width=0.6)
        ax.plot([i, i], [lo, hi], color=COL.get(m), lw=2)
        ax.plot([i - 0.12 + 0.08 * j for j in range(len(BC))], [BC[c][m][k] for c in BC], "o", ms=3.5,
                color=COL.get(m))
    ax.set_xticks(range(len(MODELS)), [m.replace("Melody ", "") for m in MODELS])
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
fig.suptitle(f"Melody agents free-running against real chords ({len(d['songs'])} songs; bar = pooled mean, "
             f"dots = {', '.join(BC)})", fontsize=9)
fig.tight_layout()
png = REPO / "journal/experiments/figures/melody_agent_quality.png"
fig.savefig(png)
print("wrote", out, "and", png)
