#!/usr/bin/env python3
"""Tables and figure of the over-alignment and key probe (scripts/eval/reward_overalign_probe.py;
journal/experiments/REWARD_PROBE.md, "Over-alignment and key test").

Part O: score change (edited - real) per variant and reward type (mean of the family's seeds, 95% bootstrap over songs,
share of songs up), with the chord changes per bar of each variant. Part K: AUC and d' per harmony model against
different-key and same-key negatives. Figure: Part O as a dot plot, one panel per family.

    python scripts/eval/overalign_summary.py logs/eval/reward_probe/overalign_hooktheory_*.json logs/eval/reward_probe/overalign_7sets_*.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KINDS = ["contrastive", "discriminative", "contrastive_rhythm", "discriminative_rhythm"]
LABEL = {"contrastive": "harmony C", "discriminative": "harmony D", "contrastive_rhythm": "rhythm C",
         "discriminative_rhythm": "rhythm D"}
COLORS = {"contrastive": "#3d6fb0", "discriminative": "#7b3fa0", "contrastive_rhythm": "#d08a2a",
          "discriminative_rhythm": "#c2453b"}
VNAME = {"restrike_melon_p25": "re-strike at 25% of melody onsets", "restrike_melon_p50": "... 50%",
         "restrike_melon_p100": "... 100%", "restrike_melon_offbeat": "... only off-beat melody onsets",
         "follow_melon": "change chord at melody onsets (fit)", "restrike_beat": "re-strike every beat",
         "restrike_8th": "re-strike every eighth"}

lines, data = [], []
for path in map(Path, sys.argv[1:]):
    d = json.load(open(path))
    fam = d["args"]["family"]
    O, K = d["O"], d["K"]
    cpb = O["changes_per_bar"]
    data.append((fam, O, cpb))
    lines += [f"# {path.name}: {fam} family, {O['n_songs']} songs ({', '.join(d['args']['dataset'])}), "
              f"{d['args']['frames']} frames", "",
              f"Chord changes per bar of the real songs: {cpb['real']:.2f}", "",
              "| edit | changes per bar | " + " | ".join(LABEL[k] for k in KINDS) + " |", "|---|---|" + "---|" * 4]
    for v, row in O["table"].items():
        name = v[2:]
        lines.append(f"| {VNAME[name]} | {cpb[name]:.2f} | " + " | ".join(
            f"{row[k]['mean']:+.3f} [{row[k]['lo']:+.3f}, {row[k]['hi']:+.3f}], {100 * row[k]['share_up']:.0f}% up"
            for k in KINDS) + " |")
    lines += ["", f"Mean score of the real songs: " + ", ".join(f"{r} {s:.3f}" for r, s in O["mean_real"].items()), "",
              f"Key test: {K['n_songs']} Hooktheory sections, {K['neg_same_per_song']:.1f} same-key and "
              f"{K['neg_diff_per_song']:.1f} different-key negatives per section", "",
              "| model | AUC different key | d' different key | AUC same key | d' same key |", "|---|---|---|---|---|"]
    for r, v in K["table"].items():
        lines.append(f"| {r} ({v['kind']}) | {v['diff_key']['auc']:.3f} | {v['diff_key']['d_prime']:.2f} | "
                     f"{v['same_key']['auc']:.3f} | {v['same_key']['d_prime']:.2f} |")
    lines.append("")
txt = "\n".join(lines)
out = REPO / "logs/eval/reward_probe/overalign_summary.md"
out.write_text(txt)
print(txt)

fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 4.2), dpi=150, sharey=True, sharex=True)
axes = axes if len(data) > 1 else [axes]
for ax, (fam, O, cpb) in zip(axes, data):
    order = [v for v in VNAME if f"O/{v}" in O["table"]]
    for j, k in enumerate(KINDS):
        for i, v in enumerate(order):
            r = O["table"][f"O/{v}"][k]
            y = i + (j - 1.5) * 0.17
            ax.plot([r["lo"], r["hi"]], [y, y], color=COLORS[k], lw=2)
            ax.plot(r["mean"], y, "o", ms=5, color=COLORS[k], label=LABEL[k] if i == 0 else None)
    ax.axvline(0, color="#222", lw=0.8)
    ax.set_yticks(range(len(order)), [f"{VNAME[v]} ({cpb[v]:.1f}/bar)" for v in order], fontsize=8)
    ax.set_xlabel("reward score change, edited - real")
    ax.set_title(f"{fam} reward models ({O['n_songs']} songs; real {cpb['real']:.2f} changes/bar)", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].invert_yaxis()  # shared y: invert once
axes[0].legend(fontsize=8, frameon=False, loc="lower left")
fig.tight_layout()
png = REPO / "journal/experiments/figures/overalign_probe.png"
fig.savefig(png)
print("wrote", out, "and", png)
