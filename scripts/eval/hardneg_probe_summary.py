#!/usr/bin/env python3
"""Old vs hard-negative rhythm-discriminative reward models (journal/experiments/REWARD_PROBE.md, "Hard negatives",
2026-12-03): over-alignment edits (reward_overalign_probe.py --parts O), the density guard, and the sanity / part A
results of reward_probe.py, side by side. Writes <out>.json, <out>.md and <out>.png.

    python scripts/eval/hardneg_probe_summary.py \
        --overalign_old logs/eval/reward_probe/overalign_7sets_all7_rhythmD_old_20261203_171315.json \
        --overalign_new logs/eval/reward_probe/overalign_7sets_all7_rhythmD_hardneg_20261203_171444.json \
        --probe_old logs/eval/reward_probe/rhythmD_old/reward_probe_7sets_all7_20261203_171355.json \
        --probe_new logs/eval/reward_probe/rhythmD_hardneg/reward_probe_7sets_all7_20261203_171524.json \
        --out logs/eval/reward_probe/hardneg_summary --fig journal/experiments/figures/hardneg_rhythmD.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EDITS = [("restrike_melon_p25", "re-strike at 25% of\nmelody onsets"),
         ("restrike_melon_p50", "... 50%"),
         ("restrike_melon_p100", "... 100%"),
         ("restrike_melon_offbeat", "... off-beat melody\nonsets only"),
         ("restrike_beat", "re-strike\nevery beat"),
         ("restrike_8th", "re-strike\nevery eighth")]
A_ROWS = ["A/follow", "A/follow_offbeat", "A/merge", "dose/1/follow", "dose/2/follow", "dose/4/follow", "dose/8/follow"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("overalign_old", "overalign_new", "probe_old", "probe_new", "out", "fig"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    oa = {t: json.load(open(p))["O"] for t, p in (("old", a.overalign_old), ("new", a.overalign_new))}
    pr = {t: json.load(open(p)) for t, p in (("old", a.probe_old), ("new", a.probe_new))}
    res = {"n_songs": oa["old"]["n_songs"], "changes_per_bar": oa["old"]["changes_per_bar"], "edits": {}, "A": {},
           "density_guard": {t: oa[t]["real_score_vs_changes_per_bar"] for t in oa},
           "mean_real": {t: oa[t]["mean_real"] for t in oa}, "sanity": {t: pr[t]["sanity"] for t in pr}}
    for e, _ in EDITS + [("follow_melon", "")]:
        res["edits"][e] = {t: oa[t]["table"][f"O/{e}"]["discriminative_rhythm"] for t in oa}
    for t in pr:
        tab = pr[t]["A"]["table"] if "table" in pr[t].get("A", {}) else pr[t].get("table", {})
        for r in A_ROWS:
            if r in tab:
                res["A"].setdefault(r, {})[t] = tab[r]["discriminative_rhythm"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out.with_suffix(".json"), "w"), indent=1)

    f = lambda x: f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}], {x['share_up']:.0%} up"
    cpb = res["changes_per_bar"]
    L = [f"# Rhythm-discriminative reward: original vs hard negatives ({res['n_songs']} test songs, 7 corpora)", "",
         "Score change, edited minus real song, mean of the two models; 95% bootstrap CI over songs; share of songs "
         f"where the edit scores higher. Real songs: {cpb['real']:.2f} chord changes per bar.", "",
         "| edit (changes per bar) | original | hard negatives |", "|---|---|---|"]
    for e, lab in EDITS + [("follow_melon", "change to a fitting chord at melody onsets")]:
        L.append(f"| {lab.replace(chr(10), ' ')} ({cpb[e]:.1f}) | {f(res['edits'][e]['old'])} | "
                 f"{f(res['edits'][e]['new'])} |")
    L += ["", "| check | original | hard negatives |", "|---|---|---|"]
    for t_lab, key in (("real > other song's melody", "real_above_other_melody"),
                       ("real > chords delayed 2 frames", "real_above_delayed")):
        L.append(f"| {t_lab} | " + " | ".join(" / ".join(f"{v[key]:.2f}" for v in res["sanity"][t].values())
                                               for t in ("old", "new")) + " |")
    L.append("| mean score on real songs | " + " | ".join(" / ".join(f"{v:.3f}" for v in res["mean_real"][t].values())
                                                       for t in ("old", "new")) + " |")
    L.append("| Spearman(real-song score, its changes per bar) | " + " | ".join(
        " / ".join(f"{v:+.3f}" for v in res["density_guard"][t].values()) for t in ("old", "new")) + " |")
    if res["A"]:
        L += ["", "Part A (one or more chord changes inserted into the real song):", "",
              "| edit | original | hard negatives |", "|---|---|---|"]
        for r, v in res["A"].items():
            L.append(f"| {r} | {f(v['old'])} | {f(v['new'])} |")
    open(a.out.with_suffix(".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = range(len(EDITS))
    w = 0.38
    for j, (t, lab, col) in enumerate((("old", "original (shift, re-pairing)", "#7a7a7a"),
                                       ("new", "hard negatives (+ over-aligned)", "#2b6cb0"))):
        m = [res["edits"][e][t]["mean"] for e, _ in EDITS]
        lo = [res["edits"][e][t]["mean"] - res["edits"][e][t]["lo"] for e, _ in EDITS]
        hi = [res["edits"][e][t]["hi"] - res["edits"][e][t]["mean"] for e, _ in EDITS]
        ax.bar([i + (j - 0.5) * w for i in x], m, w, yerr=[lo, hi], color=col, label=lab, capsize=2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{lab}\n({cpb[e]:.1f}/bar)" for e, lab in EDITS], fontsize=8)
    ax.set_ylabel("score change vs real song")
    ax.set_title(f"Rhythm-discriminative reward on edited real songs (real: {cpb['real']:.2f} changes/bar)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    a.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.fig, dpi=150)
    print("wrote", a.out.with_suffix(".md"), a.fig)


if __name__ == "__main__":
    main()
