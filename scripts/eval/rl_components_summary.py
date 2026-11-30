#!/usr/bin/env python3
"""Q3 / Q4: what distillation and each reward family contribute in RL on the 7 sets, and KD as a loss instead of a
reward. Tables and figure (journal/experiments/RL_COMPONENTS_7SETS.md, 2026-11-30).

Inputs (scripts/eval/ablation_compare.py; scripts/eval/rl_training_curves.py --groups 7sets_components 7sets_kd_loss):
  logs/eval/rl_components/rl_components.json   real, GAPT 7sets seeds 42-44, MLE, KD only, rewards only, KD + harmony,
                                               KD + rhythm, ReaLchords (eval run configs/custom_eval/rl_components_7sets/)
  logs/eval/rl_components/kd_loss.json         real, GAPT s42, MLE, KD only, KD as loss 0.1 / 1.0
                                               (eval run configs/custom_eval/rl_components_7sets_kdloss/, same windows)
  logs/eval/rl_components/training_curves.json first-50 / last-50 step means of the training terms
  logs/eval/rl_components/teacher.json         the offline teacher and the MLE (eval run
                                               configs/custom_eval/rl_components_7sets_teacher/, same windows; 2026-11-30)
  logs/custom_eval/rl_components_7sets{,_kdloss}/pop909/models/*/chords_per_frame.pt   example chord sequences
The KD-as-loss models come from the second eval run; all other models from the first. The MLE and KD only were scored in
both runs: KD only is identical in both (it plays one fixed loop), the MLE differs only by sampling.
Also the sync EMD per model and corpus from each eval run's means.json (added 2026-11-30).
Writes logs/eval/rl_components/rl_components_summary.md and journal/experiments/figures/rl_components.png (per metric:
value minus real music, one grey dot per corpus, the mean over corpora as a bar; GAPT = mean of seeds 42-44 with
their range).

    python scripts/eval/rl_components_summary.py
"""
import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = REPO / "logs/eval/rl_components"
Q3, Q4, TC, TE = D / "rl_components.json", D / "kd_loss.json", D / "training_curves.json", D / "teacher.json"
MD = D / "rl_components_summary.md"
FIG = REPO / "journal/experiments/figures/rl_components.png"
CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
SHORT = {"hooktheory": "Hooktheory", "pop909": "POP909", "emopia_plus": "EMOPIA+", "nottingham": "Nottingham",
         "wikifonia": "Wikifonia", "chord_melody_dataset": "CMD", "jazzmus": "JAZZMUS"}
GAPT = ["gapt_s42", "gapt_s43", "gapt_s44"]
SYNC_RUN = {"q3": "rl_components_7sets", "q4": "rl_components_7sets_kdloss", "te": "rl_components_7sets_teacher"}
# (label, source json, model dir)
MODELS = [("MLE", "q3", "mle_s42"), ("KD only (KD as reward)", "q3", "kd_only_s42"),
          ("rewards only", "q3", "rewards_only_s42"), ("KD + harmony", "q3", "kd_harmony_s42"),
          ("KD + rhythm", "q3", "kd_rhythm_s42"), ("ReaLchords", "q3", "realchords_s42"),
          ("GAPT (s42-44)", "q3", "gapt"), ("KD as loss, 0.1", "q4", "kd_loss_b0p1_s42"),
          ("KD as loss, 1.0", "q4", "kd_loss_b1p0_s42"), ("offline teacher (sees the future)", "te", "teacher")]
METRICS = [("note_in_chord", "note-in-chord"), ("complexity", "chord complexity"),
           ("changes_per_bar", "changes per bar"), ("on_beat_share", "on-beat share"),
           ("duration_entropy", "duration entropy"), ("fifth_share", "single-fifth share"),
           ("density_coupling", "melody-density coupling")]
RUNS = {"MLE": None, "KD only (KD as reward)": "KD only", "rewards only": "rewards only", "KD + harmony": "KD + harmony",
        "KD + rhythm": "KD + rhythm", "ReaLchords": "ReaLchords", "GAPT (s42-44)": "GAPT seed 42",
        "KD as loss, 0.1": "KD as loss, 0.1", "KD as loss, 1.0": "KD as loss, 1.0",
        "offline teacher (sees the future)": None}


def val(r, c, s, m):
    if s == "gapt":
        return float(np.mean([val(r, c, g, m) for g in GAPT]))
    x = r[c][s][m]
    return float(x if m == "density_coupling" else x[0])


def main():
    q = {"q3": json.loads(Q3.read_text()), "q4": json.loads(Q4.read_text()), "te": json.loads(TE.read_text())}
    tc = json.loads(TC.read_text())
    tcr = {**tc["7sets_components"], **tc["7sets_kd_loss"]}
    lines = ["# RL components on the 7 sets (Q3) and KD as a loss (Q4)", "",
             f"Sources: `{Q3.relative_to(REPO)}`, `{Q4.relative_to(REPO)}`, `{TC.relative_to(REPO)}`. "
             "One seed (42) per variant; GAPT seeds 42-44 give the seed range. All test windows of each corpus "
             "(Hooktheory: the first 1,024).", "",
             "## Mean over the 7 corpora of (value - real music)", "",
             "| model | " + " | ".join(n for _, n in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    rows = {}
    for lab, src, s in MODELS:
        r = q[src]
        per = {m: [val(r, c, s, m) - val(r, c, "real", m) for c in CORPORA] for m, _ in METRICS}
        rows[lab] = per
        lines.append(f"| {lab} | " + " | ".join(f"{np.nanmean(per[m]):+.3f}" for m, _ in METRICS) + " |")
    g = {m: [np.nanmean([val(q['q3'], c, s, m) - val(q['q3'], c, 'real', m) for c in CORPORA]) for s in GAPT]
         for m, _ in METRICS}
    lines.append("| GAPT seed range | " + " | ".join(f"{min(g[m]):+.3f} to {max(g[m]):+.3f}" for m, _ in METRICS) + " |")
    lines += ["", "Real music, mean over the 7 corpora: " + ", ".join(
        f"{n} {np.mean([val(q['q3'], c, 'real', m) for c in CORPORA]):.3f}" for m, n in METRICS), ""]
    # sync EMD (added 2026-11-30): the paper's synchronization metric, already a distance to real music, read from
    # each eval run's means.json (realchords/utils/custom_evaluation.py, synchronization_emd: EMD between the
    # distributions of chord-onset-to-preceding-melody-onset gaps, frames, overflow bin at 18). Not in
    # ablation_compare.py, so no window intervals here.
    def sync(src, s, c):
        if s == "gapt":
            return float(np.mean([sync(src, g, c) for g in GAPT]))
        mj = json.loads((REPO / "logs/custom_eval" / SYNC_RUN[src] / c / "means.json").read_text())
        return float(mj["models"][s]["sync_emd_vs_gt"])
    lines += ["## Sync EMD to real music (lower = closer; from each eval run's `means.json`)", "",
              "| model | mean | " + " | ".join(SHORT[c] for c in CORPORA) + " |", "|---|---|" + "---|" * len(CORPORA)]
    for lab, src, s in MODELS:
        v = [sync(src, s, c) for c in CORPORA]
        lines.append(f"| {lab} | {np.mean(v):.3f} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    gs = [np.mean([sync("q3", g, c) for c in CORPORA]) for g in GAPT]
    ms = {src: np.mean([sync(src, "mle_s42", c) for c in CORPORA]) for src in SYNC_RUN}
    lines += [f"| GAPT seed range | {min(gs):.3f} to {max(gs):.3f} |" + " |" * len(CORPORA), "",
              "The MLE was scored in all three eval runs (same windows, different sampling): mean " +
              ", ".join(f"{ms[s]:.3f}" for s in SYNC_RUN) + " (sampling noise of one model).", "",
              "## Corpora where the model is outside the GAPT seed range (of 7)", "",
              "| model | " + " | ".join(n for _, n in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for lab, src, s in MODELS:
        if s == "gapt":
            continue
        cells = []
        for m, _ in METRICS:
            k = 0
            for c in CORPORA:
                gv = [val(q["q3"], c, x, m) for x in GAPT]
                v = val(q[src], c, s, m)
                k += int(np.isfinite(v) and (v < min(gv) or v > max(gv)))
            cells.append(str(k))
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines += ["", "## Training (`rl_training_curves.py`): first 50 -> last 50 PPO steps", "",
              "| run | harmony C+D | rhythm C+D | penalties | KL to teacher per token | policy entropy |",
              "|---|---|---|---|---|---|"]
    for lab, _, _ in MODELS:
        k = RUNS[lab]
        if k is None:
            continue
        f, l = tcr[k]["first50"], tcr[k]["last50"]
        lines.append(f"| {k} | {f['harmony C'] + f['harmony D']:.2f} -> {l['harmony C'] + l['harmony D']:.2f} | "
                     f"{f['rhythm C'] + f['rhythm D']:.2f} -> {l['rhythm C'] + l['rhythm D']:.2f} | "
                     f"{f['penalties']:.2f} -> {l['penalties']:.2f} | {f['KL per token']:.3f} -> {l['KL per token']:.3f} | "
                     f"{f['entropy']:.3f} -> {l['entropy']:.3f} |")
    lines += ["", "## Degenerate patterns, pooled over the 7 corpora (all windows)", "",
              "Two-chord windows: share of windows whose chords use at most 2 distinct symbols. Half-beat onsets: share "
              "of chord changes on frame 2 of a beat (4 frames per beat), i.e. an eighth after the beat.", "",
              "| source | windows | two-chord windows | most common chord set (share of windows) | half-beat onsets |",
              "|---|---|---|---|---|"]
    for lab, run, sub in [("real", "rl_components_7sets", "gt")] + [
            (lab, {"q3": "rl_components_7sets", "q4": "rl_components_7sets_kdloss", "te": "rl_components_7sets_teacher"}[src],
             "models/" + (s_ if s_ != "gapt" else "gapt_s42")) for lab, src, s_ in MODELS]:
        n = two = on = half = 0
        sets = {}
        for c in CORPORA:
            for sy in torch.load(REPO / "logs/custom_eval" / run / c / sub / "chords_per_frame.pt",
                                 weights_only=False)["symbols"]:
                n += 1
                cs = frozenset(x for x in sy if x)
                two += len(cs) <= 2
                sets[cs] = sets.get(cs, 0) + 1
                for i in range(1, len(sy)):
                    if sy[i] and sy[i] != sy[i - 1]:
                        on += 1
                        half += i % 4 == 2
        top, k = max(sets.items(), key=lambda kv: kv[1])
        lines.append(f"| {lab.replace(' (s42-44)', ' s42')} | {n} | {two / n:.2f} | {' '.join(sorted(top)) or '-'} "
                     f"({k / n:.2f}) | {half / on:.2f} |")
    lines += ["", "Reward terms are logged in every run, also where their weight is 0 (KD only, KD + harmony / rhythm, "
              "KD as loss). For 'rewards only' the KL is to the online MLE, not the teacher.", "",
              "## Example: POP909 test window 0 and 5, first 64 frames (chord x frames; 16 frames = one bar)", ""]
    ex = [("real", "rl_components_7sets", "gt")] + [(lab, {"q3": "rl_components_7sets", "q4": "rl_components_7sets_kdloss",
                                                           "te": "rl_components_7sets_teacher"}[src],
                                                      "models/" + (s if s != "gapt" else "gapt_s42"))
                                                     for lab, src, s in MODELS]
    for w in (0, 5):
        lines += [f"Window {w}:", ""]
        for lab, run, sub in ex:
            sy = torch.load(REPO / "logs/custom_eval" / run / "pop909" / sub / "chords_per_frame.pt",
                            weights_only=False)["symbols"][w][:64]
            segs = [f"{k or '-'}x{len(list(gr))}" for k, gr in itertools.groupby(sy)]
            lines.append(f"- {lab.replace(' (s42-44)', ' s42')}: {' '.join(segs)}")
        lines.append("")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    ink, muted, grid = "#1f2328", "#8c959f", "#d0d7de"
    col = {"MLE": "#9ec5e8", "GAPT (s42-44)": "#2f6fbd", "KD as loss, 0.1": "#009E73", "KD as loss, 1.0": "#007a55",
           "offline teacher (sees the future)": "#57606a"}
    fig, axes = plt.subplots(1, len(METRICS), figsize=(18, 5.2), sharey=True, constrained_layout=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, (m, name) in zip(axes, METRICS):
        for (lab, _, s), yy in zip(MODELS, y):
            v = np.array(rows[lab][m])
            ax.barh(yy, np.nanmean(v), 0.6, color=col.get(lab, "#e8a33d"), lw=0)
            ax.plot(v, np.full(len(v), yy), "o", color=muted, ms=3.5, alpha=0.8)
            if s == "gapt":
                ax.errorbar(np.nanmean(v), yy, xerr=[[np.nanmean(v) - min(g[m])], [max(g[m]) - np.nanmean(v)]],
                            color=ink, lw=1.2, capsize=3)
        ax.axvline(0, color=ink, lw=1, ls="--")
        ax.set_title(name, fontsize=10.5, color=ink)
        ax.grid(axis="x", color=grid, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for lab, _, _ in MODELS], fontsize=9.5)
    fig.supxlabel("value minus real music (bar: mean over the 7 corpora; dots: one corpus each; GAPT: seed range; "
                  "dashed: real)", fontsize=10, color=ink)
    fig.suptitle("RL components on the 7 sets: each variant's distance from real music", fontsize=12, color=ink)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print("wrote", MD, FIG)


if __name__ == "__main__":
    main()
