#!/usr/bin/env python3
"""Reward terms, KL and entropy over RL training, per training variant (thesis chapter "RL post-training",
journal/Docs/Thesis/chapters/03-rl-post-training.tex; 2026-11-29).

Source: each run's offline wandb log (<run>/wandb/run-*/run-*.wandb; the file with the most history rows when a run was
restarted). Every train/reward_<term> column is the term's raw score summed over the sequence, before its weight
(journal/reference/RL_LOGS.md); every weight in every run is 1.0 or 0.0 (args.yml), so raw = contribution for the
terms with weight 1. Per step:
  harmony C / D        sum of the two seeds' contrastive / discriminative scores (multiscale runs: the one combined term)
  rhythm C / D         sum of the two seeds' rhythm-contrastive / rhythm-discriminative scores
  GAIL                 the adversarial reward (GAPT variants)
  penalties            early stop + invalid output + silence + repetition (long note has weight 0, left out)
  KL penalty           train/reward - train/return (beta x summed per-token KL to the offline teacher)
  KL per token         train/kl
  entropy              train/entropy (policy entropy over action_mask positions, incl. melody positions)
Output: JSON with the per-step arrays and first-50 / last-50 means; one figure per group (small multiples, one panel
per term, 25-step running mean).

    python scripts/eval/rl_training_curves.py [--out logs/eval/rl_training_curves/curves.json] [--fig_dir DIR]
    python scripts/eval/rl_training_curves.py --groups 7sets_components 7sets_kd_loss --fmt png \
        --fig_dir journal/experiments/figures --out logs/eval/rl_components/training_curves.json   (Q3 / Q4)
    python scripts/eval/rl_training_curves.py --groups 7sets_kd_sampledkl --fmt png --fig_dir journal/experiments/figures \
        --out logs/eval/rl_components/training_curves_sampledkl.json   (follow-up (b), 2026-12-01)
    python scripts/eval/rl_training_curves.py --groups 7sets_kd_sampledkl 7sets_kdloss_rewards --fmt png \
        --fig_dir journal/experiments/figures --out logs/eval/rl_components/training_curves_followup.json   (2026-12-03)
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

R = "/hpcwork/thes2192/realchords/logs/my_logs/rl"
GROUPS = {
    "hooktheory": [("ReaLchords", "realchords_rerun"),
                   ("ReaLchords-M", "realchords_multiscale"),
                   ("ReaLchords-M dense, full-scale", "realchords_multiscale_dense_fullscale"),
                   ("GAPT", "gapt_hooktheory"),
                   ("GAPT-M", "gapt_multiscale_hooktheory")],
    "7sets": [("GAPT seed 42", "gapt_loo_7sets.alpha=0.5.seed=42"),
              ("GAPT seed 43", "gapt_loo_7sets.alpha=0.5.seed=43"),
              ("GAPT seed 44", "gapt_loo_7sets.alpha=0.5.seed=44"),
              ("GAPT without rhythm-disc. (seed 42)", "gapt_loo_7sets_no_rhythmdisc.alpha=0.5.seed=42")],
    # Q3 / Q4 (journal/experiments/RL_COMPONENTS_7SETS.md, 2026-11-30); not in the default run (--groups)
    "7sets_components": [("GAPT seed 42", "gapt_loo_7sets.alpha=0.5.seed=42"),
                         ("ReaLchords", "realchords_7sets.alpha=0.5.seed=42"),
                         ("rewards only", "realchords_7sets_rewards_only.alpha=0.5.seed=42"),
                         ("KD + harmony", "realchords_7sets_kd_harmony.alpha=0.5.seed=42"),
                         ("KD + rhythm", "realchords_7sets_kd_rhythm.alpha=0.5.seed=42"),
                         ("KD only", "realchords_7sets_kd_only.alpha=0.5.seed=42")],
    "7sets_kd_loss": [("GAPT seed 42", "gapt_loo_7sets.alpha=0.5.seed=42"),
                      ("KD only (KD as reward)", "realchords_7sets_kd_only.alpha=0.5.seed=42"),
                      ("KD as loss, 0.1", "realchords_7sets_kd_loss_b0p1.alpha=0.5.seed=42"),
                      ("KD as loss, 1.0", "realchords_7sets_kd_loss_b1p0.alpha=0.5.seed=42")],
    # follow-up (b), 2026-12-01: KD as a reward with the sampled-token KL (k1) instead of the full KL
    "7sets_kd_sampledkl": [("KD only (full KL, 0.001)", "realchords_7sets_kd_only.alpha=0.5.seed=42"),
                           ("KD only, sampled KL 0.001", "realchords_7sets_kd_only_sampledkl_b0p001.alpha=0.5.seed=42"),
                           ("KD only, sampled KL 0.05", "realchords_7sets_kd_only_sampledkl_b0p05.alpha=0.5.seed=42")],
    # follow-up (a), 2026-12-03: KD as a loss (1.0) on top of the full ReaLchords / GAPT rewards
    "7sets_kdloss_rewards": [("GAPT seed 42", "gapt_loo_7sets.alpha=0.5.seed=42"),
                             ("GAPT + KD loss 1.0", "gapt_loo_7sets_kdloss_b1p0.alpha=0.5.seed=42"),
                             ("ReaLchords", "realchords_7sets.alpha=0.5.seed=42"),
                             ("ReaLchords + KD loss 1.0", "realchords_7sets_kdloss_b1p0.alpha=0.5.seed=42")],
}
DEFAULT_GROUPS = ["hooktheory", "7sets"]
TERMS = ["harmony C", "harmony D", "rhythm C", "rhythm D", "GAIL", "penalties", "KL penalty", "entropy"]
TERMS_KL = TERMS + ["KL per token"]   # the Q3/Q4 groups: 3 x 3 panels


def history(path):
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    rows = []
    while True:
        d = ds.scan_data()
        if d is None:
            break
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            rows.append({i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in r.history.item})
    return [r for r in rows if "train/reward" in r]


def col(rows, *keys):
    out = np.zeros(len(rows))
    found = False
    for k in keys:
        if any(k in r for r in rows):
            found = True
            out += np.array([float(r.get(k, np.nan)) for r in rows])
    return out if found else None


def curves(run):
    files = glob.glob(f"{R}/{run}/wandb/run-*/run-*.wandb")
    rows = max((history(f) for f in files), key=len)
    t = "train/reward_"
    c = {
        "harmony C": col(rows, t + "contrastive_reward_0", t + "contrastive_reward_1")
        if any(t + "contrastive_reward_0" in r for r in rows) else col(rows, t + "multiscale_contrastive_reward"),
        "harmony D": col(rows, t + "discriminative_reward_0", t + "discriminative_reward_1")
        if any(t + "discriminative_reward_0" in r for r in rows) else col(rows, t + "multiscale_discriminative_reward"),
        "rhythm C": col(rows, t + "contrastive_reward_rhythm_0", t + "contrastive_reward_rhythm_1"),
        "rhythm D": col(rows, t + "discriminative_reward_rhythm_0", t + "discriminative_reward_rhythm_1"),
        "GAIL": col(rows, t + "gail_reward"),
        "penalties": col(rows, t + "early_stop_penalty", t + "invalid_output_penalty", t + "silence_penalty",
                         t + "repetition_penalty"),
        "KL penalty": col(rows, "train/reward") - col(rows, "train/return"),
        "KL per token": col(rows, "train/kl"),
        "entropy": col(rows, "train/entropy"),
        "total reward": col(rows, "train/reward"),
        "return": col(rows, "train/return"),
    }
    return {k: v for k, v in c.items() if v is not None}


def smooth(v, w=25):
    k = np.ones(w) / w
    return np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def plot(group, data, path, dpi=150):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]   # Okabe-Ito, fixed order
    terms = TERMS if group in DEFAULT_GROUPS else TERMS_KL
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True) if terms is TERMS else \
        plt.subplots(3, 3, figsize=(12, 8.4), sharex=True)
    for ax, term in zip(axes.flat, terms):
        for (label, _), col_ in zip(GROUPS[group], colors):
            v = data[label]["curves"].get(term)
            if v is not None:
                ax.plot(np.arange(1, len(v) + 1), smooth(np.asarray(v)), color=col_, lw=1.6, label=label)
        ax.set_title(term, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("PPO step", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("logs/eval/rl_training_curves/curves.json"))
    ap.add_argument("--fig_dir", type=Path, default=Path("journal/Docs/Thesis/figures"))
    ap.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS, choices=list(GROUPS))
    ap.add_argument("--fmt", default="pdf")
    a = ap.parse_args()
    res = {}
    for group in a.groups:
        runs = GROUPS[group]
        res[group] = {}
        for label, run in runs:
            c = curves(run)
            res[group][label] = {"run": run, "steps": len(c["total reward"]),
                                 "first50": {k: float(np.nanmean(v[:50])) for k, v in c.items()},
                                 "last50": {k: float(np.nanmean(v[-50:])) for k, v in c.items()},
                                 "curves": {k: [float(x) for x in v] for k, v in c.items()}}
            f, l = res[group][label]["first50"], res[group][label]["last50"]
            print(f"{group:<10} {label:<36} " + "  ".join(f"{k} {f[k]:.3f}->{l[k]:.3f}" for k in c if k in TERMS_KL))
        a.fig_dir.mkdir(parents=True, exist_ok=True)
        plot(group, res[group], a.fig_dir / f"rl_curves_{group}.{a.fmt}", dpi=150)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res))
    print("wrote", a.out, "and", a.fig_dir)


if __name__ == "__main__":
    main()
