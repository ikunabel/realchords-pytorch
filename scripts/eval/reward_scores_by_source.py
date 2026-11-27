#!/usr/bin/env python3
"""Mean raw reward score per reward type, corpus and chord source (real / MLE / GAPT) from probe_reward_judgement.py's
saved scores (journal/experiments/MULTISCALE_RL.md, outdated note of 2026-11-27).

    python scripts/eval/reward_scores_by_source.py [--scores logs/custom_eval/reward_judgement_frames256_scores.npz]
        [--family 7sets] > logs/custom_eval/reward_scores_real_mle_gapt_frames256.txt
"""
import argparse

import numpy as np

C = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="logs/custom_eval/reward_judgement_frames256_scores.npz")
ap.add_argument("--family", default="7sets")
a = ap.parse_args()
z = np.load(a.scores)
print(f"Mean raw score of the {a.family} reward models (2 seeds averaged) on real chords and the 7sets MLE / GAPT chords (seeds 42-44),")
print("256-frame windows of reward_judgement_frames256 (source: reward_judgement_frames256_scores.npz)")
for kind in ["contrastive", "discriminative", "contrastive_rhythm", "discriminative_rhythm"]:
    print(kind)
    for c in C:
        r = {s: np.mean([z[f"{a.family}|{kind}|{i}|{c}|{s}"].mean() for i in (0, 1)]) for s in ("real", "gen_mle", "gen_gapt")}
        print(f"  {c:<22} real {r['real']:.3f}  MLE {r['gen_mle']:.3f}  GAPT {r['gen_gapt']:.3f}")
