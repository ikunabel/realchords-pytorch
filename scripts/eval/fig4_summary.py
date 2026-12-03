#!/usr/bin/env python3
"""Summary of a Fig. 4 reproduction run (scripts/eval/fig4_recovery.py output), for journal/experiments/FIG4_RECOVERY.md.

Note-in-chord per beat window (beats 1-4, 5-8, 13-16, 17-20, 25-28, 29-32) for every model and scenario and the test set,
plus the comparisons the figure is about:
  recovery    cold: beats 29-32 minus 1-4;  perturbed: beats 29-32 minus 17-20
  RL - MLE    beats 29-32 (and 5-8 for cold), per matched pair (Online MLE vs ReaLchords and GAPT; Online MLE 7 datasets
              vs GAPT 7 datasets)
  primed      beats 9-12 (just after priming) minus cold beats 9-12: how much the real chords help

A run = one song x one seed; a window's value per run is the mean over its counted frames (melody note and chord).
95% intervals from a bootstrap over songs (each song's runs over all seeds kept together), 2,000 resamples, seed 0.

    python scripts/eval/fig4_summary.py logs/eval/fig4_recovery/fig4_<stamp>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

FPB = 4
WINDOWS = {"1-4": (1, 4), "5-8": (5, 8), "9-12": (9, 12), "13-16": (13, 16), "17-20": (17, 20), "25-28": (25, 28),
           "29-32": (29, 32)}
PAIRS = [("Online MLE", "ReaLchords"), ("Online MLE", "GAPT"), ("Online MLE 7 datasets", "GAPT 7 datasets"),
         # RL components on the 7 sets (journal/experiments/RL_COMPONENTS_7SETS.md, 2026-11-30; fig4_merge.py)
         ("Online MLE 7 datasets", "ReaLchords 7 datasets"), ("Online MLE 7 datasets", "rewards only"),
         ("Online MLE 7 datasets", "KD as loss 1.0"), ("Online MLE 7 datasets", "KD as loss 0.1"),
         ("rewards only", "ReaLchords 7 datasets"),
         # follow-up (a), 2026-12-03: KD as a loss on top of the rewards
         ("Online MLE 7 datasets", "GAPT + KD loss 1.0"), ("Online MLE 7 datasets", "ReaLchords + KD loss 1.0"),
         ("GAPT 7 datasets", "GAPT + KD loss 1.0")]


def window_values(runs, n_songs, n_seeds):
    """runs [n_seeds * n_songs, frames] -> {window: [n_songs, n_seeds]} mean over counted frames (nan if none)."""
    m = np.asarray(runs, dtype=float)
    out = {}
    for w, (a, b) in WINDOWS.items():
        seg = m[:, (a - 1) * FPB:b * FPB]
        with np.errstate(invalid="ignore"):
            v = np.nanmean(seg, axis=1)
        out[w] = v.reshape(n_seeds, n_songs).T   # runs are ordered seed-major (fig4_recovery.py)
    return out


def boot(stat, n_songs, rng, reps=2000):
    est = stat(np.arange(n_songs))
    draws = [stat(rng.integers(0, n_songs, n_songs)) for _ in range(reps)]
    return [float(est), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def main():
    path = Path(sys.argv[1])
    res = json.load(open(path))
    n_songs, n_seeds = len(res["songs"]), len(res["seeds"])
    rng = np.random.default_rng(0)
    vals = {m: {s: window_values(res["runs"][m][s], n_songs, n_seeds) for s in res["scenarios"]} for m in res["models"]}
    test = window_values(res["test_set"], n_songs, 1)
    mean = lambda arr: (lambda idx: np.nanmean(arr[idx]))
    out = {"source": str(path), "n_songs": n_songs, "seeds": res["seeds"], "temperature": res["temperature"],
           "transposed_down": res["transposed_down"], "windows": {}, "recovery": {}, "rl_minus_mle": {}, "priming_gain": {}}
    out["windows"]["test set"] = {w: boot(mean(test[w]), n_songs, rng) for w in WINDOWS}
    for m in res["models"]:
        for s in res["scenarios"]:
            out["windows"][f"{m}/{s}"] = {w: boot(mean(vals[m][s][w]), n_songs, rng) for w in WINDOWS}
        if "cold" in res["scenarios"]:
            v = vals[m]["cold"]
            out["recovery"][f"{m}/cold 29-32 minus 1-4"] = boot(mean(v["29-32"] - v["1-4"]), n_songs, rng)
        if "perturbed" in res["scenarios"]:
            v = vals[m]["perturbed"]
            out["recovery"][f"{m}/perturbed 29-32 minus 17-20"] = boot(mean(v["29-32"] - v["17-20"]), n_songs, rng)
        if {"primed", "cold"} <= set(res["scenarios"]):
            out["priming_gain"][f"{m}/primed minus cold, 9-12"] = boot(
                mean(vals[m]["primed"]["9-12"] - vals[m]["cold"]["9-12"]), n_songs, rng)
    for mle, rl in PAIRS:
        if mle not in vals or rl not in vals:
            continue
        for s, ws in (("cold", ["5-8", "29-32"]), ("perturbed", ["29-32"]), ("primed", ["29-32"])):
            if s in res["scenarios"]:
                for w in ws:
                    out["rl_minus_mle"][f"{rl} - {mle}/{s} {w}"] = boot(mean(vals[rl][s][w] - vals[mle][s][w]),
                                                                       n_songs, rng)
    dst = path.with_name(path.stem + "_summary.json")
    dst.write_text(json.dumps(out, indent=1))
    f = lambda e: f"{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]"
    g = lambda e: f"{e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]"
    for k, v in out["windows"].items():
        print(f"{k:<34}" + "  ".join(f"{w} {g(e)}" for w, e in v.items()))
    for sec in ("recovery", "priming_gain", "rl_minus_mle"):
        print(f"\n{sec}")
        for k, e in out[sec].items():
            print(f"  {k:<58}{f(e)}")
    print("\nwrote", dst)


if __name__ == "__main__":
    main()
