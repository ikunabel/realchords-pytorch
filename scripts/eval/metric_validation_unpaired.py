#!/usr/bin/env python3
"""Do the unpaired metrics measure meaningful things across corpora and models? (journal/experiments/METRIC_VALIDATION.md)

Three purposes (RESEARCH_QUESTIONS.md, "The metric questions"):
  1 corpora      do the metrics separate the seven corpora in real music?
  2/1 style      does a model reproduce the corpus differences real music shows (style adaptation)?
  3 models       is GAPT vs MLE larger than the seed-to-seed spread of one model?

Metrics, per window or pooled over a corpus's windows (as the evaluation computes them):
  note_in_chord      frames whose melody note is a chord tone (frames pooled)              eval nicr_per_frame.pt
  complexity         distinct notes per chord, mean over chord segments then windows         chord_complexity.pt
  changes_per_bar    chord onsets (re-strikes included) per 16 frames
  on_beat_share      share of chord changes on a beat (frame % 4 == 0; the window's first chord excluded)
  duration_entropy   entropy of chord-segment lengths (pooled)                                chord_durations.pt
  fifth_share        share of root motions of exactly one step on the line of fifths (pooled; events = changes of
                     root or chord type, as fifths_motion.py)
Data: logs/custom_eval/gapt_loo/<corpus> (real chords and GAPT 7sets s42-44) and logs/custom_eval/dataset_loo_new (MLE
7sets s42-44, its first rows = the same windows). 95% intervals: bootstrap over windows (1,000 resamples).

Outputs per corpus and source (real, GAPT_s42.., MLE_s42..): value [ci]. Summaries:
  corpus separation  per metric, the number of corpus pairs (of 21) whose real-music intervals do not overlap
  style              per metric, Spearman correlation over the 7 corpora between real-music values and a model's,
                     and the range ratio: (max - min over corpora) of the model's values over real music's
  model vs seed      per metric and corpus, |mean GAPT - mean MLE| over the larger of the two seed ranges (max - min)

    python scripts/eval/metric_validation_unpaired.py [--out logs/eval/metric_validation/unpaired.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "custom_eval"))
from fifths_motion import fifths_steps  # noqa: E402
from metric_validation_paired import load  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
GAPT, MLE = Path("logs/custom_eval/gapt_loo"), Path("logs/custom_eval/dataset_loo_new")
SEEDS = ["s42", "s43", "s44"]
METRICS = ["note_in_chord", "complexity", "changes_per_bar", "on_beat_share", "duration_entropy", "fifth_share"]


def per_window(d: Path, n: int) -> dict:
    """Per-window ingredients; pooled metrics as per-window counts so a resample sums them."""
    ch = load(d / "chords_per_frame.pt", n)
    nicr = torch.load(d / "nicr_per_frame.pt", map_location="cpu", weights_only=False)
    out = {"nic_m": np.nansum(nicr["matches"][:n].float().numpy(), 1), "nic_v": nicr["valid"][:n].float().sum(1).numpy(),
           "complexity": torch.load(d / "chord_complexity.pt", map_location="cpu", weights_only=False)["mean"][:n].float().numpy()}
    on, valid = ch["onset"], ch["valid"]
    out["changes"] = on[:, 1:].sum(1).astype(float)
    out["frames"] = valid.sum(1).astype(float)
    out["on_beat"] = np.array([on[i, 4::4].sum() for i in range(len(on))], float)
    durs = torch.load(d / "chord_durations.pt", map_location="cpu", weights_only=False)["durations"][:n]
    out["dur_h"] = np.zeros((n, 257))
    for i, x in enumerate(durs):
        x = np.clip(np.asarray(x, int), 0, 256)
        if len(x):
            out["dur_h"][i] = np.bincount(x, minlength=257)
    out["fifth1"], out["moves"] = np.zeros(n), np.zeros(n)
    for i in range(n):
        r, m = ch["root"][i][valid[i]], ch["mask"][i][valid[i]]
        ev = [(a, b) for k, (a, b) in enumerate(zip(r, m)) if k == 0 or (a, b) != (r[k - 1], m[k - 1])]
        steps = [fifths_steps((b[0] - a[0]) % 12) for a, b in zip(ev, ev[1:])]
        out["moves"][i] = len(steps)
        out["fifth1"][i] = sum(1 for s in steps if s == 1)
    return out


def values(w: dict, idx: np.ndarray) -> dict:
    h = w["dur_h"][idx].sum(0)
    p = h / h.sum() if h.sum() else h
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
        return {"note_in_chord": w["nic_m"][idx].sum() / w["nic_v"][idx].sum(),
                "complexity": float(np.nanmean(w["complexity"][idx])),
                "changes_per_bar": w["changes"][idx].sum() / (w["frames"][idx].sum() / 16),
                "on_beat_share": w["on_beat"][idx].sum() / w["changes"][idx].sum(),
                "duration_entropy": ent,
                "fifth_share": w["fifth1"][idx].sum() / w["moves"][idx].sum()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("logs/eval/metric_validation/unpaired.json"))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for c in CORPORA:
        n = len(torch.load(GAPT / c / "gt" / "chords_per_frame.pt", weights_only=False)["symbols"])
        srcs = {"real": per_window(GAPT / c / "gt", n)}
        srcs.update({f"GAPT_{s}": per_window(GAPT / c / "models" / f"7sets_{s}", n) for s in SEEDS})
        srcs.update({f"MLE_{s}": per_window(MLE / c / "models" / f"7sets_{s}", n) for s in SEEDS})
        res[c] = {"windows": n}
        draws = [rng.integers(0, n, n) for _ in range(args.boot)]
        for name, w in srcs.items():
            est = values(w, np.arange(n))
            bs = [values(w, i) for i in draws]
            res[c][name] = {m: [float(est[m]), float(np.nanpercentile([b[m] for b in bs], 2.5)),
                                float(np.nanpercentile([b[m] for b in bs], 97.5))] for m in METRICS}
        print(f"{c} ({n}): " + "  ".join(f"{m} {res[c]['real'][m][0]:.3f}" for m in METRICS), flush=True)
    summ = {"corpus_separation": {}, "style_spearman": {}, "gapt_mle_over_seed_range": {}}
    for m in METRICS:
        iv = {c: res[c]["real"][m] for c in CORPORA}
        summ["corpus_separation"][m] = sum(1 for a, b in itertools.combinations(CORPORA, 2)
                                           if iv[a][2] < iv[b][1] or iv[b][2] < iv[a][1])
        real = [res[c]["real"][m][0] for c in CORPORA]
        for fam in ("GAPT", "MLE"):
            model = [np.mean([res[c][f"{fam}_{s}"][m][0] for s in SEEDS]) for c in CORPORA]
            summ["style_spearman"][f"{fam}/{m}"] = float(spearmanr(real, model).correlation)
            summ.setdefault("style_range_ratio", {})[f"{fam}/{m}"] = float((max(model) - min(model)) / (max(real) - min(real)))
        for c in CORPORA:
            g = [res[c][f"GAPT_{s}"][m][0] for s in SEEDS]; ml = [res[c][f"MLE_{s}"][m][0] for s in SEEDS]
            rng_ = max(max(g) - min(g), max(ml) - min(ml), 1e-9)
            summ["gapt_mle_over_seed_range"][f"{c}/{m}"] = float(abs(np.mean(g) - np.mean(ml)) / rng_)
    res["summary"] = summ
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(summ, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
