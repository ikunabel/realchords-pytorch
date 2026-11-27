#!/usr/bin/env python3
"""Validation ladder for paired chord metrics (journal/experiments/METRIC_VALIDATION.md; RESEARCH_QUESTIONS.md #5).

Paired metrics compare a chord sequence X with the real chords of the same 16-bar window, frame by frame (same grid,
no alignment). Candidates (RESEARCH_QUESTIONS.md, "The metric questions"):
  root      share of frames where X's root equals the real root
  majmin    root and triad class (maj / min) equal; frames where the real chord is maj or min (as MIREX majmin)
  exact     the same pitch-class set
  mirex     >= 3 shared pitch classes (all of them if the real chord has fewer), MIREX 'mirex' level
  jaccard   mean |A & B| / |A | B| of the pitch-class sets (graded)
  seg_f1    chord-change boundary F1, a change matched within +-1 frame (segmentation; harmony ignored)
Frames counted: the real chord is present (valid, not silence); X silent there counts as a miss (jaccard 0).

A valid metric must rank known corruptions of the real chords in order (RESEARCH_QUESTIONS.md, "validation ladder"):
  shift_k        chord lane delayed by k = 1, 2, 4, 8 frames (first chord held into the gap)
  transpose_t    every chord moved t = 1..6 steps on the circle of fifths (7t semitones)
  sub_{rel,unrel,rand}_p   p = 10, 25, 50, 100 % of chord segments replaced by a chord of the corpus's real inventory
                 that shares >= 2 notes (related), <= 1 note (unrelated), or any other chord (random)
  other_song     another window's real chords (rows permuted, no fixed points)
and give a readable scale for models: GAPT and MLE (7sets, seeds 42-44) vs real, and seed vs seed of one model
(the reference: two valid harmonisations by the same model also differ).

Data: logs/custom_eval/gapt_loo/<corpus> (real + GAPT, all windows; Hooktheory 1,024) and
logs/custom_eval/dataset_loo_new/<corpus> (MLE, its first rows = the same windows; GT asserted equal).
Per corpus and condition: mean over windows with a 95% bootstrap interval over windows (1,000 resamples).

    python scripts/eval/metric_validation_paired.py [--out logs/eval/metric_validation/paired.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realchords.utils.data_utils import chord_symbol_pitches  # noqa: E402
from note_seq import chord_symbols_lib as csl  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
GAPT, MLE = Path("logs/custom_eval/gapt_loo"), Path("logs/custom_eval/dataset_loo_new")
SEEDS = ["s42", "s43", "s44"]
METRICS = ["root", "majmin", "exact", "mirex", "jaccard", "seg_f1"]
POP = np.array([bin(i).count("1") for i in range(4096)], dtype=np.int16)
_cache: dict = {}


def chord_info(sym):
    """(root pc, 12-bit pitch-class mask, triad class 0 none / 1 maj / 2 min / 3 other)."""
    if sym in _cache:
        return _cache[sym]
    try:
        pcs = {p % 12 for p in chord_symbol_pitches(sym)}
        root = csl.chord_symbol_root(sym) % 12
    except Exception:  # noqa: BLE001 -- silence / non-chords
        _cache[sym] = (-1, 0, 0)
        return _cache[sym]
    mask = sum(1 << p for p in pcs)
    rel = {(p - root) % 12 for p in pcs}
    cls = 1 if {0, 4, 7} <= rel else 2 if {0, 3, 7} <= rel else 3
    _cache[sym] = (root, mask, cls)
    return _cache[sym]


def load(path: Path, n: int | None = None):
    d = torch.load(path, map_location="cpu", weights_only=False)
    rows = d["symbols"][:n] if n else d["symbols"]
    info = np.array([[chord_info(s) for s in r] for r in rows], dtype=np.int32)   # [N, T, 3]
    valid = d["valid"][:len(rows)].numpy() & (info[:, :, 0] >= 0)
    onset = d["is_onset"][:len(rows)].numpy() & valid
    return {"root": info[:, :, 0], "mask": info[:, :, 1], "cls": info[:, :, 2], "valid": valid, "onset": onset}


def rot(mask, k):
    k %= 12
    return ((mask << k) | (mask >> (12 - k))) & 0xFFF


def boundary_f1(on_a, on_b, tol=1):
    a, b = np.flatnonzero(on_a[1:]) + 1, np.flatnonzero(on_b[1:]) + 1   # the window's first chord is not a change
    if len(a) == 0 and len(b) == 0:
        return 1.0
    if len(a) == 0 or len(b) == 0:
        return 0.0
    used, hit = set(), 0
    for t in a:
        cand = [u for u in b if abs(u - t) <= tol and u not in used]
        if cand:
            used.add(min(cand, key=lambda u: abs(u - t)))
            hit += 1
    p, r = hit / len(b), hit / len(a)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def paired(gt, x):
    """Per-window values of every metric, x scored against gt. Returns {metric: [N]}."""
    m = gt["valid"]
    xv = x["valid"]
    same_root = (gt["root"] == x["root"]) & xv
    inter = POP[gt["mask"] & x["mask"]] * xv
    union = POP[gt["mask"] | np.where(xv, x["mask"], 0)]
    need = np.minimum(POP[gt["mask"]], 3)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        cnt = m.sum(1)
        out["root"] = (same_root & m).sum(1) / cnt
        mm = m & np.isin(gt["cls"], [1, 2])
        out["majmin"] = (same_root & (gt["cls"] == x["cls"]) & mm).sum(1) / mm.sum(1)
        out["exact"] = ((gt["mask"] == x["mask"]) & xv & m).sum(1) / cnt
        out["mirex"] = ((inter >= need) & xv & m).sum(1) / cnt
        out["jaccard"] = np.where(m, inter / np.maximum(union, 1), 0).sum(1) / cnt
    out["seg_f1"] = np.array([boundary_f1(gt["onset"][i], x["onset"][i]) for i in range(len(cnt))])
    return out


def shift(gt, k):
    x = {kk: v.copy() for kk, v in gt.items()}
    for kk in ("root", "mask", "cls"):
        x[kk][:, k:] = gt[kk][:, :-k]
        x[kk][:, :k] = gt[kk][:, :1]
    x["valid"] = gt["valid"].copy()
    x["onset"] = np.zeros_like(gt["onset"])
    x["onset"][:, k:] = gt["onset"][:, :-k]
    x["onset"][:, 0] = gt["valid"][:, 0]
    return x


def transpose(gt, t):
    x = {kk: v.copy() for kk, v in gt.items()}
    s = 7 * t % 12
    x["root"] = np.where(gt["root"] >= 0, (gt["root"] + s) % 12, -1)
    x["mask"] = rot(gt["mask"], s)
    return x


def substitute(gt, p, kind, inventory, rng):
    """Replace a share p of chord segments (onset to next onset) by an inventory chord of the given relation."""
    x = {kk: v.copy() for kk, v in gt.items()}
    inv_r, inv_m, inv_c = inventory
    for i in range(gt["root"].shape[0]):
        starts = np.flatnonzero(gt["onset"][i])
        if len(starts) == 0:
            continue
        ends = np.append(starts[1:], gt["root"].shape[1])
        pick = rng.random(len(starts)) < p if p < 1 else np.ones(len(starts), bool)
        for a, b, ok in zip(starts, ends, pick):
            if not ok:
                continue
            m0 = gt["mask"][i, a]
            shared = POP[inv_m & m0]
            cand = np.flatnonzero((inv_m != m0) & ((shared >= 2) if kind == "rel" else (shared <= 1) if kind == "unrel"
                                                    else True))
            if len(cand) == 0:
                continue
            j = rng.choice(cand)
            x["root"][i, a:b], x["mask"][i, a:b], x["cls"][i, a:b] = inv_r[j], inv_m[j], inv_c[j]
    return x


def other_song(gt, rng):
    n = gt["root"].shape[0]
    perm = (np.arange(n) + rng.integers(1, n)) % n          # a fixed-point-free permutation (cyclic shift)
    return {kk: v[perm].copy() for kk, v in gt.items()}


def summarise(vals, rng, boot):
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return [float("nan")] * 3
    draws = [rng.choice(v, len(v)).mean() for _ in range(boot)]
    return [float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("logs/eval/metric_validation/paired.json"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    res = {}
    for c in CORPORA:
        gt = load(GAPT / c / "gt" / "chords_per_frame.pt")
        n = gt["root"].shape[0]
        gt_mle = load(MLE / c / "gt" / "chords_per_frame.pt", n)
        assert (gt_mle["mask"] == gt["mask"]).all(), f"{c}: GT differs between the MLE and GAPT runs"
        keys = {(r, m) for r, m in zip(gt["root"][gt["valid"]], gt["mask"][gt["valid"]])}
        inv = sorted(keys)
        inventory = (np.array([r for r, _ in inv]), np.array([m for _, m in inv]),
                     np.array([chord_info_cls(r, m) for r, m in inv]))
        conds = {}
        for k in (1, 2, 4, 8):
            conds[f"shift_{k}"] = shift(gt, k)
        for t in range(1, 7):
            conds[f"transpose_{t}"] = transpose(gt, t)
        for kind in ("rel", "unrel", "rand"):
            for p in (0.1, 0.25, 0.5, 1.0):
                conds[f"sub_{kind}_{int(p * 100)}"] = substitute(gt, p, kind, inventory, rng)
        conds["other_song"] = other_song(gt, rng)
        models = {f"GAPT_{s}": load(GAPT / c / "models" / f"7sets_{s}" / "chords_per_frame.pt") for s in SEEDS}
        models.update({f"MLE_{s}": load(MLE / c / "models" / f"7sets_{s}" / "chords_per_frame.pt", n) for s in SEEDS})
        out = {"windows": n, "inventory": len(inv), "vs_real": {}, "seed_vs_seed": {}}
        for name, x in {**conds, **models}.items():
            vals = paired(gt, x)
            out["vs_real"][name] = {mt: summarise(vals[mt], rng, args.boot) for mt in METRICS}
        for fam in ("GAPT", "MLE"):
            for a, b in (("s42", "s43"), ("s42", "s44"), ("s43", "s44")):
                vals = paired(models[f"{fam}_{a}"], models[f"{fam}_{b}"])
                out["seed_vs_seed"][f"{fam}_{a}_{b}"] = {mt: summarise(vals[mt], rng, args.boot) for mt in METRICS}
        res[c] = out
        print(f"\n{c} ({n} windows, inventory {len(inv)} chords)")
        print(f"  {'condition':<16}" + "".join(f"{mt:>9}" for mt in METRICS))
        for name, v in list(out["vs_real"].items()) + list(out["seed_vs_seed"].items()):
            print(f"  {name:<16}" + "".join(f"{v[mt][0]:>9.3f}" for mt in METRICS), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


def chord_info_cls(root, mask):
    rel = {(p - root) % 12 for p in range(12) if mask >> p & 1}
    return 1 if {0, 4, 7} <= rel else 2 if {0, 3, 7} <= rel else 3


if __name__ == "__main__":
    main()
