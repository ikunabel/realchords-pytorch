#!/usr/bin/env python3
"""Q9: every leave-one-out GAPT variant trained with reward models of its own mixture ("own") vs with the shared 7-set
reward models ("shared"), across the whole grid (journal/experiments/SHARED_REWARD_MODELS.md, 2026-11-30).

Extends gapt_ownrewards_ci.py (one family) to all eight held-out families: 7sets_no_<C> for the seven corpora and
hooktheory_only. Same metrics (the six leave-one-out metrics as distances from real music, exactly as
loo_significance.py), same paired bootstrap over windows within corpus (1,000 draws, seed 0), no tests.

  shared  logs/custom_eval/gapt_loo/<corpus>/models/<family>_<seed>                (configs/custom_eval/gapt_loo/)
  own     logs/custom_eval/gapt_loo_ownrewards_all/<corpus>/models/<family>_<seed> (configs/custom_eval/gapt_loo_ownrewards_all/)
  7sets   the full-mixture reference; identical in both runs (same windows, same predictions token for token: the two
          runs list the models in the same order, so the sampling stream is the same and own - shared is the models only)

Per corpus, family and metric (mean over seeds 42-44 of each group's distance from real music), with 95% intervals:
  own - shared                          on every corpus
  damage shared = shared - 7sets        on the family's held-out corpus (hooktheory_only: each of the other six)
  damage own    = own - 7sets           same
Writes logs/custom_eval/gapt_ownrewards_grid.json (+ the printed tables in gapt_ownrewards_grid.log via tee).

    python scripts/eval/custom_eval/gapt_ownrewards_grid.py | tee logs/custom_eval/gapt_ownrewards_grid.log
    python scripts/eval/custom_eval/gapt_ownrewards_grid.py --per_seed_out logs/custom_eval/gapt_ownrewards_grid_per_seed.json
        (per-seed distances on all windows, to compare own - shared with the seed-to-seed spread)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from chord_placement import BAR_EXCLUDED, _vocab_maps, keep_rows  # noqa: E402
from gapt_ownrewards_ci import METRICS, SEEDS, _load, distances, per_window, raw  # noqa: E402

from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
FAMILIES = [f"7sets_no_{c}" for c in CORPORA] + ["hooktheory_only"]


def held_out(fam: str) -> list[str]:
    return [c for c in CORPORA if c != "hooktheory"] if fam == "hooktheory_only" else [fam[len("7sets_no_"):]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own_root", type=Path, default=Path("logs/custom_eval/gapt_loo_ownrewards_all"))
    ap.add_argument("--shared_root", type=Path, default=Path("logs/custom_eval/gapt_loo"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("logs/custom_eval/gapt_ownrewards_grid.json"))
    ap.add_argument("--per_seed_out", type=Path, default=None,
                    help="only write per-seed distances on all windows (no bootstrap) to this JSON and exit")
    args = ap.parse_args()
    per_seed_res = {}
    rng = np.random.default_rng(args.seed)
    res = {"boot": args.boot, "corpora": {}}
    for c in CORPORA:
        bar_ok = c not in BAR_EXCLUDED
        gt_t = _load(args.own_root / c / "gt" / "gt.pt")
        assert torch.equal(gt_t, _load(args.shared_root / c / "gt" / "gt.pt")), f"{c}: different windows"
        for s in SEEDS:
            assert torch.equal(_load(args.own_root / c / "models" / f"7sets_{s}" / "preds.pt"),
                               _load(args.shared_root / c / "models" / f"7sets_{s}" / "preds.pt")), f"{c}: 7sets differ"
        base = args.own_root / c
        names = json.loads((base / "chord_names_augmented.json").read_text())
        tok = HooktheoryTokenizer(chord_names=names if isinstance(names, list) else list(names))
        events, pads = _vocab_maps(tok.id_to_name)
        n = gt_t.shape[0]
        rows, _ = keep_rows(base / "metadata.jsonl", n)
        kept = np.zeros(n, bool)
        kept[rows] = True
        gt = per_window(base / "gt", base / "gt" / "gt.pt", tok.id_to_name, events, pads, kept, bar_ok)

        def load(root, name):
            d = root / c / "models" / name
            return per_window(d, d / "preds.pt", tok.id_to_name, events, pads, kept, bar_ok)

        win = {"7sets": {s: load(args.own_root, f"7sets_{s}") for s in SEEDS}}
        for f in FAMILIES:
            win[f"shared:{f}"] = {s: load(args.shared_root, f"{f}_{s}") for s in SEEDS}
            win[f"own:{f}"] = {s: load(args.own_root, f"{f}_{s}") for s in SEEDS}

        if args.per_seed_out is not None:
            g = raw(gt, np.arange(n))
            per_seed_res[c] = {grp: {k: [distances(raw(w[s], np.arange(n)), g, bar_ok)[k] for s in SEEDS] for k in METRICS}
                               for grp, w in win.items()}
            print(c, "per-seed done", flush=True)
            continue

        def dist(idx):
            g = raw(gt, idx)
            return {grp: {k: float(np.mean([distances(raw(w[s], idx), g, bar_ok)[k] for s in SEEDS])) for k in METRICS}
                    for grp, w in win.items()}

        full = dist(np.arange(n))
        draws = [dist(rng.integers(0, n, n)) for _ in range(args.boot)]

        def comp(a, b):
            out = {}
            for k in METRICS:
                est = full[a][k] - full[b][k]
                bs = np.array([d[a][k] - d[b][k] for d in draws])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(est) else (np.nan, np.nan)
                out[k] = {"estimate": float(est), "ci95": [float(lo), float(hi)]}
            return out

        out = {"windows": n, "mean": full, "own - shared": {}, "damage": {}}
        for f in FAMILIES:
            out["own - shared"][f] = comp(f"own:{f}", f"shared:{f}")
            if c in held_out(f):
                out["damage"][f] = {"shared": comp(f"shared:{f}", "7sets"), "own": comp(f"own:{f}", "7sets")}
        res["corpora"][c] = out
        print(f"\n{c} ({n} windows): own - shared, distance from real (negative = own closer); * = interval excludes 0")
        print(f"  {'family':<36}" + "".join(f"{k[:18]:>20}" for k in METRICS))
        for f in FAMILIES:
            v = out["own - shared"][f]
            cells = "".join(f"{v[k]['estimate']:>+19.4f}" + ("*" if v[k]['ci95'][0] > 0 or v[k]['ci95'][1] < 0 else " ")
                            for k in METRICS)
            print(f"  {f:<36}{cells}")
        for f, d in out["damage"].items():
            print(f"  damage on held-out {c} ({f}): " + "  ".join(
                f"{k[:14]} {d['shared'][k]['estimate']:+.3f} -> {d['own'][k]['estimate']:+.3f}" for k in METRICS),
                flush=True)
    if args.per_seed_out is not None:
        args.per_seed_out.write_text(json.dumps(per_seed_res, indent=1))
        print(f"wrote {args.per_seed_out}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
