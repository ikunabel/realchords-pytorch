#!/usr/bin/env python3
"""Melody-density coupling for any evaluation run (journal/experiments/GAPT_VS_MLE.md, 2026-11-27).

For every model in <root>/models (and the real chords): Spearman correlation over windows between melody onsets per bar
and chord changes per bar, and the mean change rate in the sparse / middle / dense melody tertiles (the real melody
decides the tertiles). Same definitions as scripts/eval/melody_density_vs_changes.py.

    python scripts/eval/density_coupling_models.py logs/custom_eval/rl_2x2_hooktheory/hooktheory [--out <json>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from melody_density_vs_changes import rates  # noqa: E402

from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("--min_bars", type=float, default=4)
ap.add_argument("--out", type=Path, default=None)
a = ap.parse_args()
names = a.root / "chord_names_augmented.json"
if not names.exists():  # older runs (old vocabulary) did not copy it
    names = Path("checkpoints/chord_names_augmented.json")
tok = HooktheoryTokenizer(chord_names=json.load(open(names)))
mel_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("NOTE_ON_")])
ch_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("CHORD_ON_")])
gt = torch.load(a.root / "gt" / "gt.pt", weights_only=False)
n, frames = gt.shape[0], (gt.shape[1] - 1) // 2
mdens, real_c, bars = rates(a.root / "gt" / "gt.pt", n, tok, mel_on, ch_on, frames)
keep = bars >= a.min_bars
q = np.quantile(mdens[keep], [1 / 3, 2 / 3])
tert = np.digitize(mdens, q)
res = {"root": str(a.root), "windows": int(keep.sum()), "frames": frames, "tertile_edges": q.tolist(), "sources": {}}
srcs = {"real": a.root / "gt" / "gt.pt"}
srcs.update({m.name: m / "preds.pt" for m in sorted((a.root / "models").iterdir())})
for name, path in srcs.items():
    _, c, _ = rates(path, n, tok, mel_on, ch_on, frames)
    res["sources"][name] = {"spearman": float(spearmanr(mdens[keep], c[keep]).correlation),
                            "changes_per_bar": float(c[keep].mean()),
                            "by_tertile": [float(c[keep & (tert == t)].mean()) for t in range(3)]}
    r = res["sources"][name]
    print(f"{name:<34} rho {r['spearman']:+.2f}  changes/bar {r['changes_per_bar']:.2f}  sparse/mid/dense "
          + "/".join(f"{x:.2f}" for x in r["by_tertile"]))
out = a.out or Path("logs/eval/metric_validation") / f"density_coupling_{a.root.name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print(f"{res['windows']} windows of {frames} frames; wrote {out}")
