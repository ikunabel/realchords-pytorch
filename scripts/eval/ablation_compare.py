#!/usr/bin/env python3
"""GAPT 7sets without the rhythm-discriminative reward (seed 42) vs the normal 7sets GAPT (seeds 42-44) and real music.
(journal/experiments/REWARD_PROBE.md, "Ablation")

Data: logs/custom_eval/gapt_loo_no_rhythmdisc/<corpus> (configs/custom_eval/gapt_loo_no_rhythmdisc/): real chords,
7sets_s42/43/44 and no_rhythmdisc_s42, all scored in one run on the leave-one-out windows.

Per corpus and source, the metrics of scripts/eval/metric_validation_unpaired.py (note-in-chord, complexity, changes
per bar, on-beat share, duration entropy, single-fifth share) with 95% bootstrap intervals over windows, plus the
melody-density coupling (Spearman over windows between melody onsets per bar and chord changes per bar, as
scripts/eval/melody_density_vs_changes.py), and the share of chord segments lasting 2/4/6/8/12/16 frames. Decision rule fixed beforehand (user, 2026-11-27): a change counts as big if
the ablation lies outside the range of the three normal seeds; within it, seeds 43/44 are needed.

    python scripts/eval/ablation_compare.py [--root logs/custom_eval/gapt_loo_no_rhythmdisc]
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
from metric_validation_unpaired import METRICS, per_window, values  # noqa: E402

from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
NORMAL = ["7sets_s42", "7sets_s43", "7sets_s44"]
ABL = "no_rhythmdisc_s42"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("logs/custom_eval/gapt_loo_no_rhythmdisc"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("logs/eval/reward_probe/ablation_no_rhythmdisc.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for c in CORPORA:
        base = a.root / c
        n = len(torch.load(base / "gt" / "chords_per_frame.pt", weights_only=False)["symbols"])
        draws = [rng.integers(0, n, n) for _ in range(a.boot)]
        srcs = {"real": base / "gt"}
        srcs.update({s: base / "models" / s for s in NORMAL + [ABL]})
        tok = HooktheoryTokenizer(chord_names=json.load(open(base / "chord_names_augmented.json")))
        mel_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("NOTE_ON_")])
        ch_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("CHORD_ON_")])
        frames = (torch.load(base / "gt" / "gt.pt", weights_only=False).shape[1] - 1) // 2
        mdens, _, bars = rates(base / "gt" / "gt.pt", n, tok, mel_on, ch_on, frames)
        keep = bars >= 4
        out = {"windows": n}
        for name, d in srcs.items():
            w = per_window(d, n)
            est = values(w, np.arange(n))
            bs = [values(w, i) for i in draws]
            out[name] = {m: [float(est[m]), float(np.nanpercentile([b[m] for b in bs], 2.5)),
                             float(np.nanpercentile([b[m] for b in bs], 97.5))] for m in METRICS}
            seq = d / ("gt.pt" if name == "real" else "preds.pt")
            _, ch, _ = rates(seq, n, tok, mel_on, ch_on, frames)
            out[name]["density_coupling"] = float(spearmanr(mdens[keep], ch[keep]).correlation)
            h = w["dur_h"].sum(0)
            out[name]["duration_share"] = {str(k): float(h[k] / h.sum()) for k in (2, 4, 6, 8, 12, 16)}
        verdict = {}
        for m in METRICS + ["density_coupling"]:
            v = lambda s: out[s][m][0] if m != "density_coupling" else out[s][m]
            lo, hi = min(v(s) for s in NORMAL), max(v(s) for s in NORMAL)
            verdict[m] = {"normal_range": [lo, hi], "ablation": v(ABL), "real": v("real"),
                          "outside_seed_range": bool(v(ABL) < lo or v(ABL) > hi)}
        out["verdict"] = verdict
        res[c] = out
        print(f"\n{c} ({n} windows)")
        for m, r in verdict.items():
            print(f"  {m:<18} real {r['real']:.3f}  normal {r['normal_range'][0]:.3f}-{r['normal_range'][1]:.3f}  "
                  f"ablation {r['ablation']:.3f}  {'OUTSIDE' if r['outside_seed_range'] else 'within'}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
