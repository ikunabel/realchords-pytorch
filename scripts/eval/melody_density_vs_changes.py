#!/usr/bin/env python3
"""Does chord-change rate follow melody onset density, in real music and in the models? (RESEARCH_QUESTIONS.md #13)

Motivation: a proposed GAPT discriminator conditioned only on the melody's onset density (2026-11-27). It is only useful
if real music ties chord-change rate to melody density and the models do not.

Per 16-bar window: melody onsets per bar (NOTE_ON tokens), chord changes per bar (chord onsets incl. re-strikes, first
frame excluded). Per corpus and source (real, GAPT 7sets s42-44, MLE 7sets s42-44): Spearman correlation between the
two over windows, and the mean change rate in the window tertiles of melody density (sparse / middle / dense), with the
excess over real music per tertile. Same windows as logs/custom_eval/gapt_loo (MLE: first rows of dataset_loo_new).

    python scripts/eval/melody_density_vs_changes.py [--out logs/eval/metric_validation/melody_density_vs_changes.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
GAPT, MLE = Path("logs/custom_eval/gapt_loo"), Path("logs/custom_eval/dataset_loo_new")
SEEDS = ["s42", "s43", "s44"]


def rates(seq_path, n, tok, mel_on, ch_on, frames):
    seq = torch.load(seq_path, map_location="cpu", weights_only=False)[:n]
    ch, mel = seq[:, 1::2][:, :frames], seq[:, 2::2][:, :frames]
    valid = (mel != tok.pad_token) & (mel != tok.eos_token)
    bars = valid.sum(1).numpy() / 16
    m = (torch.isin(mel, mel_on) & valid).sum(1).numpy() / np.maximum(bars, 1e-9)
    c = (torch.isin(ch[:, 1:], ch_on) & valid[:, 1:]).sum(1).numpy() / np.maximum(bars, 1e-9)
    return m, c, bars


def density_coupling(gt_path, model_paths: dict, tok, min_bars: float = 4) -> dict:
    """Melody-density coupling (journal/reference/METRICS.md) of the real chords and each model on one corpus's windows:
    Spearman over windows (at least min_bars of melody) between the real melody's onsets per bar and the chord changes
    per bar. Returns {"gt": rho of the real chords, <label>: rho}. Used by custom_eval/loo_significance.py."""
    mel_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("NOTE_ON_")])
    ch_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("CHORD_ON_")])
    gt = torch.load(gt_path, map_location="cpu", weights_only=False)
    n, frames = gt.shape[0], (gt.shape[1] - 1) // 2
    mdens, c, bars = rates(gt_path, n, tok, mel_on, ch_on, frames)
    keep = bars >= min_bars

    def rho(changes):  # a constant change rate does not follow the melody: 0 (Spearman is undefined)
        return 0.0 if np.ptp(changes[keep]) == 0 else float(spearmanr(mdens[keep], changes[keep]).correlation)

    out = {"gt": rho(c)}
    for label, path in model_paths.items():
        _, c, _ = rates(path, n, tok, mel_on, ch_on, frames)
        out[label] = rho(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("logs/eval/metric_validation/melody_density_vs_changes.json"))
    a = ap.parse_args()
    res = {}
    for corpus in CORPORA:
        names = json.load(open(GAPT / corpus / "chord_names_augmented.json"))
        tok = HooktheoryTokenizer(chord_names=names)
        mel_on = torch.tensor([i for n, i in tok.name_to_id.items() if n.startswith("NOTE_ON_")])
        ch_on = torch.tensor([i for n, i in tok.name_to_id.items() if n.startswith("CHORD_ON_")])
        gt = torch.load(GAPT / corpus / "gt" / "gt.pt", weights_only=False)
        n, frames = gt.shape[0], (gt.shape[1] - 1) // 2
        srcs = {"real": GAPT / corpus / "gt" / "gt.pt"}
        srcs.update({f"GAPT_{s}": GAPT / corpus / "models" / f"7sets_{s}" / "preds.pt" for s in SEEDS})
        srcs.update({f"MLE_{s}": MLE / corpus / "models" / f"7sets_{s}" / "preds.pt" for s in SEEDS})
        mdens, _, bars = rates(srcs["real"], n, tok, mel_on, ch_on, frames)
        keep = bars >= 4
        q = np.quantile(mdens[keep], [1 / 3, 2 / 3])
        tert = np.digitize(mdens, q)
        out = {"windows": int(keep.sum()), "melody_density_tertile_edges": q.tolist()}
        for name, path in srcs.items():
            _, c, _ = rates(path, n, tok, mel_on, ch_on, frames)
            out[name] = {"spearman": float(spearmanr(mdens[keep], c[keep]).correlation),
                         "changes_per_bar_by_tertile": [float(c[keep & (tert == t)].mean()) for t in range(3)]}
        for fam in ("GAPT", "MLE"):
            out[fam] = {"spearman": float(np.mean([out[f"{fam}_{s}"]["spearman"] for s in SEEDS])),
                        "changes_per_bar_by_tertile": np.mean([out[f"{fam}_{s}"]["changes_per_bar_by_tertile"]
                                                               for s in SEEDS], axis=0).tolist()}
        res[corpus] = out
        r = out["real"]
        print(f"{corpus:<22} rho real {r['spearman']:+.2f} GAPT {out['GAPT']['spearman']:+.2f} MLE {out['MLE']['spearman']:+.2f} | "
              "changes/bar sparse/mid/dense real " + "/".join(f"{x:.2f}" for x in r["changes_per_bar_by_tertile"]) +
              "  GAPT " + "/".join(f"{x:.2f}" for x in out["GAPT"]["changes_per_bar_by_tertile"]) +
              "  MLE " + "/".join(f"{x:.2f}" for x in out["MLE"]["changes_per_bar_by_tertile"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
