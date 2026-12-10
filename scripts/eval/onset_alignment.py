#!/usr/bin/env python3
"""Where do a model's chord changes fall relative to the melody's onsets? (journal/experiments/REWARD_PROBE.md, "Hard
negatives", 2026-12-10: does the GAPT policy trained with the hard-negative rhythm-discriminative reward move its extra
changes off the melody onsets?)

Per corpus and source (real chords, every model dir of an eval root), over all eval windows, frames of the same window
pooled (frame 0 excluded: the first chord is not a change; padding and EOS excluded):
  changes_per_bar          chord onsets per bar
  at_mel_per_bar           chord onsets per bar on a frame where the melody has an onset
  off_mel_per_bar          ... on a frame where it has none
  off_mel_beat_per_bar     ... of those, on a beat (frame % 4 == 0)
  off_mel_offbeat_per_bar  ... of those, off the beat
  share_at_mel             at_mel / all chord onsets
  mel_onset_frame_share    share of frames with a melody onset (the share_at_mel of changes placed at random)
Per-bar rates are totals over windows / total bars; 95% bootstrap intervals over windows. The summary is the mean over
the corpora of (model - real), as followup_summary.py.

    python scripts/eval/onset_alignment.py --root logs/custom_eval/rl_components_7sets_hardneg \
        --out logs/eval/reward_probe/hardneg_rl_onset_alignment
Writes <out>.json and <out>.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
RATES = ["changes_per_bar", "at_mel_per_bar", "off_mel_per_bar", "off_mel_beat_per_bar", "off_mel_offbeat_per_bar"]


def counts(seq_path, n, tok, mel_on, ch_on, frames):
    """Per-window counts: bars, chord onsets at / off melody onsets (off split into beat / off-beat)."""
    seq = torch.load(seq_path, map_location="cpu", weights_only=False)[:n]
    ch, mel = seq[:, 1::2][:, :frames], seq[:, 2::2][:, :frames]
    valid = (mel != tok.pad_token) & (mel != tok.eos_token)
    valid[:, 0] = False
    c_on = torch.isin(ch, ch_on) & valid
    m_on = torch.isin(mel, mel_on) & valid
    beat = torch.zeros(frames, dtype=torch.bool)
    beat[::4] = True
    off = c_on & ~m_on
    return {"bars": valid.sum(1).numpy() / 16, "frames": valid.sum(1).numpy(),
            "mel_on_frames": m_on.sum(1).numpy(),
            "changes": c_on.sum(1).numpy(), "at_mel": (c_on & m_on).sum(1).numpy(),
            "off_mel": off.sum(1).numpy(), "off_mel_beat": (off & beat).sum(1).numpy(),
            "off_mel_offbeat": (off & ~beat).sum(1).numpy()}


def stats(w, idx):
    s = {k: w[k][idx].sum() for k in w}
    out = {f"{k}_per_bar": s[k] / s["bars"] for k in ("changes", "at_mel", "off_mel", "off_mel_beat", "off_mel_offbeat")}
    out["share_at_mel"] = s["at_mel"] / max(s["changes"], 1)
    out["mel_onset_frame_share"] = s["mel_on_frames"] / s["frames"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for c in CORPORA:
        base = a.root / c
        gt = torch.load(base / "gt" / "gt.pt", weights_only=False)
        n, frames = gt.shape[0], (gt.shape[1] - 1) // 2
        tok = HooktheoryTokenizer(chord_names=json.load(open(base / "chord_names_augmented.json")))
        mel_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("NOTE_ON_")])
        ch_on = torch.tensor([i for k, i in tok.name_to_id.items() if k.startswith("CHORD_ON_")])
        srcs = {"real": base / "gt" / "gt.pt"}
        srcs.update({d.name: d / "preds.pt" for d in sorted((base / "models").iterdir()) if (d / "preds.pt").exists()})
        draws = [rng.integers(0, n, n) for _ in range(a.boot)]
        out = {"windows": int(n)}
        for name, p in srcs.items():
            w = counts(p, n, tok, mel_on, ch_on, frames)
            est = stats(w, np.arange(n))
            bs = [stats(w, i) for i in draws]
            out[name] = {k: [float(est[k]), float(np.percentile([b[k] for b in bs], 2.5)),
                             float(np.percentile([b[k] for b in bs], 97.5))] for k in est}
        res[c] = out
        print(c, n, "windows", {m: round(out[m]["share_at_mel"][0], 3) for m in srcs}, flush=True)
    models = [m for m in res[CORPORA[0]] if m != "windows"]
    summ = {}
    for m in models:
        summ[m] = {k: float(np.mean([res[c][m][k][0] for c in CORPORA])) for k in RATES + ["share_at_mel",
                                                                                          "mel_onset_frame_share"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"per_corpus": res, "mean_over_corpora": summ}, open(a.out.with_suffix(".json"), "w"), indent=1)
    L = [f"# Chord changes at / off melody onsets (`{a.root}`, mean over the 7 corpora)", "",
         f"Melody onsets fall on {summ['real']['mel_onset_frame_share']:.0%} of frames.", "",
         "| source | changes/bar | at melody onset | off: on a beat | off: off-beat | share at melody onset |",
         "|---|---|---|---|---|---|"]
    for m in models:
        s = summ[m]
        L.append(f"| {m} | {s['changes_per_bar']:.2f} | {s['at_mel_per_bar']:.2f} | {s['off_mel_beat_per_bar']:.2f} | "
                 f"{s['off_mel_offbeat_per_bar']:.2f} | {s['share_at_mel']:.2f} |")
    open(a.out.with_suffix(".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
