#!/usr/bin/env python3
"""Does melody density *cause* chord changes? An intervention on the melody (journal/experiments/GAPT_VS_MLE.md,
"melody-density coupling"; 2026-11-28).

Across windows, GAPT's chord-change rate follows melody onset density far more than real music (Spearman 0.77-0.89 vs
0.19-0.55). That is a correlation; dense passages may differ in other ways. Here the density is changed and nothing else:

  original   the song's melody
  dense      every note re-attacked every 2 frames (an eighth note) for its whole length: same pitches, same harmony,
             more onsets
  sparse     consecutive notes of the same pitch with no rest between merged into one: fewer onsets, same pitches
The real chords are the same in all three, so an accompanist following the harmony needs no extra changes.

Setup as Fig. 4a (scripts/eval/fig4_recovery.py): test songs (4/4, >= 128 frames, chords in both vocabularies), the
first 128 frames; primed with the real chords for 8 beats, then the model's own chords free-running against the
(modified) melody, temperature 1.0, valid continuations only; the same random generator per (seed, batch) in every
condition, so runs are paired. Songs: all eligible test songs of the seven corpora pooled (--datasets).

Per run, beats 9-32: melody onsets per bar, chord changes per bar (onsets incl. re-strikes), on-beat share of changes.
Summary per model: the means per condition and the paired differences dense - original and original - sparse, with the
ratio of added chord changes to added melody onsets; 95% bootstrap intervals over songs.

    python scripts/eval/densify_probe.py [--datasets hooktheory pop909 ...] [--seeds 0 1]
"""
import argparse
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval")]

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["Online MLE", "ReaLchords", "GAPT", "Online MLE 7 datasets",
                                                  "GAPT 7 datasets"])
ap.add_argument("--datasets", nargs="+", default=CORPORA)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--frames", type=int, default=128)
ap.add_argument("--prime", type=int, default=32)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/densify_probe"))
args = ap.parse_args()

import analyze_chord_onset_timing as A  # noqa: E402

agent = A.agent_interface.Agent(compile=False, voicings_path=None)


def from_start(self, melody, chord, idx=0):
    L = self.max_len_per_part
    return melody[:L], chord[:L]


def songs_for(label):
    tk = agent.tokenizer_for(label)
    out = {}
    for corpus in args.datasets:
        largs = types.SimpleNamespace(dataset_name=corpus, dataset_split="test", max_len=512, batch_size=1,
                                      frames_per_bar=16, only_4_4=True, common_vocab=True,
                                      chord_names_path=str(Path(A.REALJAM_CHECKPOINT_DIR) / "chord_names_augmented.json"))
        ds = A.build_loader(largs, agent, label).dataset
        ds.random_crop = types.MethodType(from_start, ds)
        for i in range(len(ds)):
            item = ds[i]
            t = item["targets"]
            c = t[1::2]
            if int(((c != tk.pad_token) & (c != tk.eos_token)).sum()) >= args.frames:
                out[f"{corpus}:{item['song_url']}"] = t[:1 + 2 * args.frames].clone()
    return out


def modify(t, tk, how):
    """Melody lane (positions 2, 4, ...) densified or sparsified; chords untouched."""
    out = t.clone()
    mel = [tk.id_to_name[int(x)] for x in out[2::2]]
    new = list(mel)
    if how == "dense":
        start = None
        for k, n in enumerate(mel):
            if n.startswith("NOTE_ON_"):
                start = k
            elif n.startswith("NOTE_") and start is not None and (k - start) % 2 == 0:
                new[k] = "NOTE_ON_" + n[len("NOTE_"):]
            elif not n.startswith("NOTE_"):
                start = None
    elif how == "sparse":
        for k in range(1, len(mel)):
            p = mel[k - 1]
            if mel[k].startswith("NOTE_ON_") and p.startswith("NOTE_"):
                pitch_prev = p[len("NOTE_ON_"):] if p.startswith("NOTE_ON_") else p[len("NOTE_"):]
                if mel[k][len("NOTE_ON_"):] == pitch_prev:
                    new[k] = "NOTE_" + pitch_prev
    out[2::2] = torch.tensor([tk.name_to_id[n] for n in new])
    return out


def free_run(model, tk, real, gen):
    on_lo, on_hi = tk.chord_on_token_range
    shift = on_lo - tk.chord_hold_token_range[0]
    B = real.shape[0]
    dev = next(model.parameters()).device
    real = real.to(dev)
    seq = real[:, :1].clone()
    current = torch.full((B,), -1, dtype=torch.long, device=dev)
    chords = torch.zeros((B, args.frames), dtype=torch.long, device=dev)
    with torch.no_grad():
        logits, cache = model.net(seq, return_intermediates=True)
        for k in range(args.frames):
            lg = logits[:, -1].float() / args.temperature
            allowed = torch.zeros_like(lg, dtype=torch.bool)
            allowed[:, on_lo:on_hi + 1] = True
            allowed[:, tk.silence_token] = True
            rows = (current >= 0).nonzero().flatten()
            allowed[rows, current[rows] - shift] = True
            lg[~allowed] = float("-inf")
            tok = torch.multinomial(F.softmax(lg, dim=-1).cpu(), 1, generator=gen).flatten().to(dev)
            if k < args.prime:
                tok = real[:, 1 + 2 * k].clone()
            is_on = (tok >= on_lo) & (tok <= on_hi)
            current = torch.where(is_on, tok, torch.where(tok == tk.silence_token, torch.full_like(tok, -1), current))
            chords[:, k] = tok
            seq = torch.cat([seq, tok[:, None], real[:, 2 + 2 * k:3 + 2 * k]], dim=1)
            _, cache = model.net(seq[:, :-1], return_intermediates=True, cache=cache)
            logits, cache = model.net(seq, return_intermediates=True, cache=cache)
    return chords.cpu()


def stats(chords, melody, tk):
    on_lo, on_hi = tk.chord_on_token_range
    names = [tk.id_to_name[int(x)] for x in melody]
    a, b = args.prime, args.frames
    bars = (b - a) / 16
    mel_on = sum(1 for n in names[a:b] if n.startswith("NOTE_ON_"))
    ch_on = [k for k in range(a, b) if on_lo <= int(chords[k]) <= on_hi]
    return {"melody_onsets_per_bar": mel_on / bars, "changes_per_bar": len(ch_on) / bars,
            "on_beat_share": (sum(1 for k in ch_on if k % 4 == 0) / len(ch_on)) if ch_on else float("nan")}


per_model = {m: songs_for(m) for m in args.models}
urls = sorted(set.intersection(*(set(s) for s in per_model.values())))
print(f"{len(urls)} songs in all models' sets ({', '.join(args.datasets)})", flush=True)
res = {"args": vars(args), "songs": urls, "runs": {}}
for label in args.models:
    model, tk = agent.models[label], agent.tokenizer_for(label)
    model.eval()
    res["runs"][label] = {}
    for cond in ("original", "dense", "sparse"):
        real = torch.stack([modify(per_model[label][u], tk, cond) if cond != "original" else per_model[label][u]
                            for u in urls])
        runs = []
        for seed in args.seeds:
            gen = torch.Generator().manual_seed(seed)
            for b0 in range(0, len(urls), args.batch):
                chunk = real[b0:b0 + args.batch]
                ch = free_run(model, tk, chunk, gen)
                for i in range(len(chunk)):
                    runs.append({"song": urls[b0 + i], "seed": seed, **stats(ch[i], chunk[i, 2::2], tk)})
        res["runs"][label][cond] = runs
        mo = np.mean([r["melody_onsets_per_bar"] for r in runs]); cb = np.mean([r["changes_per_bar"] for r in runs])
        print(f"{label:<22} {cond:<9} melody onsets/bar {mo:.2f}  chord changes/bar {cb:.2f}", flush=True)
    if label == args.models[0]:
        for cond in ("original", "dense", "sparse"):
            real = [modify(per_model[label][u], tk, cond) if cond != "original" else per_model[label][u] for u in urls]
            res.setdefault("real_chords", {})[cond] = [stats(t[1::2], t[2::2], tk) for t in real]

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
path = out / f"densify_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
json.dump(res, open(path, "w"))
print("wrote", path)
