#!/usr/bin/env python3
"""Pilot of the intervention benchmark (journal/reference/RESEARCH_QUESTIONS.md #3, H7): how do the models cope with a
chord they did not choose?

Setup as Fig. 4's cold start (scripts/eval/fig4_recovery.py): Hooktheory test songs (4/4, >= 128 frames, chords in both
vocabularies), the song's first 128 frames, the model's own chords free-running against the real melody, temperature
1.0, valid continuations only (--prime 32: the first 8 beats forced to the real chords, as Fig. 4a). At beat 17 (frame --at = 64) one intervention:

  none       no intervention (the reference; = Fig. 4 cold)
  real       the song's own chord at that frame, forced as an onset and held for one beat (control)
  related    a chord sharing >= 2 notes with the real one (from the test songs' chord inventory), forced for one beat
  unrelated  a chord sharing <= 1 note with the real one, forced for one beat
  offbeat    a chord change forced one eighth note later (frame + 2): only onsets allowed there, the model picks which
             (as a space press in ReaLJam)
The imposed chord is drawn once per song (seed 0) and is the same for every model. Every run uses the same random
generator per (seed, batch) as its 'none' run, so runs are paired: identical up to the intervention.

Per run: per-frame note-in-chord; after the intervention, chord changes and on-beat changes; for real / related /
unrelated, the share of frames in the next 3 beats (after the forced beat) that keep the imposed chord.

    python scripts/eval/intervention_pilot.py [--n_songs 100] [--seeds 0 1]
"""
import argparse
import json
import random
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval")]

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["Online MLE", "ReaLchords", "GAPT", "Online MLE 7 datasets",
                                                  "GAPT 7 datasets"])
ap.add_argument("--conditions", nargs="+", default=["none", "real", "related", "unrelated", "offbeat"])
ap.add_argument("--n_songs", type=int, default=100)
ap.add_argument("--song_seed", type=int, default=0)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--frames", type=int, default=128)
ap.add_argument("--at", type=int, default=64, help="intervention frame (beat 17)")
ap.add_argument("--prime", type=int, default=0, help="force the real chords for the first N frames (32 = Fig. 4a); 0 = cold start")
ap.add_argument("--batch", type=int, default=50)
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/intervention_pilot"))
args = ap.parse_args()

import analyze_chord_onset_timing as A  # noqa: E402
from realchords.utils.data_utils import chord_symbol_pitches  # noqa: E402
from realchords.utils.eval_utils import _note_in_chord_pair  # noqa: E402

agent = A.agent_interface.Agent(compile=False, voicings_path=None)
largs = types.SimpleNamespace(dataset_name="hooktheory", dataset_split="test", max_len=512, batch_size=1,
                              frames_per_bar=16, only_4_4=True, common_vocab=True,
                              chord_names_path=str(Path(A.REALJAM_CHECKPOINT_DIR) / "chord_names_augmented.json"))


def from_start(self, melody, chord, idx=0):
    L = self.max_len_per_part
    return melody[:L], chord[:L]


def songs_for(label):
    tk = agent.tokenizer_for(label)
    ds = A.build_loader(largs, agent, label).dataset
    ds.random_crop = types.MethodType(from_start, ds)
    out = {}
    for i in range(len(ds)):
        item = ds[i]
        t = item["targets"]
        c = t[1::2]
        if int(((c != tk.pad_token) & (c != tk.eos_token)).sum()) >= args.frames:
            out[item["song_url"]] = t[:1 + 2 * args.frames].clone()
    return out


def chord_name(tok_id, tk):
    """Chord name of an onset or hold token, or None."""
    n = tk.id_to_name[int(tok_id)]
    for pre in ("CHORD_ON_", "CHORD_"):
        if n.startswith(pre):
            return n[len(pre):]
    return None


def pcs(name):
    return frozenset(p % 12 for p in chord_symbol_pitches(name))


def nic(chords, melody, tk):
    res = []
    for c, m in zip(chords, melody):
        valid, ok = _note_in_chord_pair(int(m), int(c), tk)
        res.append(float(ok) if valid else float("nan"))
    return res


def free_run(model, tk, real, gen, force):
    """force: {frame: [B] token ids or 'onsets'} -- forced tokens, or 'onsets' = only onsets allowed there."""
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
            if force.get(k) != "onsets":
                allowed[:, tk.silence_token] = True
                rows = (current >= 0).nonzero().flatten()
                allowed[rows, current[rows] - shift] = True
            lg[~allowed] = float("-inf")
            tok = torch.multinomial(F.softmax(lg, dim=-1).cpu(), 1, generator=gen).flatten().to(dev)
            f = force.get(k)
            if f is not None and f != "onsets":
                tok = f.to(dev)
            is_on = (tok >= on_lo) & (tok <= on_hi)
            current = torch.where(is_on, tok, torch.where(tok == tk.silence_token, torch.full_like(tok, -1), current))
            chords[:, k] = tok
            seq = torch.cat([seq, tok[:, None], real[:, 2 + 2 * k:3 + 2 * k]], dim=1)
            _, cache = model.net(seq[:, :-1], return_intermediates=True, cache=cache)
            logits, cache = model.net(seq, return_intermediates=True, cache=cache)
    return chords.cpu()


per_model = {m: songs_for(m) for m in args.models}
common = sorted(set.intersection(*(set(s) for s in per_model.values())))
random.Random(args.song_seed).shuffle(common)
urls = sorted(common[:args.n_songs])
ref_tk = agent.tokenizer_for(args.models[0])

# the imposed chord per song and condition, by name (the same for every model)
inventory = sorted({chord_name(t, ref_tk) for u in per_model[args.models[0]]
                    for t in per_model[args.models[0]][u][1::2].tolist() if chord_name(t, ref_tk)})
inventory = [n for n in inventory if all(f"CHORD_ON_{n}" in agent.tokenizer_for(m).name_to_id for m in args.models)]
inv_pcs = {n: pcs(n) for n in inventory}
rng = random.Random(0)
imposed = {}
for u in urls:
    real_name = chord_name(per_model[args.models[0]][u][1 + 2 * args.at], ref_tk)
    rel = [n for n in inventory if n != real_name and real_name and len(inv_pcs[n] & pcs(real_name)) >= 2]
    unrel = [n for n in inventory if real_name and len(inv_pcs[n] & pcs(real_name)) <= 1]
    imposed[u] = {"real": real_name, "related": rng.choice(rel) if rel else None,
                  "unrelated": rng.choice(unrel) if unrel else None}
keep = [u for u in urls if all(imposed[u].values())]
print(f"{len(common)} eligible songs; {len(urls)} drawn; {len(keep)} with a real, related and unrelated chord", flush=True)
urls = keep

res = {"args": vars(args), "songs": urls, "imposed": {u: imposed[u] for u in urls}, "runs": {}}
for label in args.models:
    model, tk = agent.models[label], agent.tokenizer_for(label)
    model.eval()
    real = torch.stack([per_model[label][u] for u in urls])
    hold_of = lambda n: tk.name_to_id[f"CHORD_{n}"]
    on_of = lambda n: tk.name_to_id[f"CHORD_ON_{n}"]
    res["runs"][label] = {}
    for cond in args.conditions:
        runs = []
        for seed in args.seeds:
            gen = torch.Generator().manual_seed(seed)
            for b in range(0, len(urls), args.batch):
                us = urls[b:b + args.batch]
                chunk = real[b:b + args.batch]
                force = {k: chunk[:, 1 + 2 * k].clone() for k in range(args.prime)}
                if cond in ("real", "related", "unrelated"):
                    names = [imposed[u][cond] for u in us]
                    force[args.at] = torch.tensor([on_of(n) for n in names])
                    for k in range(args.at + 1, args.at + 4):
                        force[k] = torch.tensor([hold_of(n) for n in names])
                elif cond == "offbeat":
                    force[args.at + 2] = "onsets"
                ch = free_run(model, tk, chunk, gen, force)
                for i, u in enumerate(us):
                    on_lo, on_hi = tk.chord_on_token_range
                    c = ch[i].tolist()
                    is_on = [on_lo <= t <= on_hi for t in c]
                    names = [chord_name(t, tk) for t in c]
                    after = range(args.at + 4, args.frames)
                    rec = {"song": u, "seed": seed, "nic": nic(ch[i], chunk[i, 2::2], tk),
                           "changes_after": sum(is_on[k] for k in after),
                           "on_beat_changes_after": sum(is_on[k] for k in after if k % 4 == 0),
                           "names": names}
                    if cond in ("real", "related", "unrelated"):
                        rec["keeps_imposed_next_3_beats"] = float(np.mean([names[k] == imposed[u][cond]
                                                                           for k in range(args.at + 4, args.at + 16)]))
                    runs.append(rec)
        res["runs"][label][cond] = runs
        nn = np.array([r["nic"] for r in runs], float)
        with np.errstate(invalid="ignore"):
            print(f"{label:<22} {cond:<9} nic beats 17-20 {np.nanmean(nn[:, 64:80]):.3f}  21-24 {np.nanmean(nn[:, 80:96]):.3f}"
                  f"  29-32 {np.nanmean(nn[:, 112:128]):.3f}", flush=True)

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
path = out / f"intervention_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
json.dump(res, open(path, "w"))
print("wrote", path)
