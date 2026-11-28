#!/usr/bin/env python3
"""What happens when a chord change is forced into the history off the beat? (journal/experiments/OFFBEAT_FORCE.md;
user, 2026-11-29: "what happens when we force a chord into the history at off beat times?")

Setup as the intervention pilot's primed variant (scripts/eval/intervention_pilot.py --prime 32): test songs (4/4,
>= 128 frames, chords in both vocabularies), the song's first 128 frames, the real chords for the first 8 beats, then
the model's own chords free-running against the real melody, temperature 1.0, valid continuations only. Once, in
beat 17, a chord change is forced at one position of the beat (--at = 64, the downbeat of bar 5):

  none   no intervention (the reference)
  on+0   onsets only at frame 64 (on the beat: control for "a forced change" without the off-beat timing)
  on+1   onsets only at frame 65 (a sixteenth after the beat)
  on+2   onsets only at frame 66 (the eighth-note off-beat; = the pilot's "offbeat")
  on+3   onsets only at frame 67 (a sixteenth before the next beat)
Only the timing is imposed: the model picks which chord (re-striking the current one is allowed), as a space press
in ReaLJam. Every run uses the same random generator per (seed, batch) as its 'none' run, so a run and its 'none'
run are identical up to the forced frame.

Per run, after the forced frame (beats 18-32, frames 68-127 unless stated):
  changes_per_bar, on_beat_share, phase_share[0..3] (share of changes at frame % 4 == 0 / 1 / 2 / 3),
  next_beat_change (a change at frame 68: does the model correct to the beat at once?),
  same_beat_change (another change in the rest of the forced beat, frames at+1 .. 67),
  changes_per_bar_18_21 and _29_32 (does an effect fade?), nic_17_20 / nic_18_32 (note-in-chord),
  restrike (the forced chord is the one already sounding).
Summary: per model and condition the mean, and the paired difference condition - none, with 95% bootstrap
intervals over songs (a song's runs over all seeds kept together; 2,000 resamples, seed 0).

    python scripts/eval/offbeat_force.py [--models ...] [--datasets hooktheory ...] [--seeds 0 1]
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

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["Online MLE", "ReaLchords", "GAPT", "Online MLE 7 datasets",
                                                  "GAPT 7 datasets"])
ap.add_argument("--datasets", nargs="+", default=["hooktheory"], help="test splits; several are pooled")
ap.add_argument("--conditions", nargs="+", default=["none", "on+0", "on+1", "on+2", "on+3"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--frames", type=int, default=128)
ap.add_argument("--prime", type=int, default=32)
ap.add_argument("--at", type=int, default=64, help="first frame of the forced beat (beat 17)")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/offbeat_force"))
args = ap.parse_args()

import analyze_chord_onset_timing as A  # noqa: E402
from realchords.utils.eval_utils import _note_in_chord_pair  # noqa: E402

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
                key = item["song_url"] if len(args.datasets) == 1 else f"{corpus}:{item['song_url']}"
                out[key] = t[:1 + 2 * args.frames].clone()
    return out


def free_run(model, tk, real, gen, force):
    """force: {frame: [B] token ids or 'onsets'}: forced tokens, or 'onsets' = only onsets allowed there."""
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


def nic(chords, melody, tk, lo, hi):
    v = []
    for k in range(lo, hi):
        valid, ok = _note_in_chord_pair(int(melody[k]), int(chords[k]), tk)
        if valid:
            v.append(float(ok))
    return float(np.mean(v)) if v else float("nan")


def stats(ch, melody, tk, forced_at):
    on_lo, on_hi = tk.chord_on_token_range
    hold_lo = tk.chord_hold_token_range[0]
    c = [int(x) for x in ch]
    is_on = [on_lo <= t <= on_hi for t in c]
    lo, hi = args.at + 4, args.frames
    ons = [k for k in range(lo, hi) if is_on[k]]
    r = {"changes_per_bar": len(ons) / ((hi - lo) / 16),
         "on_beat_share": (sum(k % 4 == 0 for k in ons) / len(ons)) if ons else float("nan"),
         "next_beat_change": float(is_on[lo]),
         "changes_per_bar_18_21": sum(is_on[k] for k in range(lo, lo + 16)),
         "changes_per_bar_29_32": sum(is_on[k] for k in range(hi - 16, hi)),
         "nic_17_20": nic(c, melody, tk, args.at, args.at + 16),
         "nic_18_32": nic(c, melody, tk, lo, hi)}
    for p in range(4):
        r[f"phase_share_{p}"] = (sum(k % 4 == p for k in ons) / len(ons)) if ons else float("nan")
    if forced_at is not None:
        r["same_beat_change"] = float(any(is_on[k] for k in range(forced_at + 1, lo)))
        prev = c[forced_at - 1]
        prev_chord = prev - (on_lo - hold_lo) if on_lo <= prev <= on_hi else prev
        r["restrike"] = float(c[forced_at] - (on_lo - hold_lo) == prev_chord)
    return r


def boot(v, rng):
    """v: [n_songs] -> [estimate, lo, hi]."""
    v = np.asarray(v, float)
    est = np.nanmean(v)
    draws = [np.nanmean(v[rng.integers(0, len(v), len(v))]) for _ in range(args.boot)]
    return [float(est), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


per_model = {m: songs_for(m) for m in args.models}
urls = sorted(set.intersection(*(set(s) for s in per_model.values())))
print(f"{len(urls)} songs in all models' sets ({', '.join(args.datasets)})", flush=True)
res = {"args": vars(args), "songs": urls, "runs": {}, "summary": {}}
for label in args.models:
    model, tk = agent.models[label], agent.tokenizer_for(label)
    model.eval()
    real = torch.stack([per_model[label][u] for u in urls])
    res["runs"][label] = {}
    for cond in args.conditions:
        forced_at = None if cond == "none" else args.at + int(cond.split("+")[1])
        runs = []
        for seed in args.seeds:
            gen = torch.Generator().manual_seed(seed)
            for b0 in range(0, len(urls), args.batch):
                chunk = real[b0:b0 + args.batch]
                force = {k: chunk[:, 1 + 2 * k].clone() for k in range(args.prime)}
                if forced_at is not None:
                    force[forced_at] = "onsets"
                ch = free_run(model, tk, chunk, gen, force)
                for i in range(len(chunk)):
                    runs.append({"song": urls[b0 + i], "seed": seed, **stats(ch[i], chunk[i, 2::2], tk, forced_at)})
        res["runs"][label][cond] = runs
        print(f"{label:<22} {cond:<5} changes/bar {np.mean([r['changes_per_bar'] for r in runs]):.2f}  on-beat "
              f"{np.nanmean([r['on_beat_share'] for r in runs]):.3f}  next-beat change "
              f"{np.mean([r['next_beat_change'] for r in runs]):.3f}", flush=True)

# summary: per song mean over seeds, then bootstrap over songs
rng = np.random.default_rng(0)
idx = {u: i for i, u in enumerate(urls)}
for label in args.models:
    S = res["summary"][label] = {}
    per_song = {}
    for cond, runs in res["runs"][label].items():
        keys = [k for k in runs[0] if k not in ("song", "seed")]
        arr = {k: np.full((len(urls), len(args.seeds)), np.nan) for k in keys}
        for r in runs:
            for k in keys:
                arr[k][idx[r["song"]], args.seeds.index(r["seed"])] = r[k]
        with np.errstate(invalid="ignore"):
            per_song[cond] = {k: np.nanmean(v, axis=1) for k, v in arr.items()}
    for cond, d in per_song.items():
        S[cond] = {k: boot(v, rng) for k, v in d.items()}
        if cond != "none":
            S[f"{cond} - none"] = {k: boot(v - per_song["none"][k], rng) for k, v in d.items()
                                   if k in per_song["none"]}

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
tag = "hooktheory" if args.datasets == ["hooktheory"] else ("all7" if len(args.datasets) == 7 else "_".join(args.datasets))
path = out / f"offbeat_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
json.dump(res, open(path, "w"))
print("wrote", path)
