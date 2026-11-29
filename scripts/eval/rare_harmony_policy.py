#!/usr/bin/env python3
"""Do the policies play less rich or borrowed harmony than real music? The policy half of the rare-harmony probe
(scripts/eval/rare_harmony_probe.py; journal/experiments/REWARD_PROBE.md, "Rare harmony", 2026-11-29).

Generation as the densify probe (scripts/eval/densify_probe.py, condition "original"): all eligible test songs of the
seven corpora pooled (4/4, >= 128 frames, chords in both vocabularies), the first 128 frames, the real chords for 8
beats, then the model's own chords against the real melody, temperature 1.0, 2 seeds.

Per run, beats 9-32, share of sounding chord frames whose chord is
  extended    quality outside triads, 7th chords, 6ths, sus and power chords (as rare_harmony_probe.py, simplify_ext)
  non_triad   anything but a plain major / minor / diminished / augmented triad in root position (simplify_all)
  slash       a slash chord (inversion or other bass)
  nondiatonic (Hooktheory songs with one annotated key) a pitch class outside the key's scale
and the number of distinct chords. Real chords over the same frames as reference. Summary: mean per model with 95%
bootstrap intervals over songs (a song's seeds together), pooled and per corpus.

    python scripts/eval/rare_harmony_policy.py [--datasets ...] [--seeds 0 1]
"""
import argparse
import json
import re
import sys
import types
from collections import defaultdict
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
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/reward_probe"))
args = ap.parse_args()

import analyze_chord_onset_timing as A  # noqa: E402
from realchords.utils.eval_utils import _chord_pitch_class_set  # noqa: E402

agent = A.agent_interface.Agent(compile=False, voicings_path=None)
PC = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}
BASIC = {"", "m", "o", "+", "7", "maj7", "m7", "m7b5", "o7", "6", "m6", "sus2", "sus4", "sus", "5", "mmaj7"}
TRIADS = {"", "m", "o", "+"}


def split(s):
    m = re.match(r"^([A-G]b?)(.*)$", s)
    return m.group(1), m.group(2).split("/")[0], "/" in m.group(2)


def hooktheory_keys():
    by = defaultdict(set)
    for line in open(REPO / "data/cache/hooktheory/test.jsonl"):
        it = json.loads(line)
        by[it["hooktheory"]["urls"]["song"]].add(
            tuple((k["tonic_pitch_class"], tuple(k["scale_degree_intervals"])) for k in it["annotations"]["keys"]))
    out = {}
    for u, v in by.items():
        if len(v) == 1 and len(next(iter(v))) == 1:
            tonic, steps = next(iter(v))[0]
            scale = [tonic]
            for s in steps:
                scale.append((scale[-1] + s) % 12)
            out[u] = set(scale[:7])
    return out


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


def free_run(model, tk, real, gen):
    """As densify_probe.free_run: primed --prime frames, then the model's chords against the real melody."""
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


def stats(chords, tk, scale):
    on_lo, on_hi = tk.chord_on_token_range
    shift = on_lo - tk.chord_hold_token_range[0]
    syms = []
    for k in range(args.prime, args.frames):
        x = int(chords[k])
        if on_lo <= x <= on_hi:
            n = tk.id_to_name[x]
        elif tk.chord_hold_token_range[0] <= x <= tk.chord_hold_token_range[1]:
            n = tk.id_to_name[x + shift]
        else:
            continue
        syms.append(n[len("CHORD_ON_"):])
    if not syms:
        return None
    sp = [split(s) for s in syms]
    r = {"extended": float(np.mean([q not in BASIC for _, q, _ in sp])),
         "non_triad": float(np.mean([q not in TRIADS or sl for _, q, sl in sp])),
         "slash": float(np.mean([sl for _, _, sl in sp])), "distinct": len(set(syms))}
    if scale is not None:
        r["nondiatonic"] = float(np.mean([not ((_chord_pitch_class_set(s) or frozenset()) <= scale) for s in syms]))
    return r


def boot(per_song):
    x = np.asarray(per_song, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), int(len(x))]


keys = hooktheory_keys()
per_model = {m: songs_for(m) for m in args.models}
urls = sorted(set.intersection(*(set(s) for s in per_model.values())))
print(f"{len(urls)} songs in all models' sets ({', '.join(args.datasets)}); "
      f"{sum(u.split(':', 1)[1] in keys for u in urls if u.startswith('hooktheory:'))} Hooktheory songs with one key",
      flush=True)
scale_of = {u: keys.get(u.split(":", 1)[1]) if u.startswith("hooktheory:") else None for u in urls}
res = {"args": vars(args), "songs": urls, "runs": {}, "summary": {}}
tk0 = agent.tokenizer_for(args.models[0])
res["runs"]["Real"] = [{"song": u, "seed": -1, **(stats(per_model[args.models[0]][u][1::2], tk0, scale_of[u]) or {})}
                       for u in urls]
for label in args.models:
    model, tk = agent.models[label], agent.tokenizer_for(label)
    model.eval()
    real = torch.stack([per_model[label][u] for u in urls])
    runs = []
    for seed in args.seeds:
        gen = torch.Generator().manual_seed(seed)
        for b0 in range(0, len(urls), args.batch):
            ch = free_run(model, tk, real[b0:b0 + args.batch], gen)
            for i in range(len(ch)):
                s = stats(ch[i], tk, scale_of[urls[b0 + i]])
                runs.append({"song": urls[b0 + i], "seed": seed, **(s or {})})
    res["runs"][label] = runs
    print(f"{label}: done", flush=True)

KEYS = ["extended", "non_triad", "slash", "nondiatonic", "distinct"]
for label, runs in res["runs"].items():
    by = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for k in KEYS:
            if k in r:
                by[r["song"]][k].append(r[k])
    song_means = {u: {k: float(np.mean(v)) for k, v in kv.items()} for u, kv in by.items()}
    res["summary"][label] = {"pooled": {k: boot([m[k] for m in song_means.values() if k in m]) for k in KEYS},
                             "by_corpus": {}}
    for c in args.datasets:
        sel = [m for u, m in song_means.items() if u.startswith(c + ":")]
        if sel:
            res["summary"][label]["by_corpus"][c] = {k: boot([m[k] for m in sel if k in m]) for k in KEYS
                                                     if any(k in m for m in sel)}
print("\nshare of chord frames, beats 9-32 (pooled): extended / non-triad / slash / non-diatonic (Hooktheory keyed) / "
      "distinct chords")
for label, s in res["summary"].items():
    p = s["pooled"]
    print(f"{label:<22} " + "  ".join(f"{k} {p[k][0]:.3f} [{p[k][1]:.3f},{p[k][2]:.3f}]" for k in KEYS), flush=True)
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
path = out / f"rare_harmony_policy_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
json.dump(res, open(path, "w"))
print("wrote", path)
