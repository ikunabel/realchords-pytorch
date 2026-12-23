#!/usr/bin/env python3
"""Where the real song repeats a bar, does the model repeat its own chords? (journal/experiments/GAPT_VS_MLE.md,
"Do the models repeat their chords where the song repeats?", 2026-12-22.)

User-study observation: the models' progressions "struggle to come back to the tonic and give the song a natural
structure". A look at Hooktheory songs showed the pattern behind it: the excerpts are mostly loops, the real chords
repeat where the melody repeats, the online MLE keeps a loop of its own, the RL models play something new at every
repetition. This measures it, using the ground truth only to find *where* the song repeats; the model's own chords are
compared with each other, so a consistent reharmonisation counts as consistent.

Setup as densify_probe.py: test songs (4/4, >= --frames frames, first window per song), the first --frames frames,
primed with the real chords for --prime frames, then the model's chords free-running against the real melody (valid
continuations only). Bars after the priming are compared in pairs:
  repeat          the real chords of the two bars are identical (chord symbol per frame)
  repeat+melody   ... and the melody tokens too
  non-repeat      the real chords differ (the model's consistency here is its chance level)
Per model, decoding and seed: the share of the 16 frames on which the model plays the same chord symbol in both bars of
a pair, pooled over pairs; gap = repeat - non-repeat (how much more the model repeats itself where the song does).
95% bootstrap intervals over songs (seeds averaged per song first). Real chords: 1.0 on repeat pairs by definition.

    python scripts/eval/repetition_consistency.py [--datasets hooktheory ...] [--seeds 0 1 2]
        [--decodings 1.0 0.8 greedy] [--songs 0 (= all)]
"""
import argparse
import itertools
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
ap.add_argument("--datasets", nargs="+", default=["hooktheory"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--decodings", nargs="+", default=["1.0", "0.8", "greedy"], help="temperatures or 'greedy'")
ap.add_argument("--songs", type=int, default=0, help="random sample of songs per corpus (0 = all eligible)")
ap.add_argument("--frames", type=int, default=128)
ap.add_argument("--prime", type=int, default=32)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/repetition_consistency"))
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)

import analyze_chord_onset_timing as A  # noqa: E402

agent = A.agent_interface.Agent(compile=False, voicings_path=None)
FPB = 16  # frames per 4/4 bar


def from_start(self, melody, chord, idx=0):
    L = self.max_len_per_part
    return melody[:L], chord[:L]


def songs_for(label, corpus):
    """As densify_probe.songs_for: test songs with >= --frames frames, first window per song, from its start."""
    tk = agent.tokenizer_for(label)
    largs = types.SimpleNamespace(dataset_name=corpus, dataset_split="test", max_len=512, batch_size=1,
                                  frames_per_bar=FPB, only_4_4=True, common_vocab=True,
                                  chord_names_path=str(Path(A.REALJAM_CHECKPOINT_DIR) / "chord_names_augmented.json"))
    ds = A.build_loader(largs, agent, label).dataset
    ds.random_crop = types.MethodType(from_start, ds)
    out = {}
    for i in range(len(ds)):
        item = ds[i]
        t = item["targets"]
        c = t[1::2]
        if int(((c != tk.pad_token) & (c != tk.eos_token)).sum()) >= args.frames:
            out.setdefault(item["song_url"], t[:1 + 2 * args.frames].clone())
    return out


def free_run(model, tk, real, gen, decoding):
    """As densify_probe.free_run, with greedy or a temperature."""
    on_lo, on_hi = tk.chord_on_token_range
    shift = on_lo - tk.chord_hold_token_range[0]
    dev = next(model.parameters()).device
    real = real.to(dev)
    B = real.shape[0]
    seq = real[:, :1].clone()
    current = torch.full((B,), -1, dtype=torch.long, device=dev)
    chords = torch.zeros((B, args.frames), dtype=torch.long, device=dev)
    with torch.no_grad():
        logits, cache = model.net(seq, return_intermediates=True)
        for k in range(args.frames):
            lg = logits[:, -1].float()
            allowed = torch.zeros_like(lg, dtype=torch.bool)
            allowed[:, on_lo:on_hi + 1] = True
            allowed[:, tk.silence_token] = True
            rows = (current >= 0).nonzero().flatten()
            allowed[rows, current[rows] - shift] = True
            lg[~allowed] = float("-inf")
            if decoding == "greedy":
                tok = lg.argmax(-1)
            else:
                tok = torch.multinomial(F.softmax(lg / float(decoding), dim=-1).cpu(), 1, generator=gen).flatten().to(dev)
            if k < args.prime:
                tok = real[:, 1 + 2 * k].clone()
            is_on = (tok >= on_lo) & (tok <= on_hi)
            current = torch.where(is_on, tok, torch.where(tok == tk.silence_token, torch.full_like(tok, -1), current))
            chords[:, k] = tok
            seq = torch.cat([seq, tok[:, None], real[:, 2 + 2 * k:3 + 2 * k]], dim=1)
            _, cache = model.net(seq[:, :-1], return_intermediates=True, cache=cache)
            logits, cache = model.net(seq, return_intermediates=True, cache=cache)
    return chords.cpu()


def symbols(tk, toks):
    """Chord symbol per frame; onset and hold of the same chord map to the same symbol."""
    out = []
    for t in toks:
        n = tk.id_to_name[int(t)]
        out.append(n[len("CHORD_ON_"):] if n.startswith("CHORD_ON_") else n[len("CHORD_"):] if n.startswith("CHORD_")
                   else n)
    return out


def bar(seq, b):
    return tuple(seq[FPB * b:FPB * (b + 1)])


def agreement(x, y):
    return float(np.mean([a == b for a, b in zip(x, y)]))


KINDS = ("repeat", "repeat+melody", "non-repeat")
BARS = range(args.prime // FPB + (args.prime % FPB > 0), args.frames // FPB)


def pairs_of(real, tk):
    rc = symbols(tk, real[1::2][:args.frames])
    rm = [int(x) for x in real[2::2][:args.frames]]
    P = {k: [] for k in KINDS}
    for b1, b2 in itertools.combinations(BARS, 2):
        if bar(rc, b1) == bar(rc, b2):
            P["repeat"].append((b1, b2))
            if bar(rm, b1) == bar(rm, b2):
                P["repeat+melody"].append((b1, b2))
        else:
            P["non-repeat"].append((b1, b2))
    return P


def pooled(per_song, songs):
    """Pooled over pairs: {kind: mean} from per-song (sum, count)."""
    out = {}
    for k in KINDS:
        s = sum(per_song[u][k][0] for u in songs)
        n = sum(per_song[u][k][1] for u in songs)
        out[k] = s / n if n else float("nan")
    out["gap"] = out["repeat"] - out["non-repeat"]
    return out


def main():
    rng = np.random.default_rng(0)
    res = {"args": vars(args), "corpora": {}}
    for corpus in args.datasets:
        per_model = {m: songs_for(m, corpus) for m in args.models}
        urls = sorted(set.intersection(*(set(s) for s in per_model.values())))
        if args.songs:
            random.Random(0).shuffle(urls)
            urls = sorted(urls[:args.songs])
        tk0 = agent.tokenizer_for(args.models[0])
        pairs = {u: pairs_of(per_model[args.models[0]][u], tk0) for u in urls}
        counts = {k: sum(len(p[k]) for p in pairs.values()) for k in KINDS}
        print(f"\n{corpus}: {len(urls)} songs; bar pairs " + ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)
        cres = {"songs": urls, "pair_counts": counts, "runs": {}}
        for label in args.models:
            model, tk = agent.models[label], agent.tokenizer_for(label)
            model.eval()
            for dec in args.decodings:
                # per song: (sum of agreements, number of pairs) per kind, summed over seeds
                per_song = {u: {k: [0.0, 0] for k in KINDS} for u in urls}
                for seed in (args.seeds if dec != "greedy" else args.seeds[:1]):  # greedy is deterministic
                    gen = torch.Generator().manual_seed(seed)
                    for b0 in range(0, len(urls), args.batch):
                        us = urls[b0:b0 + args.batch]
                        ch = free_run(model, tk, torch.stack([per_model[label][u] for u in us]), gen, dec)
                        for i, u in enumerate(us):
                            sy = symbols(tk, ch[i])
                            for k in KINDS:
                                for b1, b2 in pairs[u][k]:
                                    per_song[u][k][0] += agreement(bar(sy, b1), bar(sy, b2))
                                    per_song[u][k][1] += 1
                est = pooled(per_song, urls)
                boots = [pooled(per_song, list(rng.choice(urls, len(urls)))) for _ in range(args.boot)]
                ci = {k: [float(np.nanpercentile([b[k] for b in boots], 2.5)),
                          float(np.nanpercentile([b[k] for b in boots], 97.5))] for k in est}
                cres["runs"][f"{label}/{dec}"] = {"estimate": est, "ci95": ci}
                print(f"  {label:<24}{dec:<8} repeat {est['repeat']:.2f}  +melody {est['repeat+melody']:.2f}  "
                      f"non-repeat {est['non-repeat']:.2f}  gap {est['gap']:+.2f} "
                      f"[{ci['gap'][0]:+.2f}, {ci['gap'][1]:+.2f}]", flush=True)
        res["corpora"][corpus] = cres
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"repetition_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
