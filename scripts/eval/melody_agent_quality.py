#!/usr/bin/env python3
"""How good are the melodies of the melody-side models? (journal/experiments/MELODY_AGENT_QUALITY.md, 2026-11-29)

Question (user, 2026-11-29): before a co-adaptation experiment with a learned melody partner, check the quality of
the melodies GAPT's melody agent generates. Models (vocabulary v1, 5,902 tokens; journal/reference/TOKENIZERS.md):
  Melody MLE   logs/huggingface/decoder_only_online_melody_4_datasets/step=11000.ckpt (online, melody-first)
  Melody GAPT  logs/huggingface/rl_melody_gail_4_datasets/actor.pth (RL on top of the MLE; GAIL on the melody lane)
Both were trained on Hooktheory, POP909, Nottingham, Wikifonia.

Setup as Fig. 4a (scripts/eval/fig4_recovery.py), mirrored: test songs of those corpora (4/4, >= --frames frames, all
chords in v1), the first --frames frames; the real melody for the first --prime frames, then the model's own melody
free-running against the song's real chords (fed frame by frame), temperature --temperature, valid continuations only
(any note onset, silence, the hold of the sounding note); the same random generator per (seed, batch) for both models.

Per sequence, frames --prime..end, for real melody, MLE and GAPT:
  note_in_chord      share of frames with a sounding note and a chord where the note's pitch class is in the chord
  onsets_per_bar     melody note onsets per bar
  silence            share of frames with melody silence
  mean_abs_interval  mean |pitch step| between consecutive notes (semitones)
  step_share         share of intervals <= 2 semitones; leap_share: > 7 semitones
  pitch_range        max - min pitch (semitones)
  pc_entropy         entropy (bits) of the 12-bin pitch-class histogram (note frames)
  pc_l1_to_real      L1 distance of the pitch-class histogram to the real melody's (same song; 0 = same, 2 = disjoint)
  dur_entropy        entropy (bits) of note durations (frames, capped at 16)
  max_repeat_onsets  longest run of onsets of the same pitch
Summary: means with 95 % bootstrap intervals over songs (seeds averaged per song). MIDI of --midi songs (real chords with
real / MLE / GAPT melody) for listening.

    python scripts/eval/melody_agent_quality.py [--datasets hooktheory pop909 nottingham wikifonia] [--seeds 0 1]
"""
import argparse
import copy
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from realchords.dataset.hooktheory_dataloader import HooktheoryDataset  # noqa: E402
from realchords.lit_module.decoder_only import LitDecoder  # noqa: E402
from realchords.utils.data_utils import chord_symbol_pitches  # noqa: E402
from realchords.utils.experiment_utils import DATASET_CACHE_DIRS  # noqa: E402
from realchords.utils.inference_utils import load_lit_model, load_rl_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=["hooktheory", "pop909", "nottingham", "wikifonia"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--frames", type=int, default=256)
ap.add_argument("--prime", type=int, default=32)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--max_songs", type=int, default=0, help="0 = all eligible")
ap.add_argument("--midi", type=int, default=6)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/melody_agent_quality"))
args = ap.parse_args()

HF = REPO / "logs/huggingface"
VOCAB = REPO / "data/cache/old_chord_names_augmented.json"
DEV = torch.device(args.device)

mle, tk, _ = load_lit_model(model_path=str(HF / "decoder_only_online_melody_4_datasets/step=11000.ckpt"),
                            lit_module_cls=LitDecoder, batch_size=args.batch, compile=False,
                            override_args={"DecoderTransformer.dropout": 0.0, "chord_names_path": str(VOCAB)})
assert tk.num_tokens == 5902, f"melody MLE tokenizer has {tk.num_tokens} tokens, expected v1 (5,902)"
gapt = load_rl_model(model_path=str(HF / "rl_melody_gail_4_datasets/actor.pth"), model=copy.deepcopy(mle), compile=False)
MODELS = {"Melody MLE": mle.eval().to(DEV), "Melody GAPT": gapt.eval().to(DEV)}

NAME = tk.id_to_name
ON_LO, ON_HI = tk.note_on_token_range
SIL = tk.silence_token
HOLD_OF_ON = {i: tk.name_to_id["NOTE_" + NAME[i][len("NOTE_ON_"):]] for i in range(ON_LO, ON_HI + 1)}
ON_OF_HOLD = {v: k for k, v in HOLD_OF_ON.items()}


def pitch(tok):
    n = NAME.get(int(tok), "")
    if n.startswith("NOTE_ON_"):
        return int(n[len("NOTE_ON_"):])
    if n.startswith("NOTE_"):
        return int(n[len("NOTE_"):])
    return None


_PCS = {}


def chord_pcs(tok):
    n = NAME.get(int(tok), "")
    for pre in ("CHORD_ON_", "CHORD_"):
        if n.startswith(pre):
            name = n[len(pre):]
            if name not in _PCS:
                _PCS[name] = frozenset(p % 12 for p in chord_symbol_pitches(name))
            return _PCS[name]
    return None


def songs():
    out = {}
    for corpus in args.datasets:
        ds = HooktheoryDataset(cache_dir=DATASET_CACHE_DIRS[corpus], split="test", model_type="decoder_only",
                               model_part="melody", max_len=512, data_augmentation=False,
                               load_augmented_chord_names=True, chord_names_path=str(VOCAB))
        assert ds.tokenizer.name_to_id == tk.name_to_id
        ds.data = [it for it in ds.data if {(m.get("beats_per_bar"), m.get("beat_unit"))
                                            for m in it["annotations"].get("meters") or []} == {(4, 4)}]
        ds.random_crop = lambda melody, chord, idx=0, ds=ds: (melody[:ds.max_len_per_part], chord[:ds.max_len_per_part])
        n0 = len(out)
        for i in range(len(ds)):
            try:
                it = ds[i]
            except KeyError:  # a chord missing from v1
                continue
            t = it["targets"]  # BOS, m0, c0, m1, c1, ...
            m = t[1::2]
            if int(((m != tk.pad_token) & (m != tk.eos_token)).sum()) >= args.frames:
                out[f"{corpus}:{it['song_id']}"] = t[:1 + 2 * args.frames].clone()
        print(f"{corpus}: {len(out) - n0} eligible test songs", flush=True)
    keys = sorted(out)
    if args.max_songs:
        keys = keys[:args.max_songs]
    return keys, torch.stack([out[k] for k in keys])


@torch.no_grad()
def free_run(model, real, gen):
    B = real.shape[0]
    real = real.to(DEV)
    seq = real[:, :1].clone()
    cur = torch.full((B,), -1, dtype=torch.long, device=DEV)  # hold token of the sounding note, -1 = none
    mel = torch.zeros((B, args.frames), dtype=torch.long, device=DEV)
    logits, cache = model.net(seq, return_intermediates=True)
    for k in range(args.frames):
        lg = logits[:, -1].float() / args.temperature
        allowed = torch.zeros_like(lg, dtype=torch.bool)
        allowed[:, ON_LO:ON_HI + 1] = True
        allowed[:, SIL] = True
        rows = (cur >= 0).nonzero().flatten()
        allowed[rows, cur[rows]] = True
        lg[~allowed] = float("-inf")
        tok = torch.multinomial(F.softmax(lg, -1).cpu(), 1, generator=gen).flatten().to(DEV)
        if k < args.prime:
            tok = real[:, 1 + 2 * k].clone()
        is_on = (tok >= ON_LO) & (tok <= ON_HI)
        hold = torch.tensor([HOLD_OF_ON.get(int(x), -1) for x in tok.tolist()], device=DEV)
        cur = torch.where(is_on, hold, torch.where(tok == SIL, torch.full_like(tok, -1), cur))
        mel[:, k] = tok
        seq = torch.cat([seq, tok[:, None], real[:, 2 + 2 * k:3 + 2 * k]], dim=1)
        _, cache = model.net(seq[:, :-1], return_intermediates=True, cache=cache)
        logits, cache = model.net(seq, return_intermediates=True, cache=cache)
    return mel.cpu()


def entropy(counts):
    tot = sum(counts.values())
    return -sum(c / tot * math.log2(c / tot) for c in counts.values() if c) if tot else float("nan")


def stats(mel, chords, real_mel):
    a = args.prime
    mel, chords, real_mel = mel[a:].tolist(), chords[a:].tolist(), real_mel[a:].tolist()
    bars = len(mel) / 16
    fit, n_fit, onsets, sil, pcs, durs, pitches = 0, 0, 0, 0, Counter(), Counter(), []
    run, best, last_on, d = 0, 0, None, 0
    for t, c in zip(mel, chords):
        p, cp = pitch(t), chord_pcs(c)
        if t == SIL:
            sil += 1
        if p is not None:
            pcs[p % 12] += 1
            if cp:
                n_fit += 1
                fit += (p % 12) in cp
        if ON_LO <= t <= ON_HI:
            onsets += 1
            pitches.append(p)
            run = run + 1 if p == last_on else 1
            best, last_on = max(best, run), p
            if d:
                durs[min(d, 16)] += 1
            d = 1
        elif p is not None and d:
            d += 1
        else:
            if d:
                durs[min(d, 16)] += 1
            d = 0
    if d:
        durs[min(d, 16)] += 1
    iv = [abs(b - a_) for a_, b in zip(pitches, pitches[1:])]
    real_pcs = Counter(pitch(t) % 12 for t in real_mel if pitch(t) is not None)
    h = np.array([pcs[i] for i in range(12)], float)
    r = np.array([real_pcs[i] for i in range(12)], float)
    l1 = float(np.abs(h / h.sum() - r / r.sum()).sum()) if h.sum() and r.sum() else float("nan")
    return {"note_in_chord": fit / n_fit if n_fit else float("nan"), "onsets_per_bar": onsets / bars,
            "silence": sil / len(mel), "mean_abs_interval": float(np.mean(iv)) if iv else float("nan"),
            "step_share": float(np.mean([x <= 2 for x in iv])) if iv else float("nan"),
            "leap_share": float(np.mean([x > 7 for x in iv])) if iv else float("nan"),
            "pitch_range": float(max(pitches) - min(pitches)) if pitches else float("nan"),
            "pc_entropy": entropy(pcs), "pc_l1_to_real": l1, "dur_entropy": entropy(durs),
            "max_repeat_onsets": float(best)}


def boot(v, rng, n=2000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    keys, real = songs()
    print(f"{len(keys)} songs", flush=True)
    per = {"Real": [stats(real[i, 1::2], real[i, 2::2], real[i, 1::2]) for i in range(len(keys))]}
    gen_mel = {}
    for label, model in MODELS.items():
        runs = []
        for seed in args.seeds:
            g = torch.Generator().manual_seed(seed)
            mels = torch.cat([free_run(model, real[b:b + args.batch], g) for b in range(0, len(keys), args.batch)])
            gen_mel[(label, seed)] = mels
            runs.append([stats(mels[i], real[i, 2::2], real[i, 1::2]) for i in range(len(keys))])
        per[label] = [{k: float(np.nanmean([r[i][k] for r in runs])) for k in runs[0][0]} for i in range(len(keys))]
        print(f"{label}: done", flush=True)
    rng = np.random.default_rng(0)
    summary = {src: {k: boot([s[k] for s in rows], rng) for k in rows[0]} for src, rows in per.items()}
    by_corpus = {}
    for c in args.datasets:
        idx = [i for i, k in enumerate(keys) if k.startswith(c + ":")]
        if idx:
            by_corpus[c] = {src: {k: float(np.nanmean([rows[i][k] for i in idx])) for k in rows[0]} for src, rows in per.items()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"melody_quality_{stamp}.json"
    json.dump({"args": vars(args), "songs": keys, "summary": summary, "by_corpus": by_corpus, "per_song": per},
              open(path, "w"))
    print(f"\n{'metric':<20}" + "".join(f"{s:>26}" for s in summary))
    for k in summary["Real"]:
        print(f"{k:<20}" + "".join(f"{v[k][0]:>10.3f} [{v[k][1]:.3f},{v[k][2]:.3f}]" for v in summary.values()))
    if args.midi:
        mdir = out / f"midi_{stamp}"
        mdir.mkdir(exist_ok=True)
        step = max(1, len(keys) // args.midi)
        for j in range(0, len(keys), step)[:args.midi]:
            ch = real[j, 2::2].numpy()
            tag = keys[j].replace(":", "_").replace("/", "_")[:60]
            tk.decode_to_midi(chord_frames=ch, melody_frames=real[j, 1::2].numpy()).write(str(mdir / f"{j:03d}_{tag}_real.mid"))
            for label in MODELS:
                m = gen_mel[(label, args.seeds[0])][j].numpy()
                tk.decode_to_midi(chord_frames=ch, melody_frames=m).write(
                    str(mdir / f"{j:03d}_{tag}_{label.replace(' ', '_')}.mid"))
        print("midi:", mdir)
    print("wrote", path)


if __name__ == "__main__":
    main()
