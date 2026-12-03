#!/usr/bin/env python3
"""Do the reward models reward chord changes that follow the melody *more* than real music does? And how much of the
harmony models' judgement is key detection? (journal/experiments/REWARD_PROBE.md, "Over-alignment"; 2026-11-29)

Hypothesis (journal/reference/RESEARCH_QUESTIONS.md, "The negatives define the lens"): the rhythm-discriminative model
is trained against random re-pairings, whose chord changes align with the melody *less* than real music's, never
more; so its score may rise monotonically with alignment, with no penalty for over-alignment (GAPT's over-tracking).

Part O, over-alignment (all eligible test songs of --dataset, first --frames frames; the songs of reward_probe.py).
Paired edits of the chord lane, everything else unchanged:
  restrike_melon_p25/50/100  re-attack the sounding chord at 25 / 50 / 100 % of the frames with a melody note onset
                             where the chord lane holds a chord (harmony unchanged; random subset, seed per song)
  restrike_melon_offbeat     only those melody onsets off the beat (frame % 4 != 0)
  restrike_beat              re-attack the sounding chord on every beat
  restrike_8th               re-attack the sounding chord on every eighth note
  follow_melon               at every melody onset where the sounding chord lacks the note and one of the song's
                             chords has it: change to the song's most frequent such chord (held to the next change)
Per variant and model: mean score change (edited - real) with 95 % bootstrap CI over songs, share of songs up, and
the chord changes per bar of real and edited chords.

Part K, key test (Hooktheory test sections with one annotated key; --family's harmony models): for each song, its
melody with the chords of --k_neg other songs in the same key (tonic + mode) and --k_neg in a different key. AUC = share
of (true, negative) pairs with true > negative; d' = (mean true - mean negative) / sqrt(mean of the variances).
Extends scripts/eval/recall/eval_reward_pair_separation.py (Hooktheory contrastive only) to the discriminative
models and to the 7-set family.

    python scripts/eval/reward_overalign_probe.py --family hooktheory|7sets [--dataset hooktheory ...]
"""
import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--family", choices=["hooktheory", "7sets"], default="hooktheory")
ap.add_argument("--dataset", nargs="+", default=["hooktheory"])
ap.add_argument("--frames", type=int, default=256)
ap.add_argument("--k_neg", type=int, default=20)
ap.add_argument("--parts", nargs="+", default=["O", "K"])
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/reward_probe"))
ap.add_argument("--kinds", nargs="+", default=None, help="reward model kinds (reward_probe.py --kinds)")
ap.add_argument("--rhythm_disc", nargs="+", default=None, help="replacement rhythm-discriminative checkpoints")
ap.add_argument("--tag", default="", help="suffix of the output file name")
args = ap.parse_args()

# reward_probe.py configures models, vocabulary and songs from its own argv at import
sys.argv = ["reward_probe.py", "--family", args.family, "--dataset", *args.dataset, "--n_songs", "0",
            "--frames", str(args.frames), "--device", args.device]
if args.kinds:
    sys.argv += ["--kinds", *args.kinds]
if args.rhythm_disc:
    sys.argv += ["--rhythm_disc", *args.rhythm_disc]
sys.path[:0] = [str(REPO / "scripts/eval"), str(REPO / "scripts/eval/recall")]
import reward_probe as P  # noqa: E402

FPB = 4


def changes_per_bar(c):
    return sum(P.is_on(int(x)) for x in c) / (len(c) / 16)


def restrike(c, frames):
    c = c.clone()
    for f in frames:
        if P.is_hold(int(c[f])):
            c[f] = int(c[f]) + P.SHIFT
    return c


def melon_frames(c, m):
    return [f for f in range(1, len(c)) if P.note_on(m[f]) and P.is_hold(int(c[f]))]


def follow_melon(c, m):
    chords = P.song_chords(c)
    c = c.clone()
    for f in range(1, len(c)):
        cur = P.chord_id(int(c[f]))
        if not P.note_on(m[f]) or cur < 0 or P.fits(m[f], cur):
            continue
        fit = [x for x in chords if x != cur and P.fits(m[f], x)]
        if fit:
            c = P.insert(c, f, fit[0])
    return c


def part_o(songs):
    var = {k: [] for k in ("restrike_melon_p25", "restrike_melon_p50", "restrike_melon_p100", "restrike_melon_offbeat",
                           "restrike_beat", "restrike_8th", "follow_melon")}
    cpb = {k: [] for k in ["real", *var]}
    real_cpb = []
    for i, t in enumerate(songs):
        c, m = P.lanes(t)
        rng = random.Random(i)
        mf = melon_frames(c, m)
        edits = {}
        for p in (25, 50, 100):
            edits[f"restrike_melon_p{p}"] = restrike(c, rng.sample(mf, round(len(mf) * p / 100)))
        edits["restrike_melon_offbeat"] = restrike(c, [f for f in mf if f % FPB])
        edits["restrike_beat"] = restrike(c, range(FPB, len(c), FPB))
        edits["restrike_8th"] = restrike(c, range(2, len(c), 2))
        edits["follow_melon"] = follow_melon(c, m)
        cpb["real"].append(changes_per_bar(c))
        real_cpb.append(changes_per_bar(c))
        for k, e in edits.items():
            var[k].append(P.interleave(e, m))
            cpb[k].append(changes_per_bar(e))
    return ({k: torch.stack(v) for k, v in var.items()}, {k: float(np.mean(v)) for k, v in cpb.items()},
            np.array(real_cpb))


def load_keyed_songs():
    """Hooktheory test sections (4/4, >= frames, one annotated key): {song_id: (tokens, key)}."""
    from eval_reward_pair_separation import load_hooktheory_keys
    keys = load_hooktheory_keys("test")
    ds = P.HooktheoryDataset(cache_dir=P.DATASET_CACHE_DIRS["hooktheory"], split="test", model_type="decoder_only",
                             model_part="chord", max_len=512, data_augmentation=False, load_augmented_chord_names=True,
                             chord_names_path=str(P.VOCAB))
    ds.data = [it for it in ds.data
               if {(m.get("beats_per_bar"), m.get("beat_unit")) for m in it["annotations"].get("meters") or []} == {(4, 4)}]
    ds.random_crop = lambda melody, chord, idx=0, ds=ds: (melody[:ds.max_len_per_part], chord[:ds.max_len_per_part])
    out = {}
    for i in range(len(ds)):
        try:
            it = ds[i]
        except KeyError:
            continue
        t = it["targets"]
        c = t[1::2]
        if it["song_id"] in keys and int(((c != P.tk.pad_token) & (c != P.tk.eos_token)).sum()) >= args.frames:
            out[it["song_id"]] = (t[:1 + 2 * args.frames].clone(), keys[it["song_id"]])
    return out


def part_k(keyed):
    ids = sorted(keyed)
    by_key = {}
    for s in ids:
        by_key.setdefault(keyed[s][1], []).append(s)
    rng = random.Random(0)
    true, neg_same, neg_diff, owner_same, owner_diff = [], [], [], [], []
    for i, s in enumerate(ids):
        t, k = keyed[s]
        same = [x for x in by_key[k] if x != s]
        diff = [x for x in ids if keyed[x][1] != k]
        if not same:
            continue
        c, m = P.lanes(t)
        true.append(t)
        for pool, store, own in ((same, neg_same, owner_same), (diff, neg_diff, owner_diff)):
            for x in rng.sample(pool, min(args.k_neg, len(pool))):
                store.append(P.interleave(P.lanes(keyed[x][0])[0], m))
                own.append(len(true) - 1)
    return torch.stack(true), torch.stack(neg_same), torch.stack(neg_diff), np.array(owner_same), np.array(owner_diff)


def sep(true, neg, owner):
    t = true[owner]
    auc = float(np.mean((t > neg) + 0.5 * (t == neg)))
    d = float((true.mean() - neg.mean()) / np.sqrt(0.5 * (true.var() + neg.var())))
    return {"auc": auc, "d_prime": d}


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res = {"args": vars(args), "models": {k: [r for r, _ in v] for k, v in P.MODELS.items()}}
    jobs = {}
    if "O" in args.parts:
        urls, songs = P.load_songs()
        res["O"] = {"n_songs": len(songs)}
        variants, cpb, real_cpb = part_o(songs)
        res["O"]["changes_per_bar"] = cpb
        jobs["O/real"] = torch.stack(songs)
        jobs.update({f"O/{k}": v for k, v in variants.items()})
        print("changes per bar:", {k: round(v, 2) for k, v in cpb.items()}, flush=True)
    if "K" in args.parts:
        keyed = load_keyed_songs()
        true, ns, nd, os_, od = part_k(keyed)
        res["K"] = {"n_songs": len(true), "neg_same_per_song": len(ns) / len(true), "neg_diff_per_song": len(nd) / len(true)}
        print(f"key test: {len(true)} sections, {res['K']['neg_same_per_song']:.1f} same-key / "
              f"{res['K']['neg_diff_per_song']:.1f} different-key negatives each", flush=True)
        jobs.update({"K/true": true, "K/neg_same": ns, "K/neg_diff": nd})
    scores = {}
    for kind, runs in P.MODELS.items():
        for run, ckpt in runs:
            fn = P.load(kind, run, ckpt)
            names = [n for n in jobs if n.startswith("O/") or kind in ("contrastive", "discriminative")]
            scores[run] = {n: P.score(fn, jobs[n]) for n in names}
            print(f"  scored {run}", flush=True)
            del fn
    if "O" in args.parts:
        res["O"]["table"] = {}
        for v in [n for n in jobs if n.startswith("O/") and n != "O/real"]:
            res["O"]["table"][v] = {}
            for kind, runs in P.MODELS.items():
                d = [scores[r][v] - scores[r]["O/real"] for r, _ in runs]
                res["O"]["table"][v][kind] = P.summarise(np.mean(d, axis=0))
                for (r, _), x in zip(runs, d):
                    res["O"]["table"][v][r] = P.summarise(x)
        res["O"]["mean_real"] = {r: float(np.mean(s["O/real"])) for r, s in scores.items()}
        # density guard (2026-12-03): does a model score real songs lower the more chord changes they have?
        from scipy.stats import spearmanr
        res["O"]["real_score_vs_changes_per_bar"] = {
            r: float(spearmanr(np.asarray(s["O/real"]), real_cpb).correlation) for r, s in scores.items()}
        print("Spearman(real-song score, its changes per bar):",
              {r: round(v, 3) for r, v in res["O"]["real_score_vs_changes_per_bar"].items()}, flush=True)
        print("\nPart O: mean score change (edited - real), mean of the 2 seeds [95% CI], share of songs up")
        for v, row in res["O"]["table"].items():
            print(f"{v:<24}" + "  ".join(f"{k} {row[k]['mean']:+.4f} [{row[k]['lo']:+.4f},{row[k]['hi']:+.4f}] "
                                          f"{row[k]['share_up']:.2f}" for k in P.MODELS))
    if "K" in args.parts:
        res["K"]["table"] = {}
        for kind in ("contrastive", "discriminative"):
            for r, _ in P.MODELS.get(kind, []):
                s = scores[r]
                res["K"]["table"][r] = {"kind": kind, "same_key": sep(s["K/true"], s["K/neg_same"], os_),
                                        "diff_key": sep(s["K/true"], s["K/neg_diff"], od)}
        print("\nPart K: AUC / d' against different-key vs same-key negatives")
        for r, v in res["K"]["table"].items():
            print(f"  {r:<60} diff {v['diff_key']['auc']:.3f} / {v['diff_key']['d_prime']:.2f}   "
                  f"same {v['same_key']['auc']:.3f} / {v['same_key']['d_prime']:.2f}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "+".join(args.dataset) if len(args.dataset) < 7 else "all7"
    path = out / f"overalign_{args.family}_{tag}{'_' + args.tag if args.tag else ''}_{stamp}.json"
    json.dump(res, open(path, "w"))
    print("wrote", path)


if __name__ == "__main__":
    main()
