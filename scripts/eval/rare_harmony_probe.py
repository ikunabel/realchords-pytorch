#!/usr/bin/env python3
"""Do the reward models score valid but rarer harmony lower than a plainer version of the same song?
(journal/experiments/REWARD_PROBE.md, "Rare harmony"; journal/reference/RESEARCH_QUESTIONS.md, "External ideas assessed",
2026-11-29.)

The key test showed the harmony rewards lean on key; if they also prefer plain diatonic triads, RL would push valid
richer harmony (extensions, borrowed chords, jazz voicings as symbols) out of the policy. Paired edits of real test songs,
melody unchanged, scored by all reward models of --family:

  simplify_ext   every chord with an extension or alteration (quality outside 7th chords, 6ths, sus, power chords) ->
                 its plain triad (major / minor / diminished / augmented from its pitch classes; slash bass dropped)
  simplify_all   every chord -> its plain triad (also 7th chords and slash chords)
  diatonic       (Hooktheory songs with one annotated key) every chord with a pitch class outside the key's scale -> the
                 diatonic triad of the key sharing most pitch classes with it (ties: same root first)

Per variant and model: mean score change (edited - real) with 95% bootstrap CI over the songs the edit changes, share
of songs up, share of chord frames changed, and the note-in-chord change of the edit. Simplifying usually lowers the
melody's fit (a dropped 7th was often a melody note), so a score drop alone may only track fit: for the harmony models
the score change at zero note-in-chord change is also reported (intercept of a per-song linear fit; > 0 = the model
prefers the plainer version beyond fit). Per corpus as well (JAZZMUS and CMD carry most extended chords).

    python scripts/eval/rare_harmony_probe.py --family 7sets --dataset hooktheory pop909 ... (all 7)
    python scripts/eval/rare_harmony_probe.py --family hooktheory --dataset hooktheory
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--family", choices=["hooktheory", "7sets"], default="7sets")
ap.add_argument("--dataset", nargs="+", default=["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia",
                                                 "chord_melody_dataset", "jazzmus"])
ap.add_argument("--frames", type=int, default=256)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out_dir", default=str(REPO / "logs/eval/reward_probe"))
args = ap.parse_args()

sys.argv = ["reward_probe.py", "--family", args.family, "--dataset", *args.dataset, "--n_songs", "0",
            "--frames", str(args.frames), "--device", args.device]
sys.path[:0] = [str(REPO / "scripts/eval"), str(REPO / "scripts/eval/recall")]
import reward_probe as P  # noqa: E402
from realchords.utils.eval_utils import _chord_pitch_class_set  # noqa: E402

PC = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}
NAME = {v: k for k, v in PC.items()}
BASIC = {"", "m", "o", "+", "7", "maj7", "m7", "m7b5", "o7", "6", "m6", "sus2", "sus4", "sus", "5", "mmaj7"}
TRIADS = {"", "m", "o", "+"}


def sym(tok):
    n = P.tk.id_to_name[int(tok)]
    return n[len("CHORD_ON_"):]


def split(s):
    m = re.match(r"^([A-G]b?)(.*)$", s)
    root, rest = m.group(1), m.group(2)
    return root, rest.split("/")[0], "/" in rest


def triad_of(s):
    root, _, _ = split(s)
    r = PC[root]
    pcs = _chord_pitch_class_set(s) or frozenset()
    rel = {(p - r) % 12 for p in pcs}
    if 3 in rel and 6 in rel and 7 not in rel:
        q = "o"
    elif 4 in rel and 8 in rel and 7 not in rel:
        q = "+"
    elif 3 in rel and 4 not in rel:
        q = "m"
    else:
        q = ""
    return root + q


def on_id(s):
    return P.tk.name_to_id["CHORD_ON_" + s]


def edit(c, mapping):
    """mapping: onset token -> new onset token (or itself). Holds follow their chord."""
    c = c.clone()
    n = 0
    for f in range(len(c)):
        x = int(c[f])
        cid = P.chord_id(x)
        if cid < 0 or mapping.get(cid, cid) == cid:
            continue
        new = mapping[cid]
        c[f] = new if P.is_on(x) else new - P.SHIFT
        n += 1
    return c, n


def nic(c, m):
    vals = [P.fits(m[f], P.chord_id(int(c[f]))) for f in range(len(c))
            if P.sounding_note(m[f]) and P.chord_id(int(c[f])) >= 0]
    return float(np.mean(vals)) if vals else float("nan")


def hooktheory_keys():
    """song page URL -> (tonic pc, scale intervals) when all its test sections have the same single key."""
    by = defaultdict(set)
    for line in open(Path(P.DATASET_CACHE_DIRS["hooktheory"]) / "test.jsonl"):
        it = json.loads(line)
        ks = it["annotations"]["keys"]
        by[it["hooktheory"]["urls"]["song"]].add(
            tuple((k["tonic_pitch_class"], tuple(k["scale_degree_intervals"])) for k in ks))
    return {u: next(iter(v))[0] for u, v in by.items() if len(v) == 1 and len(next(iter(v))) == 1}


def diatonic_triads(tonic, steps):
    scale = [tonic]
    for s in steps:
        scale.append((scale[-1] + s) % 12)
    scale = scale[:7]
    out = []
    for i in range(7):
        r, t, f = scale[i], scale[(i + 2) % 7], scale[(i + 4) % 7]
        third, fifth = (t - r) % 12, (f - r) % 12
        q = {(4, 7): "", (3, 7): "m", (3, 6): "o", (4, 8): "+"}.get((third, fifth))
        if q is not None:
            out.append((NAME[r] + q, frozenset({r, t, f})))
    return set(scale), out


def beyond_fit(ds, dn):
    """Score change at zero note-in-chord change: intercept of ds ~ a + b * dn, 95% bootstrap over songs."""
    ok = ~np.isnan(dn)
    ds, dn = ds[ok], dn[ok]
    rng = np.random.default_rng(0)
    fit = lambda i: np.polyfit(dn[i], ds[i], 1)  # noqa: E731
    b, a = fit(np.arange(len(ds)))
    boots = np.array([fit(rng.integers(0, len(ds), len(ds))) for _ in range(2000)])
    return {"intercept": float(a), "lo": float(np.quantile(boots[:, 1], 0.025)),
            "hi": float(np.quantile(boots[:, 1], 0.975)), "slope": float(b)}


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    urls, songs = P.load_songs()
    keys = hooktheory_keys() if "hooktheory" in args.dataset else {}
    variants = {"simplify_ext": [], "simplify_all": [], "diatonic": []}
    meta = {v: [] for v in variants}
    for u, t in zip(urls, songs):
        c, m = P.lanes(t)
        chords = {P.chord_id(int(x)) for x in c if P.chord_id(int(x)) >= 0}
        names = {k: sym(k) for k in chords}
        ext = {k: on_id(triad_of(s)) for k, s in names.items() if split(s)[1] not in BASIC}
        allm = {k: on_id(triad_of(s)) for k, s in names.items() if split(s)[1] not in TRIADS or split(s)[2]}
        maps = {"simplify_ext": ext, "simplify_all": allm}
        corpus, url = u.split(":", 1)
        if corpus == "hooktheory" and url in keys:
            scale, tri = diatonic_triads(*keys[url])
            dm = {}
            for k, s in names.items():
                pcs = _chord_pitch_class_set(s) or frozenset()
                if pcs and not pcs <= scale:
                    root = PC[split(s)[0]]
                    best = max(tri, key=lambda x: (len(x[1] & pcs), PC[split(x[0])[0]] == root))
                    dm[k] = on_id(best[0])
            maps["diatonic"] = dm
        n_chord = sum(P.chord_id(int(x)) >= 0 for x in c)
        for v, mp in maps.items():
            e, n = edit(c, mp)
            if n == 0:
                continue
            variants[v].append((t, P.interleave(e, m)))
            meta[v].append({"song": u, "corpus": corpus, "frames_changed": n / max(n_chord, 1),
                            "nic_real": nic(c, m), "nic_edit": nic(e, m)})
    for v in variants:
        print(f"{v}: {len(variants[v])} songs changed, mean share of chord frames changed "
              f"{np.mean([x['frames_changed'] for x in meta[v]]) if meta[v] else float('nan'):.3f}", flush=True)
    res = {"args": vars(args), "models": {k: [r for r, _ in v] for k, v in P.MODELS.items()}, "variants": {}}
    scores = {v: {} for v in variants}
    for kind, runs in P.MODELS.items():
        for run, ckpt in runs:
            fn = P.load(kind, run, ckpt)
            for v, pairs in variants.items():
                if pairs:
                    real = P.score(fn, torch.stack([a for a, _ in pairs]))
                    ed = P.score(fn, torch.stack([b for _, b in pairs]))
                    scores[v][run] = ed - real
            print(f"  scored {run}", flush=True)
            del fn
    for v, pairs in variants.items():
        if not pairs:
            continue
        corp = np.array([x["corpus"] for x in meta[v]])
        dn = np.array([x["nic_edit"] - x["nic_real"] for x in meta[v]])
        row = {"n_songs": len(pairs), "frames_changed": float(np.mean([x["frames_changed"] for x in meta[v]])),
               "nic_change": P.summarise(dn[~np.isnan(dn)]), "kinds": {}, "runs": {}, "by_corpus": {}}
        for kind, runs in P.MODELS.items():
            d = np.mean([scores[v][r] for r, _ in runs], axis=0)
            row["kinds"][kind] = P.summarise(d)
            if kind in ("contrastive", "discriminative") and len(d) >= 10:
                row["kinds"][kind]["beyond_fit"] = beyond_fit(d, dn)
            for r, _ in runs:
                row["runs"][r] = P.summarise(scores[v][r])
            for cc in sorted(set(corp)):
                sel = corp == cc
                if sel.sum() >= 5:
                    row["by_corpus"].setdefault(cc, {"n": int(sel.sum()), "frames_changed": float(np.mean(
                        [x["frames_changed"] for x, s in zip(meta[v], sel) if s]))})[kind] = P.summarise(d[sel])
        res["variants"][v] = row
        print(f"\n{v}: {len(pairs)} songs, {row['frames_changed']:.1%} of chord frames changed, note-in-chord change "
              f"{row['nic_change']['mean']:+.3f}")
        for kind in P.MODELS:
            k = row["kinds"][kind]
            bf = k.get("beyond_fit")
            print(f"  {kind:<22} {k['mean']:+.4f} [{k['lo']:+.4f}, {k['hi']:+.4f}]  up {k['share_up']:.2f}" + (
                f"   at equal fit {bf['intercept']:+.4f} [{bf['lo']:+.4f}, {bf['hi']:+.4f}], slope {bf['slope']:+.3f}"
                if bf else ""))
        for cc, x in row["by_corpus"].items():
            print(f"    {cc:<22} n={x['n']:<4} changed {x['frames_changed']:.1%}  " + "  ".join(
                f"{kind[:14]} {x[kind]['mean']:+.4f} up {x[kind]['share_up']:.2f}" for kind in P.MODELS))
    res["meta"] = meta
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "+".join(args.dataset) if len(args.dataset) < 7 else "all7"
    path = out / f"rare_harmony_{args.family}_{tag}_{stamp}.json"
    json.dump(res, open(path, "w"))
    print("wrote", path)


if __name__ == "__main__":
    main()
