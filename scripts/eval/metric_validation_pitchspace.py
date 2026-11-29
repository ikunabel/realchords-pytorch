#!/usr/bin/env python3
"""Do pitch-space metrics (Tonnetz, Lerdahl, circle of fifths) separate the seven corpora better than the current suite?
(journal/experiments/METRIC_VALIDATION.md, "Pitch-space candidates", 2026-11-29; user: "it would be nice to have
metrics that separate the datasets".)

Key-free candidates, on chord events (a new event when the pitch-class set or root changes; re-strikes ignored),
chords as (root, pitch-class set) from the evaluation's chords_per_frame.pt as in metric_validation_unpaired.py:
  tc_step     mean Euclidean distance between consecutive chords' tonal centroids (Harte, Sandler & Gasser 2006: the
              6-D projection of the normalised chroma onto the circles of fifths, minor thirds and major thirds, radii
              1, 1, 0.5)
  tps_step    mean key-free Lerdahl chord distance between consecutive chords: j (root distance on the circle of
              fifths, 0-6) + k (pitch classes in the second chord's basic space not in the first's, summed over the
              levels root / root+fifth / chord tones). Lerdahl's region term i needs a key and is left out.
  plr_*       neo-Riemannian path length on the Tonnetz lattice: fewest P/L/R flips between consecutive triads (C -> Am
              1, C -> G 2, C -> Dm 3, C -> F# 4; scripts/eval/tonnetz_helpers.py). Chords reduced to their triad (7ths
              and added notes dropped: C7 -> C, Am7 -> Am); sus, diminished, augmented and power chords are unplaced and
              break the path (share reported). Distribution of steps as shares: plr1 (a single flip, two common
              tones: P, L, R), plr2 (two flips, mostly fifth moves C -> G / F), plr3p (three or more); and the mean.
  tc_spread   per 16-bar window, the mean distance of its chords' tonal centroids (duration-weighted) from the window's
              mean centroid: how far the harmony wanders around its own centre; mean over windows
Same data, windows and bootstrap as metric_validation_unpaired.py (real chords and GAPT / MLE 7sets seeds 42-44;
1,000 resamples over windows). Summaries as there: corpus pairs (of 21) separated in real music, style Spearman and
range ratio, GAPT - MLE over the seed range; plus, for real music, which corpus pairs each candidate separates that
none of the current six do, and window-level Spearman between each candidate and the current metrics (redundancy).

    python scripts/eval/metric_validation_pitchspace.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "custom_eval"))
from fifths_motion import fifths_steps  # noqa: E402
from metric_validation_paired import load  # noqa: E402
from tonnetz_helpers import plr_distance  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
GAPT, MLE = Path("logs/custom_eval/gapt_loo"), Path("logs/custom_eval/dataset_loo_new")
SEEDS = ["s42", "s43", "s44"]
NEW = ["tc_step", "tps_step", "tc_spread", "plr_mean", "plr1", "plr2", "plr3p", "triad_coverage"]
OLD_JSON = Path("logs/eval/metric_validation/unpaired.json")
OLD = ["note_in_chord", "complexity", "changes_per_bar", "on_beat_share", "duration_entropy", "fifth_share"]

L = np.arange(12)
PHI = np.stack([np.sin(L * 7 * np.pi / 6), np.cos(L * 7 * np.pi / 6),
                np.sin(L * 3 * np.pi / 2), np.cos(L * 3 * np.pi / 2),
                0.5 * np.sin(L * 2 * np.pi / 3), 0.5 * np.cos(L * 2 * np.pi / 3)])   # [6, 12]


def pcs(mask: int) -> np.ndarray:
    return np.array([(mask >> p) & 1 for p in range(12)], float)


def centroid(mask: int) -> np.ndarray:
    c = pcs(mask)
    return PHI @ c / c.sum()


def basic_space(root: int, mask: int) -> list[set]:
    s = {p for p in range(12) if (mask >> p) & 1}
    fifth = {root, (root + 7) % 12} & (s | {root})
    return [{root}, fifth, s | {root}]


def tps(a, b) -> int:
    j = fifths_steps((b[0] - a[0]) % 12)
    k = sum(len(lb - la) for la, lb in zip(basic_space(*a), basic_space(*b)))
    return j + k


def triad_of(root: int, mask: int):
    """(root, 'M'|'m') from the pitch-class set; None for sus / dim / aug / power chords."""
    has = lambda k: bool((mask >> ((root + k) % 12)) & 1)  # noqa: E731
    if has(4) == has(3):
        return None
    if not has(7) and (has(6) or has(8)):
        return None
    return (root, "M" if has(4) else "m")


def per_window(d: Path, n: int) -> dict:
    ch = load(d / "chords_per_frame.pt", n)
    out = {k: np.zeros(n) for k in ("tc_sum", "tps_sum", "moves", "spread", "plr_sum", "plr_n", "plr1", "plr2",
                                     "plr3p", "ev", "ev_triad")}
    out["spread_ok"] = np.zeros(n, bool)
    for i in range(n):
        v = ch["valid"][i]
        r, m = ch["root"][i][v], ch["mask"][i][v]
        if len(r) == 0:
            continue
        ev, dur = [], []
        for k, (a, b) in enumerate(zip(r, m)):
            if k == 0 or (a, b) != (r[k - 1], m[k - 1]):
                ev.append((int(a), int(b)))
                dur.append(1)
            else:
                dur[-1] += 1
        cents = np.stack([centroid(b) for _, b in ev])
        out["tc_sum"][i] = sum(np.linalg.norm(cents[k + 1] - cents[k]) for k in range(len(ev) - 1))
        out["tps_sum"][i] = sum(tps(ev[k], ev[k + 1]) for k in range(len(ev) - 1))
        out["moves"][i] = len(ev) - 1
        tri = [triad_of(a, b) for a, b in ev]
        out["ev"][i], out["ev_triad"][i] = len(ev), sum(t is not None for t in tri)
        tev = []
        for t in tri:  # triad path: unplaced chords break it, repeated triads (C -> C7) are not a move
            if t is None:
                tev.append(None)
            elif not tev or tev[-1] != t:
                tev.append(t)
        for a, b in zip(tev, tev[1:]):
            if a is None or b is None:
                continue
            dd = plr_distance(a, b)
            out["plr_sum"][i] += dd
            out["plr_n"][i] += 1
            out["plr1" if dd == 1 else "plr2" if dd == 2 else "plr3p"][i] += 1
        w = np.asarray(dur, float)
        mu = (cents * w[:, None]).sum(0) / w.sum()
        out["spread"][i] = float((np.linalg.norm(cents - mu, axis=1) * w).sum() / w.sum())
        out["spread_ok"][i] = True
    return out


def values(w: dict, idx: np.ndarray) -> dict:
    mv = w["moves"][idx].sum()
    ok = idx[w["spread_ok"][idx]]
    return {"tc_step": w["tc_sum"][idx].sum() / mv if mv else np.nan,
            "tps_step": w["tps_sum"][idx].sum() / mv if mv else np.nan,
            "tc_spread": float(w["spread"][ok].mean()) if len(ok) else np.nan,
            "plr_mean": w["plr_sum"][idx].sum() / w["plr_n"][idx].sum(),
            "plr1": w["plr1"][idx].sum() / w["plr_n"][idx].sum(),
            "plr2": w["plr2"][idx].sum() / w["plr_n"][idx].sum(),
            "plr3p": w["plr3p"][idx].sum() / w["plr_n"][idx].sum(),
            "triad_coverage": w["ev_triad"][idx].sum() / w["ev"][idx].sum()}


def separated(iv):
    return {(a, b) for a, b in itertools.combinations(CORPORA, 2) if iv[a][2] < iv[b][1] or iv[b][2] < iv[a][1]}


def main():
    rng = np.random.default_rng(0)
    res, real_windows = {}, {}
    for c in CORPORA:
        n = len(torch.load(GAPT / c / "gt" / "chords_per_frame.pt", weights_only=False)["symbols"])
        srcs = {"real": per_window(GAPT / c / "gt", n)}
        srcs.update({f"GAPT_{s}": per_window(GAPT / c / "models" / f"7sets_{s}", n) for s in SEEDS})
        srcs.update({f"MLE_{s}": per_window(MLE / c / "models" / f"7sets_{s}", n) for s in SEEDS})
        real_windows[c] = srcs["real"]
        res[c] = {"windows": n}
        draws = [rng.integers(0, n, n) for _ in range(1000)]
        for name, w in srcs.items():
            est = values(w, np.arange(n))
            bs = [values(w, i) for i in draws]
            res[c][name] = {m: [float(est[m]), float(np.nanpercentile([b[m] for b in bs], 2.5)),
                                float(np.nanpercentile([b[m] for b in bs], 97.5))] for m in NEW}
        print(f"{c} ({n}): " + "  ".join(f"{m} real {res[c]['real'][m][0]:.3f} GAPT "
                                          f"{np.mean([res[c][f'GAPT_{s}'][m][0] for s in SEEDS]):.3f} MLE "
                                          f"{np.mean([res[c][f'MLE_{s}'][m][0] for s in SEEDS]):.3f}" for m in NEW),
              flush=True)
    old = json.loads(OLD_JSON.read_text())
    old_sep = {m: separated({c: old[c]["real"][m] for c in CORPORA}) for m in OLD}
    union_old = set().union(*old_sep.values())
    summ = {"corpus_separation": {}, "new_pairs_vs_current": {}, "style_spearman": {}, "style_range_ratio": {},
            "gapt_mle_over_seed_range": {}, "current_separation": {m: len(s) for m in OLD for s in [old_sep[m]]},
            "current_union": len(union_old)}
    for m in NEW:
        sep = separated({c: res[c]["real"][m] for c in CORPORA})
        summ["corpus_separation"][m] = len(sep)
        summ["new_pairs_vs_current"][m] = sorted("/".join(p) for p in sep - union_old)
        real = [res[c]["real"][m][0] for c in CORPORA]
        for fam in ("GAPT", "MLE"):
            model = [np.mean([res[c][f"{fam}_{s}"][m][0] for s in SEEDS]) for c in CORPORA]
            summ["style_spearman"][f"{fam}/{m}"] = float(spearmanr(real, model).correlation)
            summ["style_range_ratio"][f"{fam}/{m}"] = float((max(model) - min(model)) / (max(real) - min(real)))
        for c in CORPORA:
            g = [res[c][f"GAPT_{s}"][m][0] for s in SEEDS]
            ml = [res[c][f"MLE_{s}"][m][0] for s in SEEDS]
            summ["gapt_mle_over_seed_range"][f"{c}/{m}"] = float(abs(np.mean(g) - np.mean(ml)) /
                                                                 max(max(g) - min(g), max(ml) - min(ml), 1e-9))
    # redundancy: corpus-level Spearman (7 corpora) between each candidate and the current metrics, real music
    summ["corpus_level_spearman_with_current"] = {
        f"{m}~{o}": float(spearmanr([res[c]["real"][m][0] for c in CORPORA],
                                    [old[c]["real"][o][0] for c in CORPORA]).correlation) for m in NEW for o in OLD}
    res["summary"] = summ
    out = Path("logs/eval/metric_validation/pitchspace.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(summ, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
