#!/usr/bin/env python3
"""How often does real music start a chord at each 16th of a 4/4 bar, per corpus? (journal/experiments/ONSET_TIMING.md,
"Real change rate per corpus at 16th resolution", 2026-12-11; user: just the corpora, no model.)

Data only, from the annotations: every song of the corpus (train + valid + test), 4/4 throughout (meters ==
{(4, 4)}). Bar lines: the annotations' meters all start at beat 0, but many Nottingham songs open with a one-beat
melody pickup and their first chord on beat 1 (385 of 544), which the meter does not encode. So each song's grid is
aligned to its first chord: a chord with onset b sits at 16th position (round(4 b) - s) mod 16, s = round(4 b_first)
mod 16 (songs shifted reported per corpus). At most one onset per frame (the Chord Melody Dataset has 736 duplicate
onset frames). Per position:
  onset_rate   share of frames at that position where a chord annotation starts (what the models see as a chord-onset
               token; a re-struck identical chord counts),
  change_rate  the same, counting only onsets whose chord (root, intervals, inversion) differs from the previous one.
Frames up to and including the first chord's are left out (its chord is the first, not a change). Denominator: the song's frames at that
position, frames = 4 x num_beats. Onsets off the 16th grid are counted at the nearest 16th (their number is
reported). Corpora are kept separate, each pooled over its frames (long songs weigh more).

    python scripts/eval/corpus_change_rate_by_position.py --out logs/eval/chord_onset_timing/corpus_change_rate \
        --fig journal/experiments/figures/corpus_change_rate_by_position.png
Writes <out>.json and <out>.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realchords.dataset.hooktheory_dataloader import HooktheoryDataset  # noqa: E402
from realchords.utils.experiment_utils import DATASET_CACHE_DIRS  # noqa: E402

CORPORA = [("hooktheory", "Hooktheory"), ("pop909", "POP909"), ("emopia_plus", "EMOPIA+"),
           ("nottingham", "Nottingham"), ("wikifonia", "Wikifonia"), ("chord_melody_dataset", "Chord Melody Dataset"),
           ("jazzmus", "JAZZMUS")]
SPLITS = ["train", "valid", "test"]
TICKS = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"]


def corpus_items(c):
    items = []
    for s in SPLITS:
        try:
            ds = HooktheoryDataset(cache_dir=DATASET_CACHE_DIRS[c], split=s, model_type="decoder_only",
                                   model_part="chord", max_len=512, data_augmentation=False,
                                   load_augmented_chord_names=True)
        except Exception as e:  # a corpus without this split
            print(f"{c}/{s}: {e}")
            continue
        items += ds.data
    return items


def count(items):
    frames, onset, change = np.zeros(16), np.zeros(16), np.zeros(16)
    songs, off_grid, n_onsets, shifted, dup = 0, 0, 0, 0, 0
    for it in items:
        a = it["annotations"]
        meters = {(m.get("beats_per_bar"), m.get("beat_unit")) for m in a.get("meters") or []}
        if meters != {(4, 4)} or any(m.get("beat", 0) != 0 for m in a["meters"][:1]):
            continue
        n = int(round(4 * a["num_beats"]))
        if n < 2:
            continue
        harm = sorted(a.get("harmony") or [], key=lambda h: h["onset"])
        if not harm:
            continue
        songs += 1
        f0 = int(round(4 * harm[0]["onset"]))
        s = f0 % 16
        shifted += s != 0
        frames += np.bincount((np.arange(f0 + 1, n) - s) % 16, minlength=16)
        prev, seen = None, set()
        for h in harm:
            f4 = 4 * h["onset"]
            f = int(round(f4))
            chord = (h["root_pitch_class"], tuple(h["root_position_intervals"]), h.get("inversion", 0))
            if abs(f4 - f) > 1e-6:
                off_grid += 1
            if f in seen:
                dup += 1
            elif f0 < f < n:
                n_onsets += 1
                onset[(f - s) % 16] += 1
                if chord != prev:
                    change[(f - s) % 16] += 1
            seen.add(f)
            prev = chord
    return {"songs": songs, "songs_shifted": int(shifted), "duplicate_onset_frames": dup, "frames": frames.tolist(), "onset_rate": (onset / frames).tolist(),
            "change_rate": (change / frames).tolist(), "onsets": n_onsets, "off_grid_onsets": off_grid,
            "onsets_per_bar": float(onset.sum() / frames.sum() * 16),
            "changes_per_bar": float(change.sum() / frames.sum() * 16)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    a = ap.parse_args()
    res = {c: count(corpus_items(c)) for c, _ in CORPORA}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out.with_suffix(".json"), "w"), indent=1)

    L = ["# Real chord-onset rate at each 16th of a 4/4 bar, per corpus (all splits, 4/4 songs)", "",
         "Share of frames at that position where a chord starts (re-struck identical chords included). In brackets: "
         "only changes to a different chord.", "",
         "| corpus (songs) | " + " | ".join(TICKS) + " | onsets / bar |", "|---" * 18 + "|"]
    for c, name in CORPORA:
        r = res[c]
        L.append(f"| {name} ({r['songs']}) | " + " | ".join(f"{v:.2f}" for v in r["onset_rate"]) +
                 f" | {r['onsets_per_bar']:.2f} ({r['changes_per_bar']:.2f}) |")
    L += ["", "Off-grid onsets (rounded to the nearest 16th): " +
          ", ".join(f"{n} {res[c]['off_grid_onsets']} of {res[c]['onsets']}" for c, n in CORPORA),
          "", "Songs whose grid was shifted to the first chord: " +
          ", ".join(f"{n} {res[c]['songs_shifted']} of {res[c]['songs']}" for c, n in CORPORA),
          "", "Duplicate onset frames dropped: " + ", ".join(f"{n} {res[c]['duplicate_onset_frames']}" for c, n in CORPORA)]
    open(a.out.with_suffix(".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), sharey=True)
    axes = axes.flatten()
    x = np.arange(16)
    for ax, (c, name) in zip(axes, CORPORA):
        r = res[c]
        ax.bar(x, r["onset_rate"], 0.75, color="#9db8d9", label="chord onset (incl. re-struck same chord)")
        ax.bar(x, r["change_rate"], 0.75, color="#2b6cb0", label="change to a different chord")
        ax.set_title(f"{name} ({r['songs']} songs; {r['onsets_per_bar']:.2f} onsets, "
                     f"{r['changes_per_bar']:.2f} changes per bar)", fontsize=9.5, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(TICKS, fontsize=8)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[::2]:
        ax.set_ylabel("share of bars", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    axes[-1].axis("off")
    axes[-1].legend(h, lab, loc="center", frameon=False, fontsize=10)
    fig.suptitle("How often a chord starts at each 16th of a 4/4 bar in real music, per corpus "
                 "(all splits, 4/4 songs, bar grid aligned to each song's first chord)", fontsize=11)
    fig.tight_layout()
    a.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.fig, dpi=150)
    print("wrote", a.fig)


if __name__ == "__main__":
    main()
