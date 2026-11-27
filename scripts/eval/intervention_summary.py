#!/usr/bin/env python3
"""Summary of an intervention pilot run (scripts/eval/intervention_pilot.py; RESEARCH_QUESTIONS.md #3, H7).

Per model and condition, paired with the 'none' run of the same song and seed:
  d_nic[w]        note-in-chord minus the none run's, in beat windows 17-20 (the intervention beat and after), 21-24,
                  25-28, 29-32
  changes / bar   chord onsets per bar after the intervention (beats 18-32), and the on-beat share of them
  keeps           share of the 3 beats after the forced beat that keep the imposed chord (real / related / unrelated)
and the H7 contrast per matched pair (MLE -> RL on the same data): d_nic(RL) - d_nic(MLE).
95% intervals from 2,000 bootstrap resamples of songs (a song's seeds kept together), seed 0.

    python scripts/eval/intervention_summary.py logs/eval/intervention_pilot/intervention_<stamp>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

WINDOWS = {"17-20": (64, 80), "21-24": (80, 96), "25-28": (96, 112), "29-32": (112, 128)}
PAIRS = [("Online MLE", "ReaLchords"), ("Online MLE", "GAPT"), ("Online MLE 7 datasets", "GAPT 7 datasets")]


def main():
    path = Path(sys.argv[1])
    res = json.load(open(path))
    songs = res["songs"]
    sidx = {u: i for i, u in enumerate(songs)}
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(songs), len(songs)) for _ in range(2000)]

    def by_song(runs, f):
        """[n_songs] mean over seeds of f(run)."""
        acc = [[] for _ in songs]
        for r in runs:
            acc[sidx[r["song"]]].append(f(r))
        return np.array([np.nanmean(a) if a else np.nan for a in acc])

    def ci(v):
        est = float(np.nanmean(v))
        bs = [np.nanmean(v[d]) for d in draws]
        return [est, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]

    win = lambda r, a, b: float(np.nanmean(np.array(r["nic"][a:b], float))) if np.isfinite(np.array(r["nic"][a:b], float)).any() else np.nan
    out = {"source": str(path), "n_songs": len(songs), "models": {}, "h7": {}}
    dn = {}
    for m, conds in res["runs"].items():
        none = {(r["song"], r["seed"]): r for r in conds["none"]}
        out["models"][m] = {}
        for c, runs in conds.items():
            o = {}
            for w, (a, b) in WINDOWS.items():
                v = by_song(runs, lambda r: win(r, a, b) - win(none[(r["song"], r["seed"])], a, b))
                dn[(m, c, w)] = v
                o[f"d_nic {w}"] = ci(v)
            o["nic 17-20"] = ci(by_song(runs, lambda r: win(r, 64, 80)))
            o["changes per bar after"] = ci(by_song(runs, lambda r: r["changes_after"] / ((128 - 68) / 16)))
            o["on-beat share after"] = ci(by_song(runs, lambda r: r["on_beat_changes_after"] / max(r["changes_after"], 1)))
            if "keeps_imposed_next_3_beats" in runs[0]:
                o["keeps imposed, next 3 beats"] = ci(by_song(runs, lambda r: r["keeps_imposed_next_3_beats"]))
            out["models"][m][c] = o
    for mle, rl in PAIRS:
        if mle in res["runs"] and rl in res["runs"]:
            for c in res["runs"][rl]:
                if c == "none":
                    continue
                for w in WINDOWS:
                    out["h7"][f"{rl} - {mle} / {c} / d_nic {w}"] = ci(dn[(rl, c, w)] - dn[(mle, c, w)])
    dst = path.with_name(path.stem + "_summary.json")
    dst.write_text(json.dumps(out, indent=1))
    f = lambda e: f"{e[0]:+.3f} [{e[1]:+.3f},{e[2]:+.3f}]"
    for m, cs in out["models"].items():
        print(m)
        for c, o in cs.items():
            print(f"  {c:<10}" + "  ".join(f"{k} {f(v)}" for k, v in o.items() if k.startswith("d_nic") or k.startswith("keeps")))
    print("\nH7 (RL - MLE of the change against no intervention)")
    for k, v in out["h7"].items():
        print(f"  {k:<62}{f(v)}")
    print("wrote", dst)


if __name__ == "__main__":
    main()
