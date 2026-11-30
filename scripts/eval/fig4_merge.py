#!/usr/bin/env python3
"""Merge several fig4_recovery.py outputs (one model / scenario each, e.g. from short login-node runs) into one JSON in
the same format, for fig4_summary.py and fig4_recovery.py --plot_only (journal/experiments/RL_COMPONENTS_7SETS.md,
2026-11-30). Asserts that all inputs used the same songs, seeds, temperature, frames, priming, perturbation and test
set; a model / scenario present in two inputs is an error.

    python scripts/eval/fig4_merge.py --out logs/eval/fig4_recovery/fig4_<name>.json IN1.json IN2.json ...
"""
import argparse
import json
from pathlib import Path

SAME = ["songs", "seeds", "temperature", "frames", "prime_frames", "perturb_frame", "perturb_semitones", "datasets",
        "song_seed", "test_set"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = None
    for p in a.inputs:
        r = json.loads(p.read_text())
        if res is None:
            res = {k: r[k] for k in SAME}
            res.update(models=[], scenarios=[], runs={}, transposed_down={}, n_songs=r["n_songs"], merged_from=[])
        for k in SAME:
            assert r[k] == res[k], f"{p}: {k} differs"
        for m in r["models"]:
            if m not in res["models"]:
                res["models"].append(m)
                res["runs"][m] = {}
            for s, v in r["runs"][m].items():
                assert s not in res["runs"][m], f"{p}: {m}/{s} twice"
                res["runs"][m][s] = v
                if s not in res["scenarios"]:
                    res["scenarios"].append(s)
        res["transposed_down"].update(r["transposed_down"])
        res["merged_from"].append(str(p))
    order = [s for s in ("primed", "cold", "perturbed") if s in res["scenarios"]]
    res["scenarios"] = order
    for m in res["models"]:
        assert set(res["runs"][m]) == set(order), f"{m}: scenarios {sorted(res['runs'][m])}, expected {order}"
    a.out.write_text(json.dumps(res))
    print(f"wrote {a.out}: {res['models']} x {order}, {len(res['songs'])} songs")


if __name__ == "__main__":
    main()
