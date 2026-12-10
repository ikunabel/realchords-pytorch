#!/usr/bin/env python3
"""Link reference models evaluated in one custom_evaluation root into another root over the same windows, so
ablation_compare.py / followup_summary.py / onset_alignment.py can compare them (journal/experiments/RL_COMPONENTS_7SETS.md,
seeds 43/44, 2026-12-10: the login node's 30-min limit leaves no room to re-run the references with each seed's 11
variants).

Per corpus: symlinks <dst>/<corpus>/models/<m> -> <src>/<corpus>/models/<m>, and copies the model's entry of the source
means.json into the destination's (kept in <dst>/<corpus>/means.json under "models", marked in "linked_from").
Refuses to link if the two roots' real-chord windows (gt/gt.pt) differ.

    python scripts/eval/link_eval_refs.py --src logs/custom_eval/rl_components_7sets_hardneg \
        --dst logs/custom_eval/rl_components_7sets_seed43 --models mle_s42 gapt_s42 gapt_s43 gapt_s44
"""
import argparse
import json
import os
from pathlib import Path

import torch

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    for c in CORPORA:
        s, d = a.src / c, a.dst / c
        gs, gd = (torch.load(x / "gt" / "gt.pt", weights_only=False) for x in (s, d))
        if gs.shape != gd.shape or not torch.equal(gs, gd):
            raise SystemExit(f"{c}: real-chord windows differ between {s} and {d}")
        ms, md = (json.load(open(x / "means.json")) for x in (s, d))
        for m in a.models:
            link = d / "models" / m
            if link.is_symlink():
                link.unlink()
            elif link.exists():
                raise SystemExit(f"{link} exists and is not a link")
            os.symlink(os.path.relpath((s / "models" / m).resolve(), link.parent.resolve()), link)
            md["models"][m] = ms["models"][m]
            md.setdefault("linked_from", {})[m] = str(s)
        json.dump(md, open(d / "means.json", "w"), indent=1)
        print(c, "linked", a.models)


if __name__ == "__main__":
    main()
