#!/usr/bin/env python3
"""Per-corpus validation loss of the 7-set MLE runs: does a small, upsampled corpus (JAZZMUS, CMD) reach its minimum
before the checkpoint chosen on the alpha-weighted aggregate, i.e. is it already overfitting at the chosen step?
(journal/reference/DATALOADER.md, alpha sampling; question of 2026-11-29.)

Reads the offline wandb logs of decoder.chord.7sets.seed=<S>.alpha=0.5_* (all runs found), takes val/loss and
val/loss_by_dataset/<corpus> at every validation step, and reports per corpus: step of its own minimum, its loss at the
aggregate-best step, the loss increase from its minimum to that step, and the loss at the last step.

    python scripts/eval/corpus_val_curves.py
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

REPO = Path(__file__).resolve().parents[2]
R = "/hpcwork/thes2192/realchords/logs/my_logs/decoder_only"


def history(path):
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    rows = []
    while True:
        d = ds.scan_data()
        if d is None:
            break
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            rows.append({i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in r.history.item})
    return [r for r in rows if "val/loss" in r]


out = {}
for run in sorted(glob.glob(f"{R}/decoder.chord.7sets.seed=*.alpha=0.5_*")):
    files = glob.glob(f"{run}/wandb/run-*/run-*.wandb")
    if not files:
        continue
    rows = max((history(f) for f in files), key=len)
    if not rows:
        continue
    step = np.array([r.get("trainer/global_step", r.get("_step")) for r in rows], float)
    agg = np.array([r["val/loss"] for r in rows], float)
    ib = int(np.nanargmin(agg))
    res = {"n_val": len(rows), "best_step": step[ib], "last_step": step[-1], "corpora": {}}
    for k in sorted({k for r in rows for k in r if k.startswith("val/loss_by_dataset/")}):
        v = np.array([r.get(k, np.nan) for r in rows], float)
        im = int(np.nanargmin(v))
        res["corpora"][k.split("/")[-1]] = {"min_step": step[im], "min": v[im], "at_best": v[ib], "last": v[-1],
                                           "rise_to_best": v[ib] - v[im]}
    out[os.path.basename(run)] = res

lines = []
for run, res in out.items():
    lines += [f"## {run}: aggregate best at step {res['best_step']:.0f} (last {res['last_step']:.0f}, "
              f"{res['n_val']} validations)", "",
              "| corpus | own minimum at step | min loss | loss at aggregate best | rise | loss at last step |",
              "|---|---|---|---|---|---|"]
    for c, v in res["corpora"].items():
        lines.append(f"| {c} | {v['min_step']:.0f} | {v['min']:.4f} | {v['at_best']:.4f} | {v['rise_to_best']:+.4f} | "
                     f"{v['last']:.4f} |")
    lines.append("")
txt = "\n".join(lines)
p = REPO / "logs/eval/corpus_val_curves.md"
p.write_text(txt)
json.dump(out, open(p.with_suffix(".json"), "w"), indent=1)
print(txt)
print("wrote", p)
