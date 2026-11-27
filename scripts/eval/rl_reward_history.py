"""Reward terms over RL training, read from the runs' offline wandb logs (.wandb files in each run's wandb/).

Per run: n logged steps, mean of the first and last 50 steps, min and max of train/reward_discriminative_reward_rhythm_0
and _1, train/reward_contrastive_reward_rhythm_0, train/reward_discriminative_reward_0 and the total train/reward.
Used in journal/experiments/REWARD_PROBE.md (2026-11-27): is the rhythm-discriminative reward active in training?

    python scripts/eval/rl_reward_history.py --out logs/eval/reward_probe/rl_reward_history.json <run> [<run> ...]
"""
import glob, json, sys
from collections import defaultdict
from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2 as pb

R = "/hpcwork/thes2192/realchords/logs/my_logs/rl"
def history(path):
    ds = datastore.DataStore(); ds.open_for_scan(path); rows = []
    while True:
        d = ds.scan_data()
        if d is None: break
        r = pb.Record(); r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            rows.append({i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in r.history.item})
    return rows
out = {}
runs = sys.argv[1:]
OUT = "logs/eval/reward_probe/rl_reward_history.json"
if runs[:1] == ["--out"]:
    OUT, runs = runs[1], runs[2:]
for run in runs:
    files = sorted(glob.glob(f"{R}/{run}/wandb/run-*/run-*.wandb"))
    if not files: print(run, "no log"); continue
    rows = history(files[-1])
    keys = [k for k in ("train/reward_discriminative_reward_rhythm_0", "train/reward_discriminative_reward_rhythm_1",
                        "train/reward_contrastive_reward_rhythm_0", "train/reward_discriminative_reward_0", "train/reward")]
    res = {}
    for k in keys:
        v = [r[k] for r in rows if k in r and isinstance(r[k], (int, float))]
        if v: res[k] = {"n": len(v), "first50": sum(v[:50]) / len(v[:50]), "last50": sum(v[-50:]) / len(v[-50:]),
                        "min": min(v), "max": max(v)}
    out[run] = {"log": files[-1], **res}
    print(run, files[-1].split("/")[-2])
    for k, s in res.items():
        print(f"   {k.split('train/reward_')[-1] or 'total':<32} n={s['n']:<5} first50 {s['first50']:.4f}  last50 {s['last50']:.4f}  min {s['min']:.4f} max {s['max']:.4f}")
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
