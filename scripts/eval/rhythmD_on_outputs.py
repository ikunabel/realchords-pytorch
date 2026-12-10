#!/usr/bin/env python3
"""Do the rhythm-discriminative reward models see GAPT's over-tracking? (journal/experiments/REWARD_PROBE.md, "Hard
negatives", 2026-12-10.) Scores the real chords and every model's generated chords of an eval root with the original
and the hard-negative rhythm-discriminative models (two seeds each).

If a model ranks GAPT output at or above the real chords, it cannot see GAPT's level of over-tracking. If it ranks GAPT
output below real and the policy still ends there, the term is not what pushes the policy there.

Windows: every eval window of the 7 corpora whose 256 melody frames are all valid (no padding / EOS), pooled. The
melody is the same for all sources of a window, so the comparison is paired. Per source and reward model:
  - mean score with a 95% bootstrap interval over windows;
  - mean (source - real) with a bootstrap interval;
  - share of windows where the source scores above real.

    python scripts/eval/rhythmD_on_outputs.py --root logs/custom_eval/rl_components_7sets_hardneg \
        --out logs/eval/reward_probe/rhythmD_on_outputs
Writes <out>.json and <out>.md.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import argbind
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402
from realchords.lit_module.discriminative_reward_rhythm import LitDiscriminativeRewardRhythm  # noqa: E402
from realchords.rl.reward.model_based_rewards import DiscriminativeRewardRhythmFn  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
HARDNEG = ["/hpcwork/thes2192/realchords/logs/my_logs/discriminative_reward/"
           "discriminative_reward_rhythm_hardneg_7sets_u8gt02ru/step=3000.ckpt",
           "/hpcwork/thes2192/realchords/logs/my_logs/discriminative_reward/"
           "discriminative_reward_rhythm_hardneg_2_7sets_cbj0236g/step=3000.ckpt"]


def load(ckpt, tk, dev):
    a = argbind.load_args(Path(ckpt).parent / "args.yml")
    a["compile"] = False
    with argbind.scope(a):
        lit = LitDiscriminativeRewardRhythm()
    state = torch.load(ckpt, weights_only=True, map_location="cpu")["state_dict"]
    lit.load_state_dict({k.replace("_orig_mod.", "").replace("._orig_mod", ""): v for k, v in state.items()})
    model = lit.model.to(dev).eval()
    model.device = dev
    return DiscriminativeRewardRhythmFn(model=model, tokenizer=tk, model_part="chord")


@torch.no_grad()
def score(fn, seqs, dev, batch=64):
    out = []
    for s in range(0, len(seqs), batch):
        b = seqs[s:s + batch].to(dev)
        samples = SimpleNamespace(sequences=b, action_mask=torch.ones_like(b[:, 1:], dtype=torch.bool))
        out.append(fn(samples)["reward"].sum(dim=1).float().cpu())
    return torch.cat(out).numpy()


def boot(x, rng, n=1000):
    idx = rng.integers(0, len(x), (n, len(x)))
    b = x[idx].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = HooktheoryTokenizer(chord_names=json.load(open(REPO / "data/cache/chord_names_augmented.json")))
    cfg = yaml.safe_load(open(REPO / "configs/rl/gapt_loo_7sets.alpha=0.5.seed=42.yml"))
    rms = {f"original_{i + 1}": p for i, p in enumerate(cfg["discriminative_reward_rhythm_model_path"])}
    rms.update({f"hardneg_{i + 1}": p for i, p in enumerate(HARDNEG)})

    seqs, n_win = {}, {}
    for c in CORPORA:
        base = a.root / c
        assert json.load(open(base / "chord_names_augmented.json")) == json.load(
            open(REPO / "data/cache/chord_names_augmented.json")), f"{c}: vocabulary differs"
        gt = torch.load(base / "gt" / "gt.pt", weights_only=False)
        mel = gt[:, 2::2]
        keep = ((mel != tk.pad_token) & (mel != tk.eos_token)).all(1)
        n_win[c] = int(keep.sum())
        srcs = {"real": gt}
        srcs.update({d.name: torch.load(d / "preds.pt", weights_only=False)
                     for d in sorted((base / "models").iterdir()) if (d / "preds.pt").exists()})
        for s, t in srcs.items():
            assert torch.equal(t[keep][:, 2::2], gt[keep][:, 2::2]), f"{c}/{s}: melody differs from real"
            seqs.setdefault(s, []).append(t[keep])
    seqs = {s: torch.cat(v) for s, v in seqs.items()}
    n = len(seqs["real"])
    print(f"{n} full windows: {n_win}", flush=True)

    rng = np.random.default_rng(0)
    res = {"windows": n, "windows_per_corpus": n_win, "reward_models": rms, "sources": {}}
    raw = {}
    for rm, p in rms.items():
        fn = load(p, tk, dev)
        raw[rm] = {s: score(fn, t, dev) for s, t in seqs.items()}
        del fn
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        print(rm, {s: round(float(v.mean()), 3) for s, v in raw[rm].items()}, flush=True)
    for s in seqs:
        res["sources"][s] = {}
        for rm in rms:
            x, r = raw[rm][s], raw[rm]["real"]
            res["sources"][s][rm] = {"mean": boot(x, rng), "minus_real": boot(x - r, rng),
                                     "share_above_real": float((x > r).mean())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out.with_suffix(".json"), "w"), indent=1)

    L = [f"# Rhythm-discriminative scores of real and generated chords ({n} full 256-frame windows, 7 corpora pooled)",
         "", "Per reward model: mean score; in brackets, mean (source - real) and the share of windows where the source "
         "scores above the real chords.", "",
         "| source | " + " | ".join(rms) + " |", "|---" * (len(rms) + 1) + "|"]
    for s in seqs:
        cells = []
        for rm in rms:
            v = res["sources"][s][rm]
            cells.append(f"{v['mean'][0]:.3f}" if s == "real" else
                         f"{v['mean'][0]:.3f} ({v['minus_real'][0]:+.3f} [{v['minus_real'][1]:+.3f}, "
                         f"{v['minus_real'][2]:+.3f}], {v['share_above_real']:.0%})")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    open(a.out.with_suffix(".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
