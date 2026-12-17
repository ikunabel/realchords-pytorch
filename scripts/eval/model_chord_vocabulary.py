#!/usr/bin/env python3
"""How much of the chord vocabulary do the models use, compared with real music on the same windows? (2026-12-16)

User: "how many chords out of the full vocabulary the corpora actually use" -- answered for the corpora in
journal/reference/DATASET_SUMMARY.md ("Chord distribution per dataset"); this does the same for generated chords.

Per corpus and source (the real chords and every model in <run>/<corpus>/models), over chord onsets (CHORD_ON tokens,
re-strikes included) of all windows:
  names        distinct chord names used (of the vocabulary's CHORD_ON names)
  eff_names    effective number of names, exp(entropy) of their frequencies
  types        distinct chord types (root and slash bass stripped: C7, G7/B -> 7; plain major -> maj)
  eff_types    effective number of types
  top3_types   share of onsets in the 3 most common types
  real_covered share of the names the real chords use on these windows that the source also plays
  outside_real share of the source's onsets on names the real chords never use on these windows
Models are also summarised per group (seeds _s42/_s43/_s44 averaged). Counts of distinct items grow with the number of
onsets, so a model that changes chords more often has more chances to use a new one: the effective numbers are the fairer
comparison.

    python scripts/eval/model_chord_vocabulary.py logs/custom_eval/gapt_loo [logs/custom_eval/dataset_loo_new ...]
        [--corpora hooktheory pop909 ...] [--models 7sets_s42 7sets_s43 ...] [--out <json>]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer  # noqa: E402

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]


def chord_type(name: str) -> str:
    """C7 -> 7, G7/B -> 7, C -> maj (as scripts/extract_voicings/coverage_report.py, plain major named maj)."""
    return re.sub(r"^[A-G][#b]?", "", name.split("/")[0]) or "maj"


def onsets(path: Path, n: int, on_names: dict) -> Counter:
    seq = torch.load(path, map_location="cpu", weights_only=False)[:n]
    chords = seq[:, 1::2].reshape(-1).tolist()
    return Counter(on_names[t] for t in chords if t in on_names)


def effective(counter: Counter) -> float:
    p = np.array(list(counter.values()), dtype=float)
    p /= p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def summary(names: Counter, real: Counter) -> dict:
    total = sum(names.values())
    if not total:
        return {"onsets": 0}
    types = Counter()
    for name, k in names.items():
        types[chord_type(name)] += k
    return {"onsets": total, "names": len(names), "eff_names": effective(names),
            "types": len(types), "eff_types": effective(types),
            "top3_types": sum(k for _, k in types.most_common(3)) / total,
            "most_common_types": {t: k / total for t, k in types.most_common(4)},
            "real_covered": len(set(names) & set(real)) / len(real) if real else None,
            "outside_real": sum(k for nm, k in names.items() if nm not in real) / total}


def group_of(label: str) -> str:
    return re.sub(r"_s\d+$", "", label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+", help="evaluation grids, each with <corpus>/gt and <corpus>/models")
    ap.add_argument("--corpora", nargs="+", default=CORPORA)
    ap.add_argument("--models", nargs="+", default=None, help="model labels (default: every model of the run)")
    ap.add_argument("--out", type=Path, default=Path("logs/eval/model_chord_vocabulary.json"))
    a = ap.parse_args()
    res = {}
    for run in a.runs:
        for corpus in a.corpora:
            base = run / corpus
            if not (base / "gt" / "gt.pt").exists():
                print(f"skip {base}: no gt/gt.pt")
                continue
            names_file = base / "chord_names_augmented.json"
            if not names_file.exists():  # older runs (old vocabulary) did not copy it
                names_file = Path("checkpoints/chord_names_augmented.json")
            tok = HooktheoryTokenizer(chord_names=json.load(open(names_file)))
            on_names = {i: k[len("CHORD_ON_"):] for k, i in tok.name_to_id.items() if k.startswith("CHORD_ON_")}
            n = torch.load(base / "gt" / "gt.pt", map_location="cpu", weights_only=False).shape[0]
            real = onsets(base / "gt" / "gt.pt", n, on_names)
            out = {"vocabulary": len(on_names), "windows": n, "real": summary(real, real), "models": {}}
            labels = a.models or sorted(p.name for p in (base / "models").iterdir() if (p / "preds.pt").exists())
            for label in labels:
                out["models"][label] = summary(onsets(base / "models" / label / "preds.pt", n, on_names), real)
            groups = {}
            for label, s in out["models"].items():
                groups.setdefault(group_of(label), []).append(s)
            keys = ["names", "eff_names", "types", "eff_types", "top3_types", "real_covered", "outside_real"]
            out["groups"] = {g: {k: float(np.mean([s[k] for s in ss])) for k in keys} for g, ss in groups.items()
                             if all(s.get("onsets") for s in ss)}
            res[f"{run.name}/{corpus}"] = out
            print(f"\n{run.name}/{corpus}: {n} windows, vocabulary {len(on_names)} names")
            print(f"  {'source':<34}{'names':>7}{'eff':>7}{'types':>7}{'eff':>6}{'top3':>6}{'cov':>6}{'out':>6}")
            r = out["real"]
            print(f"  {'real':<34}{r['names']:>7}{r['eff_names']:>7.1f}{r['types']:>7}{r['eff_types']:>6.1f}"
                  f"{r['top3_types']:>6.2f}{1:>6.2f}{0:>6.2f}")
            for g, s in out["groups"].items():
                print(f"  {g:<34}{s['names']:>7.0f}{s['eff_names']:>7.1f}{s['types']:>7.0f}{s['eff_types']:>6.1f}"
                      f"{s['top3_types']:>6.2f}{s['real_covered']:>6.2f}{s['outside_real']:>6.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
