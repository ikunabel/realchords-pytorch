#!/usr/bin/env python3
"""Summary and figure of the densify probe (scripts/eval/densify_probe.py; journal/experiments/GAPT_VS_MLE.md,
"Does melody density cause the chord changes?", 2026-11-29).

Per model and condition (sparse / original / dense melody): mean melody onsets per bar, chord changes per bar and
on-beat share over songs (each song = mean of its seeds), 95% bootstrap intervals over songs (10,000 resamples).
Paired differences per song: dense - original and original - sparse, and the slope = added chord changes per added
melody onset (ratio of the mean differences, bootstrapped over songs). Real chords are the same in all conditions.
Also per corpus for dense - original.

    python scripts/eval/densify_summary.py logs/eval/densify_probe/densify_<stamp>.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1])
d = json.load(open(src))
rng = np.random.default_rng(0)
B = 10000
CONDS = ["sparse", "original", "dense"]
KEYS = ["melody_onsets_per_bar", "changes_per_bar", "on_beat_share"]


def per_song(rows):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in KEYS:
            if r.get(k) is not None and not (isinstance(r[k], float) and np.isnan(r[k])):
                acc[r["song"]][k].append(r[k])
    return {s: {k: float(np.mean(v)) for k, v in kv.items()} for s, kv in acc.items()}


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]  # on-beat share is undefined for a run without chord changes
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975)), "n": len(x)}


def slope(dc, do):
    dc, do = np.asarray(dc), np.asarray(do)
    idx = rng.integers(0, len(dc), (B, len(dc)))
    s = dc[idx].mean(1) / do[idx].mean(1)
    return {"mean": float(dc.mean() / do.mean()), "lo": float(np.quantile(s, 0.025)), "hi": float(np.quantile(s, 0.975))}


songs = d["songs"]
real = {c: {s: r for s, r in zip(songs, d["real_chords"][c])} for c in CONDS}
out = {"source": str(src), "n_songs": len(songs), "models": {}}
out["real"] = {c: {k: ci([real[c][s][k] for s in songs if real[c][s].get(k) is not None]) for k in KEYS} for c in CONDS}
for model, runs in d["runs"].items():
    ps = {c: per_song(runs[c]) for c in CONDS}
    common = sorted(set.intersection(*(set(ps[c]) for c in CONDS)))
    m = {"n_songs": len(common), "cond": {}, "diff": {}, "per_corpus_dense": {}}
    for c in CONDS:
        m["cond"][c] = {k: ci([ps[c][s][k] for s in common if k in ps[c][s]]) for k in KEYS[:2]}
        ob = [ps[c][s]["on_beat_share"] for s in common if "on_beat_share" in ps[c][s]]
        m["cond"][c]["on_beat_share"] = ci(ob)
    for name, hi, lo in (("dense-original", "dense", "original"), ("original-sparse", "original", "sparse")):
        dc = [ps[hi][s]["changes_per_bar"] - ps[lo][s]["changes_per_bar"] for s in common]
        do = [ps[hi][s]["melody_onsets_per_bar"] - ps[lo][s]["melody_onsets_per_bar"] for s in common]
        m["diff"][name] = {"changes_per_bar": ci(dc), "melody_onsets_per_bar": ci(do), "slope": slope(dc, do)}
    by = defaultdict(list)
    for s in common:
        by[s.split(":", 1)[0]].append(s)
    for corpus, ss in sorted(by.items()):
        dc = [ps["dense"][s]["changes_per_bar"] - ps["original"][s]["changes_per_bar"] for s in ss]
        do = [ps["dense"][s]["melody_onsets_per_bar"] - ps["original"][s]["melody_onsets_per_bar"] for s in ss]
        m["per_corpus_dense"][corpus] = {"n": len(ss), "changes_per_bar": ci(dc), "slope": slope(dc, do)}
    out["models"][model] = m

outp = REPO / "logs/eval/densify_probe/densify_summary.json"
json.dump(out, open(outp, "w"), indent=1)

f = lambda r: f"{r['mean']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"  # noqa: E731
lines = [f"source {src.name}, {len(songs)} songs (7 corpora pooled), 2 seeds per song", "",
         "changes per bar (sparse / original / dense melody); melody onsets per bar "
         + " / ".join(f"{out['real'][c]['melody_onsets_per_bar']['mean']:.2f}" for c in CONDS)
         + f"; real chords {out['real']['original']['changes_per_bar']['mean']:.2f}", ""]
lines.append("| model | sparse | original | dense | dense - original | slope dense | original - sparse | slope sparse |")
lines.append("|---|---|---|---|---|---|---|---|")
for model, m in out["models"].items():
    c = m["cond"]
    lines.append(f"| {model} | {f(c['sparse']['changes_per_bar'])} | {f(c['original']['changes_per_bar'])} | "
                 f"{f(c['dense']['changes_per_bar'])} | {f(m['diff']['dense-original']['changes_per_bar'])} | "
                 f"{f(m['diff']['dense-original']['slope'])} | {f(m['diff']['original-sparse']['changes_per_bar'])} | "
                 f"{f(m['diff']['original-sparse']['slope'])} |")
lines += ["", "on-beat share of chord changes (sparse / original / dense):"]
for model, m in out["models"].items():
    lines.append(f"- {model}: " + " / ".join(f"{m['cond'][c]['on_beat_share']['mean']:.2f}" for c in CONDS))
lines.append(f"- real: {out['real']['original']['on_beat_share']['mean']:.2f}")
lines += ["", "dense - original changes per bar per corpus [slope]:"]
corp = list(next(iter(out["models"].values()))["per_corpus_dense"])
lines.append("| model | " + " | ".join(corp) + " |")
lines.append("|---|" + "---|" * len(corp))
for model, m in out["models"].items():
    lines.append(f"| {model} | " + " | ".join(
        f"{m['per_corpus_dense'][k]['changes_per_bar']['mean']:+.2f} [{m['per_corpus_dense'][k]['slope']['mean']:.2f}]"
        for k in corp) + " |")
lines.append("| n songs | " + " | ".join(str(next(iter(out["models"].values()))["per_corpus_dense"][k]["n"]) for k in corp) + " |")
txt = "\n".join(lines)
(REPO / "logs/eval/densify_probe/densify_summary.txt").write_text(txt + "\n")
print(txt)

# figure: chord changes per bar against melody onsets per bar, one line per model (sparse -> original -> dense)
colors = {"Online MLE": "#7a8597", "ReaLchords": "#d08a2a", "GAPT": "#c2453b", "Online MLE 7 datasets": "#3d6fb0",
          "GAPT 7 datasets": "#7b3fa0"}
styles = {"Online MLE": "--", "ReaLchords": "--", "GAPT": "--"}
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
xs = [out["real"][c]["melody_onsets_per_bar"]["mean"] for c in CONDS]
ax.axhline(out["real"]["original"]["changes_per_bar"]["mean"], color="#222", lw=1, ls=":")
ax.text(xs[0], out["real"]["original"]["changes_per_bar"]["mean"] + 0.03, "real chords (same in all conditions)",
        fontsize=8, color="#222")
for model, m in out["models"].items():
    y = [m["cond"][c]["changes_per_bar"]["mean"] for c in CONDS]
    lo = [m["cond"][c]["changes_per_bar"]["lo"] for c in CONDS]
    hi = [m["cond"][c]["changes_per_bar"]["hi"] for c in CONDS]
    ax.plot(xs, y, marker="o", ms=5, lw=2, color=colors.get(model), ls=styles.get(model, "-"),
            label=model + (" (Hooktheory)" if model in styles else ""))
    ax.fill_between(xs, lo, hi, color=colors.get(model), alpha=0.15, lw=0)
for x, c in zip(xs, CONDS):
    ax.annotate(c, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8, color="#555")
ax.set_xlabel("melody onsets per bar (same pitches, same harmony)")
ax.set_ylabel("chord changes per bar")
ax.set_title(f"Densify probe: melody density changed, harmony fixed ({len(songs)} songs, 7 corpora)", fontsize=9)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
png = REPO / "journal/experiments/figures/densify_probe.png"
png.parent.mkdir(exist_ok=True)
fig.savefig(png)
print("wrote", outp, "and", png)
