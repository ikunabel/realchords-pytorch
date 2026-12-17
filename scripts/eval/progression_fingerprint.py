#!/usr/bin/env python3
"""Progression fingerprint: the most common runs of 2, 3 and 4 consecutive chords, per corpus and per model (2026-12-16).

User: "with more generality how the chord progression evolves, how they are different across corpora and model
response" -- a descriptive view, not a tested metric (journal/reference/METRICS.md, "Progression fingerprint").

A chord is read as note_seq's chord-symbol grammar reads its name (user, 2026-12-16: "I kinda want the 29 kinds and
have an honest picture"): root, one of note_seq's 29 chord kinds (maj, m, aug, dim, 7, maj7, m7, dim7, aug7, m7b5,
m(maj7), 6, m6, 9, maj9, m9, aug9, 6/9, 11, maj11, m11, 13, maj13, m13, sus2, sus4, 7sus, ped, 5), then scale-degree
modifications (add6, #11, b13, ...), then the bass. By default a pattern keeps the full name up to transposition
(kind, modifications, slash bass as an interval above the root: G7(#11)/B -> 7(#11)/3; user, 2026-12-16: "we can just
use the full granularity chord names from our vocab"); --granularity kind keeps only the kind (G7 = G7(#11) = G7/B). Corpus chords are named as the
tokenizer names them (to_chord_name), model chords are vocabulary names, so both sides are read the same way.

Chords are taken at their onsets, consecutive identical chords (after the reduction) merged, so a run counts chord
changes, not re-strikes or held chords, whatever their durations. A gap without a chord ends a run. Every run of n
consecutive chords (n = 2, 3, 4) is one pattern: the chords' qualities and the signed root steps between them, folded
into -5..+6 semitones (up 7 = down 5; the tritone is +6), with no chord taken as a tonic (user, 2026-12-16: "not to
anchor anything ... these are relative stats"): Dm7-G7-C -> "m7 +5 7 +5 maj", wherever the run starts, so it is one
entry of the 3-chord table whatever surrounds it. Transposition-invariant: no key is needed. (A first version wrote
patterns as roman numerals relative to the last chord; the counts are the same, only the labels differed.)

Per source and n: number of runs, distinct patterns, effective number (exp entropy), share of the 10 most common, the
top patterns with shares; against real music on the same windows (evaluation runs): how many of the model's top 10 are
in real music's top 10, and the share of the model's runs that fall in real music's top 10 (real: its top-10 share).

Sources:
    --cache <corpus> ...   real music from data/cache/<corpus>/{train,valid,test}.jsonl (plain, unaugmented)
    --runs <grid> ...      evaluation outputs: <grid>/<corpus>/gt/gt.pt (real, same windows) and models/<label>/preds.pt

    python scripts/eval/progression_fingerprint.py --cache hooktheory pop909 nottingham jazzmus
    python scripts/eval/progression_fingerprint.py --runs logs/custom_eval/gapt_loo_ownrewards_all \\
        logs/custom_eval/dataset_loo_new --models 7sets_s42 7sets_s43 7sets_s44
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CORPORA = ["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia", "chord_melody_dataset", "jazzmus"]
NS = (2, 3, 4)


# note_seq's 29 chord kinds (chord_symbols_lib._CHORD_KINDS), by their first abbreviation, with readable labels
KIND_LABEL = {"": "maj", "m": "m", "+": "aug", "o": "dim", "7": "7", "maj7": "maj7", "m7": "m7", "o7": "dim7",
              "+7": "aug7", "m7b5": "m7b5", "mmaj7": "m(maj7)", "6": "6", "m6": "m6", "9": "9", "maj9": "maj9",
              "m9": "m9", "+9": "aug9", "6/9": "6/9", "11": "11", "maj11": "maj11", "m11": "m11", "13": "13",
              "maj13": "maj13", "m13": "m13", "sus2": "sus2", "sus": "sus4", "sus7": "7sus", "ped": "ped", "5": "5"}


# the bass as an interval above the root, as in Harte's notation (C/E -> /3); "1" = root position
BASS_LABEL = ["1", "b2", "2", "b3", "3", "4", "b5", "5", "#5", "6", "b7", "7"]
GRANULARITY = ("kind", "modifications", "full")
SLASH_BASS = re.compile(r"/([A-G](?:#*|b*))$")  # a bass note at the end (not the slash inside the kind 6/9)


@lru_cache(maxsize=None)
def parse_name(name: str):
    """A chord name -> (root pitch class, kind, modifications, bass interval, suffix), as note_seq's chord-symbol grammar reads it: root, one of
    its 29 kinds, scale-degree modifications (add / add# / addb / no / # / b + degree), optional /bass (ignored). The
    longest kind that fits is taken (note_seq's own regex takes the first, reading Dm7b5 as m7 + b5). None if it does
    not parse."""
    from note_seq import chord_symbols_lib as csl
    m = re.match(csl._ROOT_PATTERN, name)
    if not m:
        return None
    rest = name[m.end():]
    mods_bass = re.compile("(%s)(%s)$" % (csl._MODIFICATIONS_PATTERN, csl._BASS_PATTERN))
    kinds = sorted(((ab, ks[0]) for ks, _ in csl._CHORD_KINDS for ab in ks), key=lambda x: -len(x[0]))
    for ab, first in kinds:
        if rest.startswith(ab):
            mb = mods_bass.match(rest[len(ab):])
            if mb:
                mods = tuple(a + d for a, d in csl._MODIFICATION_REGEX.findall(mb.group(1)))
                try:
                    root = csl.chord_symbol_root(name)
                    bass = csl.chord_symbol_bass(name)
                except Exception:  # noqa: BLE001
                    return None
                # suffix: the name without its root, the slash bass as an interval above the root (G7(#11)/B ->
                # 7(#11)/3); the vocabulary spells each chord one way, so it is the name up to transposition
                suffix = SLASH_BASS.sub(f"/{BASS_LABEL[(bass - root) % 12]}", rest)
                return root, KIND_LABEL[first], mods, BASS_LABEL[(bass - root) % 12], suffix
    return None


def label(chord, granularity: str):
    """(root, kind, mods, bass, suffix) -> what a pattern distinguishes: the kind only, kind + modifications, or the full
    name without its root (the suffix; user, 2026-12-16: "just strip the absolute pitch value from the beginning of the
    chord's name")."""
    root, kind, mods, _, suffix = chord
    return {"kind": (root, kind), "modifications": (root, kind, mods), "full": (root, suffix)}[granularity]


def runs_from_events(events, granularity: str):
    """events: list of chords or None (a gap) -> list of runs (consecutive chords, identical neighbours merged)."""
    runs, cur = [], []
    for e in events:
        if e is None:
            if cur:
                runs.append(cur)
            cur = []
            continue
        lab = label(e, granularity)
        if not cur or cur[-1] != lab:
            cur.append(lab)
    if cur:
        runs.append(cur)
    return runs


def step(a: int, b: int) -> int:
    """Signed root step from pitch class a to b, folded into -5..+6 semitones (up 7 = down 5, tritone +6)."""
    d = (b - a) % 12
    return d - 12 if d > 6 else d


def pattern(chords) -> tuple:
    """(quality, step, quality, step, ..., quality): qualities (with modifications and bass if kept) and the root steps."""
    out = [tuple(chords[0][1:])]
    for prev, cur in zip(chords, chords[1:]):
        out += [step(prev[0], cur[0]), tuple(cur[1:])]
    return tuple(out)


def pattern_name(p) -> str:
    def quality(q):
        if len(q) == 1:  # full: the suffix as written ("" = major triad)
            return q[0] or "maj"
        return q[0] + ("(" + ",".join(q[1]) + ")" if len(q) > 1 and q[1] else "")
    return " ".join(quality(x) if isinstance(x, tuple) else f"{x:+d}" for x in p)


def count(all_runs, chord_events):
    """-> {n: Counter of patterns}, base-quality Counter, extension Counter, chords with an extension."""
    counts = {n: Counter() for n in NS}
    for run in all_runs:
        for n in NS:
            for i in range(len(run) - n + 1):
                counts[n][pattern(run[i:i + n])] += 1
    kinds, mods, with_mod, slash = Counter(), Counter(), 0, 0
    for c in chord_events:
        kinds[c[1]] += 1
        mods.update(c[2])
        with_mod += bool(c[2])
        slash += c[3] != "1"
    return counts, kinds, mods, with_mod, slash


def summarise(counts, kinds, mods, with_mod, slash, n_chords, top, real=None) -> dict:
    out = {"chords": n_chords, "kinds": {b: k / n_chords for b, k in kinds.most_common()},
           "with_modification": with_mod / n_chords if n_chords else None,
           "slash": slash / n_chords if n_chords else None,
           "modifications": {e: k / n_chords for e, k in mods.most_common(12)}, "n": {}}
    for n, c in counts.items():
        total = sum(c.values())
        if not total:
            out["n"][n] = {"runs": 0}
            continue
        ent = -sum(k / total * math.log(k / total) for k in c.values())
        top10 = [p for p, _ in c.most_common(10)]
        r = {"runs": total, "distinct": len(c), "effective": math.exp(ent),
             "top10_share": sum(c[p] for p in top10) / total,
             "top": [[pattern_name(p), k / total] for p, k in c.most_common(top)], "_top10": top10}
        if real is not None and real["n"][n].get("runs"):
            rt = set(real["n"][n]["_top10"])
            r["top10_in_real_top10"] = len(rt & set(top10))
            r["share_in_real_top10"] = sum(k for p, k in c.items() if p in rt) / total
        out["n"][n] = r
    return out


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def cache_events(corpus: str, splits):
    """Real chords of a corpus from the data cache, named as the tokenizer names them (to_chord_name): one event list
    per song, gaps as None."""
    from realchords.utils.data_utils import to_chord_name
    songs = []
    for split in splits:
        path = Path("data/cache") / corpus / f"{split}.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                harmony = json.loads(line)["annotations"].get("harmony") or []
                events, prev_off = [], None
                for h in sorted(harmony, key=lambda h: h["onset"]):
                    if prev_off is not None and h["onset"] > prev_off + 1e-6:
                        events.append(None)
                    name = to_chord_name(h["root_pitch_class"], h["root_position_intervals"])
                    c = parse_name(name)
                    events.append(c if c is not None else (h["root_pitch_class"], "unparsed", (name,), "1", name))
                    prev_off = h["offset"]
                songs.append(events)
    return songs


def tensor_events(path: Path, n_rows: int, tok_info):
    """Chord lane of saved sequences: one event list per window (onsets; SILENCE = gap; PAD/EOS end)."""
    import torch
    on, silence, stop = tok_info
    seq = torch.load(path, map_location="cpu", weights_only=False)[:n_rows]
    windows = []
    for row in seq[:, 1::2].tolist():
        events = []
        for t in row:
            if t in stop:
                break
            if t == silence:
                if events and events[-1] is not None:
                    events.append(None)
            elif t in on:
                events.append(on[t])
        windows.append(events)
    return windows


def analyse(windows, granularity, top, real=None):
    runs = [r for w in windows for r in runs_from_events(w, granularity)]
    chords = [e for w in windows for e in w if e is not None]
    return summarise(*count(runs, chords), len(chords), top, real)


def show(title, res):
    print(f"\n{title}: {res['chords']} chords, {len(res['kinds'])} kinds used, with modifications "
          f"{res['with_modification']:.0%}, slash {res['slash']:.0%}; kinds " + ", ".join(f"{b} {v:.1%}" for b, v in list(res["kinds"].items())[:8])
          + "; modifications " + ", ".join(f"{e} {v:.1%}" for e, v in list(res["modifications"].items())[:5]))
    for n, r in res["n"].items():
        if not r.get("runs"):
            continue
        cmp = (f", {r['top10_in_real_top10']}/10 in real top 10, {r['share_in_real_top10']:.0%} of runs in it"
               if "top10_in_real_top10" in r else "")
        print(f"  n={n}: {r['runs']} runs, {r['distinct']} distinct, effective {r['effective']:.0f}, "
              f"top 10 {r['top10_share']:.0%}{cmp}")
        print("    " + "  ".join(f"{name} {share:.1%}" for name, share in r["top"][:8]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", nargs="*", default=[], help="corpora read from data/cache (real music)")
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--runs", type=Path, nargs="*", default=[], help="evaluation grids")
    ap.add_argument("--corpora", nargs="+", default=CORPORA, help="corpora of the evaluation grids")
    ap.add_argument("--models", nargs="+", default=None, help="model labels (default: every model of the grid)")
    ap.add_argument("--granularity", choices=GRANULARITY, default="full",
                    help="what a chord in a pattern keeps: kind (G7 = G7(#11) = G7/B), + modifications, or full "
                         "(+ slash bass: the vocabulary name up to transposition)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("logs/eval/progression_fingerprint.json"))
    a = ap.parse_args()
    res = {"granularity": a.granularity, "cache": {}, "runs": {}}

    for corpus in a.cache:
        r = analyse(cache_events(corpus, a.splits), a.granularity, a.top)
        res["cache"][corpus] = r
        show(f"{corpus} (data cache, {'+'.join(a.splits)})", r)

    for run in a.runs:
        import torch
        from realchords.dataset.hooktheory_tokenizer import HooktheoryTokenizer
        for corpus in a.corpora:
            base = run / corpus
            if not (base / "gt" / "gt.pt").exists():
                print(f"skip {base}: no gt/gt.pt")
                continue
            names_file = base / "chord_names_augmented.json"
            if not names_file.exists():
                names_file = Path("checkpoints/chord_names_augmented.json")
            tok = HooktheoryTokenizer(chord_names=json.load(open(names_file)))
            on = {}
            for k, i in tok.name_to_id.items():
                if k.startswith("CHORD_ON_"):
                    c = parse_name(k[len("CHORD_ON_"):])
                    on[i] = c if c is not None else (0, "unparsed", (k,), "1", k)
            tok_info = (on, tok.name_to_id["SILENCE"], {tok.pad_token, tok.eos_token})
            n_rows = torch.load(base / "gt" / "gt.pt", map_location="cpu", weights_only=False).shape[0]
            real = analyse(tensor_events(base / "gt" / "gt.pt", n_rows, tok_info), a.granularity, a.top)
            out = {"real": real, "models": {}}
            show(f"{run.name}/{corpus} real ({n_rows} windows)", real)
            labels = a.models or sorted(p.name for p in (base / "models").iterdir() if (p / "preds.pt").exists())
            for lab in labels:
                out["models"][lab] = analyse(tensor_events(base / "models" / lab / "preds.pt", n_rows, tok_info),
                                             a.granularity, a.top, real)
                show(f"{run.name}/{corpus} {lab}", out["models"][lab])
            res["runs"][f"{run.name}/{corpus}"] = out

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(strip_private(res), indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
