#!/usr/bin/env python3
"""Do real off-beat chord changes anticipate the next beat's chord? (journal/experiments/OFFBEAT_ANTICIPATION.md)

Motivation: in ReaLJam's forced-timing modes the player can trigger a chord change on an off-beat frame t; the chord is
then drawn from the model's chord-onset distribution at t, renormalised (`analyze_chord_onset_timing.py`). Off the beat
that distribution is nearly flat (8th offbeats about 4 nats, 16ths about 5.3-6 nats for the RL models). Proposal
(2026-11-27): an off-beat change is usually an anticipation of the next beat's chord, so draw the forced chord from the
model's distribution for the *next beat* b instead ("beat-snapped lookahead"). This script tests that on real songs,
teacher-forced: at every real off-beat chord change, which distribution ranks the real chord higher?

Per event (real chord change at off-beat frame t, real new chord C, previous chord P, next beat frame b = the first
multiple of 4 after t), three distributions over chord onsets, each renormalised over the onset tokens:
  A        what ReaLJam samples today: the model's onset distribution at t (history: real chords and melody up to t-1;
           chord-first interleaving, so the melody at t is not yet seen)
  B_held   the beat-snapped proposal without any future information: the history is changed so that nothing happened
           after t-1 (chords t..b-1 = holds of P, melody t..b-1 = the melody at t-1 continued: a held note stays held,
           silence stays silence), then the onset distribution at b. Same information as A.
  B_real   as B_held but with the real melody for t..b-1 (up to 3 frames of future melody: an upper bound, which the
           live system would only have as imagined melody)
For each: log P(C), rank of C, top-1 / top-5 hit, and the chance a draw at temperature T (ReaLJam's default 0.8) is C.
Events are split by offset (8th = frame 2 of the beat, 16th = frames 1 and 3) and by whether the change is an
anticipation in the data (C still sounding, without a re-strike, at beat b). Paired differences B - A with 95%
bootstrap intervals over songs (descriptive, no tests: journal decision 2026-11-26).

Data: the test splits of the 7 corpora, pooled (4/4 songs only; first 256 frames of each song, crops on bar lines),
tokenised with each model's own vocabulary (`analyze_chord_onset_timing.build_loader`, asserted). Events need
t >= --min_history frames. Off-beat changes are rare in the data (about 2% of changes in a 16-song Hooktheory check),
hence all 7 corpora; in ReaLJam sessions players push about a fifth of their changes onto the "and"
(`reference/REALJAM_CHORD_TIMING.md`), which is why the forced off-beat case matters live.

    python scripts/eval/offbeat_anticipation.py --models "GAPT 7 datasets" "Online MLE 7 datasets" --num_songs -1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_chord_onset_timing import build_loader  # noqa: E402

from realchords.realjam import agent_interface  # noqa: E402

VARIANTS = ["A", "B_held", "B_real"]
FIELDS = ["logp", "rank", "top1", "top5", "p_draw"]


def onset_logits_at(model, seqs: torch.Tensor, frames: torch.Tensor, on_lo: int, on_hi: int) -> torch.Tensor:
    """Log-probabilities (renormalised over chord onsets) of the chord at frame `frames[i]` of sequence i.
    seqs [N, L] interleaved [BOS, c0, m0, c1, m1, ...]; the logits at position 2k predict chord k."""
    with torch.no_grad():
        logits, _ = model.net(seqs[:, :-1], return_intermediates=True)
        rows = logits[torch.arange(seqs.size(0)), 2 * frames].float()
    return F.log_softmax(rows[:, on_lo:on_hi + 1], dim=-1)


def scores(logp_on: torch.Tensor, target: torch.Tensor, temperature: float) -> dict:
    """Per row: log P(target), its rank (1 = most likely), top-1 / top-5 hit, P(draw at T = target)."""
    lp = logp_on[torch.arange(len(target)), target]
    rank = (logp_on > lp.unsqueeze(1)).sum(1) + 1
    draw = F.softmax(logp_on / temperature, dim=-1)[torch.arange(len(target)), target]
    return {"logp": lp.tolist(), "rank": rank.tolist(), "top1": (rank == 1).float().tolist(),
            "top5": (rank <= 5).float().tolist(), "p_draw": draw.tolist()}


def find_events(chords: list, tk, n_valid: int, min_history: int, fpb: int) -> list:
    """Real off-beat chord changes in one song's chord lane (token ids, length n_valid)."""
    on_lo, on_hi = tk.chord_on_token_range
    hold_lo, _ = tk.chord_hold_token_range
    off = on_lo - hold_lo

    def chord_id(tok):  # onset id of the chord a token belongs to, else -1
        if on_lo <= tok <= on_hi:
            return tok
        if hold_lo <= tok < on_lo:
            return tok + off
        return -1

    ev = []
    for t in range(max(min_history, 1), n_valid):
        if t % fpb == 0 or not (on_lo <= chords[t] <= on_hi):
            continue
        prev, new = chord_id(chords[t - 1]), chords[t]
        if prev < 0 or prev == new:
            continue
        b = (t // fpb + 1) * fpb
        if b >= n_valid:
            continue
        antic = all(chords[k] == new - off for k in range(t + 1, b + 1))
        ev.append({"t": t, "b": b, "C": new, "P": prev, "offset": "8th" if t % fpb == fpb // 2 else "16th",
                   "anticipation": antic})
    return ev


def run_model(args, agent, label: str) -> dict:
    model = agent.models[label]
    tk = agent.tokenizer_for(label)
    on_lo, on_hi = tk.chord_on_token_range
    hold_lo, _ = tk.chord_hold_token_range
    off = on_lo - hold_lo
    loader = build_loader(args, agent, label)
    dev = next(model.parameters()).device
    n_batches = len(loader) if args.num_songs < 0 else math.ceil(args.num_songs / args.batch_size)
    rows, song_idx, n_changes = [], 0, {"onbeat": 0, "offbeat": 0}
    for bi, batch in enumerate(tqdm(loader, total=n_batches, desc=label)):
        if bi >= n_batches:
            break
        seq = batch["targets"].to(dev)
        for s in range(seq.size(0)):
            x = seq[s]
            chords = x[1::2].tolist()
            mel = x[2::2].tolist()
            n_valid = next((i for i, c in enumerate(chords) if c in (tk.pad_token, tk.eos_token)), len(chords))
            n_valid = min(n_valid, len(mel))
            for k in range(max(args.min_history, 1), n_valid):  # all real changes (same rule as events), for the share
                prev = chords[k - 1] + off if hold_lo <= chords[k - 1] < on_lo else chords[k - 1]
                if on_lo <= chords[k] <= on_hi and on_lo <= prev <= on_hi and prev != chords[k]:
                    n_changes["offbeat" if k % args.frames_per_bar_beat else "onbeat"] += 1
            ev = find_events(chords, tk, n_valid, args.min_history, args.frames_per_bar_beat)
            if ev:
                t_idx = torch.tensor([e["t"] for e in ev], device=dev)
                b_idx = torch.tensor([e["b"] for e in ev], device=dev)
                C = torch.tensor([e["C"] - on_lo for e in ev], device=dev)
                with torch.no_grad():  # A: one teacher-forced pass of the real song, read at every event's frame t
                    lg, _ = model.net(x.unsqueeze(0)[:, :-1], return_intermediates=True)
                lp_a = F.log_softmax(lg[0, 2 * t_idx].float()[:, on_lo:on_hi + 1], dim=-1)
                res = {"A": scores(lp_a, C, args.temperature)}
                for var in ("B_held", "B_real"):
                    xs = x.unsqueeze(0).repeat(len(ev), 1)
                    for i, e in enumerate(ev):
                        hold_p = e["P"] - off
                        m_prev = mel[e["t"] - 1]
                        m_cont = tk.note_on_id_to_note_id(m_prev) if tk.is_note_on(m_prev) else m_prev
                        for k in range(e["t"], e["b"]):
                            xs[i, 2 * k + 1] = hold_p
                            if var == "B_held":
                                xs[i, 2 * k + 2] = m_cont
                    lp = torch.cat([onset_logits_at(model, xs[j:j + args.event_batch], b_idx[j:j + args.event_batch],
                                                    on_lo, on_hi) for j in range(0, len(ev), args.event_batch)])
                    res[var] = scores(lp, C, args.temperature)
                for i, e in enumerate(ev):
                    rows.append({"song": song_idx, "offset": e["offset"], "anticipation": e["anticipation"],
                                 **{f"{v}_{f}": res[v][f][i] for v in VARIANTS for f in FIELDS}})
            song_idx += 1
    return {"model": label, "songs": song_idx, "changes": n_changes, "events": rows}


def summarise(rows: list, n_boot: int, seed: int) -> dict:
    """Means per variant and paired B - A differences with 95% bootstrap intervals over songs."""
    if not rows:
        return {"n_events": 0}
    songs = np.array([r["song"] for r in rows])
    uniq = np.unique(songs)
    by_song = {s: np.where(songs == s)[0] for s in uniq}
    out = {"n_events": len(rows), "n_songs": len(uniq)}
    for v in VARIANTS:
        for f in FIELDS:
            vals = np.array([r[f"{v}_{f}"] for r in rows], float)
            out[f"{v}_{f}"] = float(np.median(vals) if f == "rank" else vals.mean())
    rng = np.random.default_rng(seed)
    for v in ("B_held", "B_real"):
        for f in ("logp", "top1", "p_draw"):
            d = np.array([r[f"{v}_{f}"] - r[f"A_{f}"] for r in rows], float)
            boots = []
            for _ in range(n_boot):
                idx = np.concatenate([by_song[s] for s in rng.choice(uniq, len(uniq))])
                boots.append(d[idx].mean())
            out[f"{v}-A_{f}"] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        out[f"{v}_ranks_higher"] = float(np.mean([r[f"{v}_rank"] < r["A_rank"] for r in rows]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["GAPT 7 datasets", "Online MLE 7 datasets"])
    ap.add_argument("--datasets", nargs="+", default=["hooktheory", "pop909", "emopia_plus", "nottingham", "wikifonia",
                                                       "chord_melody_dataset", "jazzmus"],
                    help="test sets, pooled (7-set models: all 7 corpora)")
    ap.add_argument("--dataset_split", default="test")
    ap.add_argument("--num_songs", type=int, default=64, help="-1 for the whole split")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--event_batch", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--frames_per_bar", type=int, default=16)
    ap.add_argument("--frames_per_bar_beat", type=int, default=4, help="frames per beat")
    ap.add_argument("--min_history", type=int, default=16, help="first frame an event may sit on (one bar of context)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chord_names_path", default=str(Path(agent_interface.REALJAM_CHECKPOINT_DIR)
                                                     / "chord_names_augmented.json"))
    ap.add_argument("--only_4_4", action="store_true", default=True)
    ap.add_argument("--common_vocab", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output_dir", default="logs/eval/offbeat_anticipation")
    args = ap.parse_args()

    agent = agent_interface.Agent(compile=False, voicings_path=None)
    results = []
    for label in args.models:
        if label not in agent.models:
            raise SystemExit(f"Unknown model '{label}'. Available: {list(agent.models)}")
        agent.models[label].to(args.device).eval()
        r = {"model": label, "songs": {}, "changes": {}, "events_per_corpus": {}}
        ev = []
        for d in args.datasets:
            args.dataset_name = d
            rd = run_model(args, agent, label)
            r["songs"][d], r["changes"][d] = rd["songs"], rd["changes"]
            r["events_per_corpus"][d] = len(rd["events"])
            for e in rd["events"]:
                e["corpus"], e["song"] = d, f"{d}:{e['song']}"
            ev += rd["events"]
        r["summary"] = {}
        groups = {"all": ev, "anticipations": [e for e in ev if e["anticipation"]],
                  "not_anticipations": [e for e in ev if not e["anticipation"]],
                  "8th": [e for e in ev if e["offset"] == "8th"], "16th": [e for e in ev if e["offset"] == "16th"]}
        for g, rows in groups.items():
            r["summary"][g] = summarise(rows, args.n_boot, args.seed)
        r["events"] = ev
        results.append(r)
        print(f"\n{label}: songs {r['songs']}\n  real changes on / off the beat {r['changes']}\n"
              f"  off-beat events {r['events_per_corpus']} (total {len(ev)})")
        for g in groups:
            s = r["summary"][g]
            if not s["n_events"]:
                continue
            print(f"  {g:18s} n={s['n_events']:5d}  " + "  ".join(
                f"{v}: logP {s[f'{v}_logp']:6.2f} top1 {s[f'{v}_top1']:.3f} top5 {s[f'{v}_top5']:.3f} "
                f"draw {s[f'{v}_p_draw']:.3f} rank {s[f'{v}_rank']:.0f}" for v in VARIANTS))
            for v in ("B_held", "B_real"):
                d = s[f"{v}-A_logp"]
                t1 = s[f"{v}-A_top1"]
                dr = s[f"{v}-A_p_draw"]
                print(f"  {'':18s} {v}-A: logP {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]  top1 {t1[0]:+.3f} "
                      f"[{t1[1]:+.3f}, {t1[2]:+.3f}]  draw {dr[0]:+.3f} [{dr[1]:+.3f}, {dr[2]:+.3f}]  "
                      f"ranks C higher {s[f'{v}_ranks_higher']:.2f}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"offbeat_anticipation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps({"args": vars(args), "results": results}))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
