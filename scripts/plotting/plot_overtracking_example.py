#!/usr/bin/env python3
"""A concrete example of over-tracking: GAPT's chords change with the melody's notes (2026-12-16, for the pitch).

User: "can you render the score of such an occurrence where chords started changing erratically? did we save the
corresponding song where it happened?" -- no single song was saved (the densify probe stored aggregates), so this
generates one: the same setup as scripts/eval/densify_probe.py (first 128 frames of a test song, primed with the real
chords for 8 beats, then the model's own chords free-running against the song's ORIGINAL melody, temperature 1.0).

  --scan    generate for every eligible test song of --datasets, rank songs by how many more chord changes per bar the
            model makes than the real chords (beats 9-32), print the top ones, save them to --scan_out
  --song    plot one song (the key printed by --scan) as a piano roll: melody (orange), the real chord symbols and the
            model's chord symbols (blue), bars and beats; writes --out (PDF / PNG)

    python scripts/plotting/plot_overtracking_example.py --scan --datasets pop909 wikifonia nottingham
    python scripts/plotting/plot_overtracking_example.py --song "pop909:<url>" --out figures/overtracking_example.pdf
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval")]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="GAPT 7 datasets")
ap.add_argument("--datasets", nargs="+", default=["pop909", "emopia_plus", "nottingham", "wikifonia",
                                                  "chord_melody_dataset", "jazzmus"])
ap.add_argument("--scan", action="store_true")
ap.add_argument("--scan_out", default=str(REPO / "logs/eval/overtracking_example_scan.json"))
ap.add_argument("--song", default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--frames", type=int, default=128)
ap.add_argument("--prime", type=int, default=32)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out", default=str(REPO / "logs/eval/overtracking_example.pdf"))
ap.add_argument("--from_bar", type=int, default=1, help="first bar drawn (1-based)")
ap.add_argument("--to_bar", type=int, default=None, help="last bar drawn (default: all --frames)")
ap.add_argument("--export", default=None, help="with --song: also write MIDI + MusicXML to this folder")
ap.add_argument("--bpm", type=float, default=None, help="tempo of the export (default: the song's, 63.38)")
ap.add_argument("--threads", type=int, default=4, help="CPU threads (keeps a running ReaLJam server responsive)")
args = ap.parse_args()
torch.set_num_threads(args.threads)

import analyze_chord_onset_timing as A  # noqa: E402

agent = A.agent_interface.Agent(compile=False, voicings_path=None)
model, tk = agent.models[args.model], agent.tokenizer_for(args.model)
model.eval()


def from_start(self, melody, chord, idx=0):
    L = self.max_len_per_part
    return melody[:L], chord[:L]


def songs():
    """As densify_probe.songs_for: test songs (4/4) with >= --frames frames, from their start."""
    out = {}
    for corpus in args.datasets:
        largs = types.SimpleNamespace(dataset_name=corpus, dataset_split="test", max_len=512, batch_size=1,
                                      frames_per_bar=16, only_4_4=True, common_vocab=True,
                                      chord_names_path=str(Path(A.REALJAM_CHECKPOINT_DIR) / "chord_names_augmented.json"))
        ds = A.build_loader(largs, agent, args.model).dataset
        ds.random_crop = types.MethodType(from_start, ds)
        for i in range(len(ds)):
            item = ds[i]
            t = item["targets"]
            c = t[1::2]
            if int(((c != tk.pad_token) & (c != tk.eos_token)).sum()) >= args.frames:
                out[f"{corpus}:{item['song_url']}"] = t[:1 + 2 * args.frames].clone()
    return out


def free_run(real, gen):
    """As densify_probe.free_run: chords sampled online against the given melody, primed with the real chords."""
    on_lo, on_hi = tk.chord_on_token_range
    shift = on_lo - tk.chord_hold_token_range[0]
    B = real.shape[0]
    seq = real[:, :1].clone()
    current = torch.full((B,), -1, dtype=torch.long)
    chords = torch.zeros((B, args.frames), dtype=torch.long)
    with torch.no_grad():
        logits, cache = model.net(seq, return_intermediates=True)
        for k in range(args.frames):
            lg = logits[:, -1].float() / args.temperature
            allowed = torch.zeros_like(lg, dtype=torch.bool)
            allowed[:, on_lo:on_hi + 1] = True
            allowed[:, tk.silence_token] = True
            rows = (current >= 0).nonzero().flatten()
            allowed[rows, current[rows] - shift] = True
            lg[~allowed] = float("-inf")
            tok = torch.multinomial(F.softmax(lg, dim=-1), 1, generator=gen).flatten()
            if k < args.prime:
                tok = real[:, 1 + 2 * k].clone()
            is_on = (tok >= on_lo) & (tok <= on_hi)
            current = torch.where(is_on, tok, torch.where(tok == tk.silence_token, torch.full_like(tok, -1), current))
            chords[:, k] = tok
            seq = torch.cat([seq, tok[:, None], real[:, 2 + 2 * k:3 + 2 * k]], dim=1)
            _, cache = model.net(seq[:, :-1], return_intermediates=True, cache=cache)
            logits, cache = model.net(seq, return_intermediates=True, cache=cache)
    return chords


def changes_per_bar(chords):
    on_lo, on_hi = tk.chord_on_token_range
    a, b = args.prime, args.frames
    return sum(1 for k in range(a, b) if on_lo <= int(chords[k]) <= on_hi) / ((b - a) / 16)


def melody_onsets_per_bar(melody):
    a, b = args.prime, args.frames
    return sum(1 for x in melody[a:b] if tk.id_to_name[int(x)].startswith("NOTE_ON_")) / ((b - a) / 16)


if args.scan:
    S = songs()
    keys = sorted(S)
    print(f"{len(keys)} songs", flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    rows = []
    for b0 in range(0, len(keys), args.batch):
        chunk = torch.stack([S[k] for k in keys[b0:b0 + args.batch]])
        ch = free_run(chunk, gen)
        for i, key in enumerate(keys[b0:b0 + args.batch]):
            rows.append({"song": key, "model": changes_per_bar(ch[i]), "real": changes_per_bar(chunk[i, 1::2]),
                         "melody_onsets": melody_onsets_per_bar(chunk[i, 2::2]),
                         "chords": [int(x) for x in ch[i]]})
        print(f"  {min(b0 + args.batch, len(keys))}/{len(keys)}", flush=True)
    rows.sort(key=lambda r: r["model"] - r["real"], reverse=True)
    print(f"\n{'song':<70}{'model':>7}{'real':>7}{'melody':>8}  (changes / onsets per bar, beats 9-32)")
    for r in rows[:15]:
        print(f"{r['song'][:70]:<70}{r['model']:>7.2f}{r['real']:>7.2f}{r['melody_onsets']:>8.2f}")
    Path(args.scan_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"args": vars(args), "rows": rows}, open(args.scan_out, "w"))
    print("wrote", args.scan_out)

if args.song:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    corpus = args.song.split(":", 1)[0]
    args.datasets = [corpus]
    S = songs()
    real = S[args.song]
    scan = json.load(open(args.scan_out)) if Path(args.scan_out).exists() else None
    hit = next((r for r in scan["rows"] if r["song"] == args.song), None) if scan else None
    if hit and scan["args"]["seed"] == args.seed:
        gen_chords = torch.tensor(hit["chords"])  # the scanned run itself
    else:
        gen_chords = free_run(real[None], torch.Generator().manual_seed(args.seed))[0]
    mel = [tk.id_to_name[int(x)] for x in real[2::2][:args.frames]]
    lanes = {args.model: [tk.id_to_name[int(x)] for x in gen_chords[:args.frames]],
             "Real chords": [tk.id_to_name[int(x)] for x in real[1::2][:args.frames]]}  # drawn bottom-up: real on top

    def notes(lane):
        out, cur = [], None
        for k, n in enumerate(lane + ["END"]):
            if n.startswith("NOTE_ON_") or not n.startswith("NOTE_"):
                if cur:
                    out.append(cur)
                cur = [k, k + 1, int(n[len("NOTE_ON_"):])] if n.startswith("NOTE_ON_") else None
            elif cur:
                cur[1] = k + 1
        return out

    def chord_spans(lane):
        out, cur = [], None
        for k, n in enumerate(lane + ["END"]):
            if n.startswith("CHORD_ON_") or not n.startswith("CHORD_"):
                if cur:
                    out.append(cur)
                cur = [k, k + 1, n[len("CHORD_ON_"):]] if n.startswith("CHORD_ON_") else None
            elif cur:
                cur[1] = k + 1
        return out

    blue, orange = "#407fb7", "#f0a33a"  # rwth-blue-75-ish, the deck's orange
    ns = notes(mel)
    lo, hi = min(n[2] for n in ns), max(n[2] for n in ns)
    x0 = 16 * (args.from_bar - 1)
    x1 = 16 * args.to_bar if args.to_bar else args.frames
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ns = [n for n in ns if n[1] > x0 and n[0] < x1]
    lo, hi = min(n[2] for n in ns), max(n[2] for n in ns)
    for s, e, p in ns:
        ax.add_patch(Rectangle((s, p - 0.4), e - s, 0.8, facecolor=orange, edgecolor="#a0601a", lw=0.5))
    y = hi + 2.5
    for li, (name, lane) in enumerate(lanes.items()):
        yy = y + li * 3
        for s, e, sym in chord_spans(lane):
            if e <= x0 or s >= x1:
                continue
            model_lane = name != "Real chords"
            ax.add_patch(Rectangle((s, yy - 1.1), e - s, 2.2, facecolor=blue if model_lane else "#c7ddf2",
                                   edgecolor="#1a3d66", lw=0.5))
            if e - s >= 2 and s >= x0:
                ax.text(s + 0.3, yy, sym, va="center", ha="left", fontsize=12,
                        color="white" if model_lane else "black", clip_on=True)
        ax.text(x0 - 1, yy, name.replace(" 7 datasets", ""), va="center", ha="right", fontsize=13)
    for f in range(0, args.frames + 1, 4):
        ax.axvline(f, color="#999" if f % 16 else "#333", lw=0.3 if f % 16 else 0.9, zorder=0)
    ax.axvspan(0, args.prime, color="#eee", zorder=-1)
    ax.text((max(x0, 0) + args.prime) / 2, lo - 2.2, "primed", ha="center", fontsize=12, color="#666")
    ax.set_xlim(x0, x1)
    ax.set_ylim(lo - 3.2, y + 3 * (len(lanes) - 1) + 1.6)
    ax.set_yticks([])
    bars = range(args.from_bar - 1, x1 // 16)
    ax.set_xticks([16 * b + 8 for b in bars], [f"bar {b + 1}" for b in bars], fontsize=12)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"{args.song}: model {changes_per_bar(gen_chords):.2f}, real {changes_per_bar(real[1::2]):.2f} changes per bar; "
          f"melody {melody_onsets_per_bar(real[2::2]):.2f} onsets per bar; wrote {args.out}")

    if args.export:
        # MIDI (melody, real chords, model chords as block chords) and MusicXML (lead sheet: melody with the real chord
        # symbols, plus a staff with the model's block chords and their symbols), for engraving in MuseScore (user,
        # 2026-12-16: "can you render it as midi and then with musescore I can put a real score")
        import pretty_midi
        from music21 import chord as m21chord, harmony, meter, note as m21note, stream, tempo as m21tempo
        from note_seq.chord_symbols_lib import chord_symbol_pitches, chord_symbol_root

        bpm = 63.38  # POP909 605's annotated tempo; override with --bpm
        bpm = args.bpm or bpm
        sec = 60.0 / bpm / 4  # one frame = a 16th note
        out_dir = Path(args.export)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = args.song.split("#")[-1]

        def voicing(sym):
            root = chord_symbol_root(sym)
            pcs = chord_symbol_pitches(sym)
            return [48 + root] + sorted(60 + (pc - root) % 12 + root % 12 - (12 if 60 + (pc - root) % 12 + root % 12 > 76 else 0)
                                        for pc in pcs if pc != root)

        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        mel_inst = pretty_midi.Instrument(0, name="Melody (POP909 605, real)")
        for s, e, p in ns:
            mel_inst.notes.append(pretty_midi.Note(90, p, s * sec, e * sec))
        pm.instruments.append(mel_inst)
        for name, lane in reversed(list(lanes.items())):
            inst = pretty_midi.Instrument(0, name=name)
            for s, e, sym in chord_spans(lane):
                if sym:
                    for p in voicing(sym):
                        inst.notes.append(pretty_midi.Note(70, p, s * sec, e * sec))
            pm.instruments.append(inst)
        pm.write(str(out_dir / f"overtracking_pop909_{stem}.mid"))

        def m21sym(sym):  # note_seq / vocabulary spelling -> music21 (flat = "-")
            return sym[0] + sym[1:].replace("b", "-", 1) if len(sym) > 1 and sym[1] == "b" else sym

        def part_from(events, name, symbols):
            part = stream.Part()
            part.partName = name
            part.append(meter.TimeSignature("4/4"))
            part.append(m21tempo.MetronomeMark(number=round(bpm)))
            t = 0
            for s, e, content in events:
                if s > t:
                    part.append(m21note.Rest(quarterLength=(s - t) / 4))
                part.append(content(e - s))
                t = e
            if t < args.frames:
                part.append(m21note.Rest(quarterLength=(args.frames - t) / 4))
            for s, sym in symbols:
                try:
                    cs = harmony.ChordSymbol(m21sym(sym))
                    cs.writeAsChord = False
                    part.insert(s / 4, cs)
                except Exception:  # noqa: BLE001
                    from music21 import expressions
                    part.insert(s / 4, expressions.TextExpression(sym))
            return part.makeMeasures()

        real_spans = chord_spans(lanes["Real chords"])
        model_spans = chord_spans(lanes[args.model])
        melody_part = part_from([(s, e, lambda d, p=p: m21note.Note(p, quarterLength=d / 4)) for s, e, p in ns],
                                "Melody (real chords)", [(s, sym) for s, e, sym in real_spans if sym])
        model_part = part_from([(s, e, lambda d, sym=sym: m21chord.Chord(voicing(sym), quarterLength=d / 4))
                                for s, e, sym in model_spans if sym],
                               args.model, [(s, sym) for s, e, sym in model_spans if sym])
        score = stream.Score([melody_part, model_part])
        score.write("musicxml", fp=str(out_dir / f"overtracking_pop909_{stem}.musicxml"))
        print("wrote", out_dir / f"overtracking_pop909_{stem}.mid", "and .musicxml")
