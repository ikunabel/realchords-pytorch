"""A ReaLJam session log as a MIDI file: what the participant and the agent played (2026-12-11).

Tracks: "Participant" (the keys pressed, `part: 'performer'`, with their velocities, and the pedals CC 64 / 66 / 67
from `pedalLog`), "Agent" (`part: 'chord'`, the agent's notes as sent to the Disklavier or the browser synth) and,
only if present, "Robot melody" (`part: 'melody'`, song playback). Times are when each note *sounded*, in seconds
from the session start, not quantised: the log's `frame` (fractional, at the session's constant tempo) times the
16th's length. Not its `t`: for the agent's notes on the Disklavier `t` is when they were sent, "Send early"
(default 100 ms) before they sound, so a file from `t` had the agent 100 ms ahead of the participant (2026-12-11);
for the participant's keys both agree to 1 ms. Without a tempo or frame, `t`. The tempo (settings string, e.g.
"bpm80") and 4/4 also set the bar lines a DAW shows. The USB foot pedal (`cc: 'foot'`) is a trigger, not a sound,
so it stays in the JSON only.

Notes are paired on/off per part and pitch, first in first out. A note without an off (a log from before
2026-12-11, or an autosave of a crashed session) ends at the last event of the log.

    python -m realchords.realjam.session_midi <log> [<log> ...]   # writes <log>.mid next to each
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict, deque
from typing import Dict

import pretty_midi

TRACKS = (("performer", "Participant"), ("chord", "Agent"), ("melody", "Robot melody"))
PEDAL_CCS = (64, 66, 67)
DEFAULT_BPM = 120.0


def session_bpm(session: Dict) -> float:
    m = re.search(r"_bpm(\d+(?:\.\d+)?)", str(session.get("description") or ""))
    return float(m.group(1)) if m else DEFAULT_BPM


def _bpm_in(session: Dict):
    m = re.search(r"_bpm(\d+(?:\.\d+)?)", str(session.get("description") or ""))
    return float(m.group(1)) if m else None


def session_to_midi(session: Dict) -> pretty_midi.PrettyMIDI:
    notes = session.get("playedNotes") or []
    pedals = [p for p in (session.get("pedalLog") or []) if p.get("cc") in PEDAL_CCS]
    bpm = _bpm_in(session)
    frame_s = 60.0 / bpm / 4 if bpm else None

    def when(e: Dict) -> float:
        """When the event sounded (s): its frame at the session tempo, else its t"""
        if frame_s is not None and isinstance(e.get("frame"), (int, float)):
            return max(0.0, e["frame"] * frame_s)
        return max(0.0, float(e["t"]))

    end = max([when(n) for n in notes] + [when(p) for p in pedals], default=0.0)
    pm = pretty_midi.PrettyMIDI(initial_tempo=session_bpm(session))
    pm.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0.0))
    for part, name in TRACKS:
        events = [n for n in notes if n.get("part") == part]
        if not events and part == "melody":
            continue
        inst = pretty_midi.Instrument(program=0, name=name)
        open_notes = defaultdict(deque)  # pitch -> (start, velocity)
        for n in sorted(events, key=when):
            t = when(n)
            if n.get("on"):
                vel = int(n.get("velocity") or 64)
                open_notes[n["pitch"]].append((t, min(127, max(1, vel))))
            elif open_notes[n["pitch"]]:
                start, vel = open_notes[n["pitch"]].popleft()
                inst.notes.append(pretty_midi.Note(vel, int(n["pitch"]), start, max(t, start + 0.001)))
        for pitch, starts in open_notes.items():
            for start, vel in starts:
                inst.notes.append(pretty_midi.Note(vel, int(pitch), start, max(end, start + 0.001)))
        if part == "performer":
            for p in sorted(pedals, key=when):
                inst.control_changes.append(pretty_midi.ControlChange(int(p["cc"]), int(p["value"]), when(p)))
        inst.notes.sort(key=lambda x: (x.start, x.pitch))
        pm.instruments.append(inst)
    return pm


def write_session_midi(session: Dict, path: str) -> str:
    session_to_midi(session).write(path)
    return path


def main(argv) -> None:
    for log in argv:
        with open(log, encoding="utf-8") as f:
            session = json.load(f)
        print("wrote", write_session_midi(session, log + ".mid"))


if __name__ == "__main__":
    main(sys.argv[1:])
