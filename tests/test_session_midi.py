"""realchords/realjam/session_midi.py: a ReaLJam session log as a MIDI file (2026-12-11)."""
import pretty_midi

from realchords.realjam.session_midi import session_to_midi


def _session():
    return {
        "description": "sictrue_bpm80_mettrue_timingcomplete_GAPT",
        "playedNotes": [
            {"t": 0.5, "pitch": 60, "on": True, "velocity": 70, "part": "performer"},
            {"t": 0.5, "pitch": 48, "on": True, "velocity": 40, "part": "chord", "out": "midi"},
            {"t": 1.0, "pitch": 60, "on": False, "velocity": 0, "part": "performer"},
            {"t": 1.2, "pitch": 60, "on": True, "velocity": 50, "part": "performer"},   # same key again
            {"t": 1.5, "pitch": 60, "on": False, "velocity": 0, "part": "performer"},
            {"t": 2.0, "pitch": 48, "on": False, "velocity": 0, "part": "chord", "out": "midi", "atStop": True},
            {"t": 1.8, "pitch": 64, "on": True, "velocity": 30, "part": "performer"},   # never released
        ],
        "pedalLog": [{"t": 0.4, "cc": 64, "value": 127}, {"t": 0.6, "cc": "foot", "value": 127},
                     {"t": 1.9, "cc": 64, "value": 0}],
    }


def test_tracks_notes_and_pedals(tmp_path):
    path = tmp_path / "s.mid"
    session_to_midi(_session()).write(str(path))
    pm = pretty_midi.PrettyMIDI(str(path))
    tracks = {i.name: i for i in pm.instruments}
    assert set(tracks) == {"Participant", "Agent"}          # no robot melody track without one
    part = sorted((n.pitch, round(n.start, 2), round(n.end, 2), n.velocity) for n in tracks["Participant"].notes)
    assert part == [(60, 0.5, 1.0, 70), (60, 1.2, 1.5, 50), (64, 1.8, 2.0, 30)]  # unreleased: to the log's end
    agent = [(n.pitch, round(n.start, 2), round(n.end, 2), n.velocity) for n in tracks["Agent"].notes]
    assert agent == [(48, 0.5, 2.0, 40)]
    ccs = [(c.number, c.value) for c in tracks["Participant"].control_changes]
    assert ccs == [(64, 127), (64, 0)]                       # the foot pedal is not a MIDI pedal
    assert abs(pm.get_tempo_changes()[1][0] - 80.0) < 1e-6


def test_agent_notes_at_their_sounding_time(tmp_path):
    # 80 BPM: a 16th = 0.1875 s. On the Disklavier the agent's note is sent 100 ms early (t) but sounds at its
    # frame; the participant's key sounds when pressed (t = frame time)
    frame_s = 60 / 80 / 4
    session = {"description": "sictrue_bpm80_GAPT", "pedalLog": [], "playedNotes": [
        {"t": 0.4, "frame": 0.5 / frame_s, "pitch": 48, "on": True, "velocity": 40, "part": "chord", "out": "midi"},
        {"t": 0.9, "frame": 1.0 / frame_s, "pitch": 48, "on": False, "velocity": 0, "part": "chord", "out": "midi"},
        {"t": 0.5, "frame": 0.5 / frame_s, "pitch": 60, "on": True, "velocity": 70, "part": "performer"},
        {"t": 1.0, "frame": 1.0 / frame_s, "pitch": 60, "on": False, "velocity": 0, "part": "performer"},
    ]}
    path = tmp_path / "s.mid"
    session_to_midi(session).write(str(path))
    tracks = {i.name: i for i in pretty_midi.PrettyMIDI(str(path)).instruments}
    (a,), (p,) = tracks["Agent"].notes, tracks["Participant"].notes
    tick = 60 / 80 / 220  # pretty_midi's resolution: 220 ticks per beat
    assert abs(a.start - 0.5) <= tick and abs(a.end - 1.0) <= tick   # not 0.4: sounding, not sending
    assert abs(a.start - p.start) <= tick
