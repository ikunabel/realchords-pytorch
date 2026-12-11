"""VoicingFitIndex (realchords/realjam/voicing_fit.py) against a brute-force
version of the completion's rule (play_from_midi_input.js, completionVoicing).

Run: python -m pytest tests/test_voicing_fit.py
"""
import random

from realchords.realjam.voicing_fit import VoicingFitIndex, completion_added, register_ok


def brute_fit(voicings, keys, held, ceiling):
    total = sum(v["count"] for v in voicings if v["count"] > 0)
    if not total:
        return 0.0
    good = sum(v["count"] for v in voicings
               if v["count"] > 0 and completion_added(v["pitches"], keys, held, ceiling) is not None)
    return good / total


LOOKUP = {
    "C": [{"pitches": [48, 55, 64], "count": 100},      # C3 G3 E4
          {"pitches": [52, 60, 67], "count": 50},       # E3 C4 G4
          {"pitches": [60, 64, 67], "count": 400},      # close triad: span < octave, never playable
          {"pitches": [36, 43, 52, 60], "count": 30},   # C2 G2 E3 C4
          {"pitches": [36, 40, 43, 48], "count": 999}], # muddy below C3, never playable
    "C/E": [{"pitches": [40, 52, 60, 67], "count": 20},  # E2 E3 C4 G4
            {"pitches": [52, 60, 67], "count": 80}],
    "Am": [{"pitches": [45, 52, 60, 64], "count": 60}],
    "G/B": [],  # a slash chord without voicings: falls back to G
    "G": [{"pitches": [43, 50, 59, 67], "count": 10}],
    "F": [],
}
SYMBOLS = ["C", "C/E", "Am", "G/B", "G", "F", "Dm"]  # Dm: not in the lookup at all


def test_examples():
    index = VoicingFitIndex(SYMBOLS, LOOKUP)
    # E3 C4 held, melody high: C has 50 + 30 of 1579, C/E 20 + 80 of 100
    fit = dict(zip(SYMBOLS, index.fit([52, 60], [52, 60], None)))
    assert abs(fit["C"] - 80 / 1579) < 1e-6
    assert fit["C/E"] == 1.0
    assert abs(fit["Am"] - 1.0) < 1e-6
    assert fit["F"] == 0.0 and fit["Dm"] == 0.0
    # a ceiling at B3 rules out C/E's G4 voicings and C's G4 one
    fit = dict(zip(SYMBOLS, index.fit([52, 60], [52, 60], 59)))
    assert fit["C/E"] == 0.0 and abs(fit["C"] - 30 / 1579) < 1e-6
    # an added note may not lie on another held key (G4 held as melody)
    fit = dict(zip(SYMBOLS, index.fit([52, 60], [52, 60, 67], None)))
    assert abs(fit["C"] - 30 / 1579) < 1e-6
    # slash fallback: G/B uses G's voicings
    fit = dict(zip(SYMBOLS, index.fit([43], [43], None)))
    assert fit["G/B"] == fit["G"] == 1.0


def test_random_against_brute_force():
    rng = random.Random(0)
    lookup = {}
    symbols = [f"X{i}" for i in range(40)]
    for s in symbols:
        lookup[s] = [{"pitches": sorted(rng.sample(range(30, 90), rng.randint(3, 6))),
                      "count": rng.choice([0, 1, 5, 50, 300])} for _ in range(rng.randint(0, 25))]
    index = VoicingFitIndex(symbols, lookup)
    for _ in range(200):
        keys = sorted(rng.sample(range(36, 80), rng.randint(1, 3)))
        held = sorted(set(keys) | set(rng.sample(range(36, 90), rng.randint(0, 2))))
        ceiling = rng.choice([None, 60, 67, 72])
        got = index.fit(keys, held, ceiling)
        for s, g in zip(symbols, got):
            assert abs(g - brute_fit(lookup[s], keys, held, ceiling)) < 1e-6, (s, keys, held, ceiling)


def test_register_rules_judge_only_added_notes():
    # 2026-11-23: a performer playing close low intervals got no completion
    muddy = [36, 40, 43, 48]                    # C2 E2 G2 C3
    assert not register_ok(muddy)               # the agent may not add it ...
    assert register_ok(muddy, [36, 40, 43, 48])  # ... but the performer may play it
    assert not register_ok(muddy, [36, 40, 43])  # the agent's C3 is too close above G2
    assert register_ok([60, 64, 67], [60, 64, 67])  # a close triad the performer plays, nothing added
    assert not register_ok([60, 64, 67], [60, 64])  # the agent would complete it to a close triad
    assert register_ok([33, 45, 52, 60], [33])  # below C2 only if the performer plays it
    assert not register_ok([33, 45, 52, 60], [45])


def test_index_lets_performer_play_low_close_intervals():
    idx = VoicingFitIndex(SYMBOLS, LOOKUP)
    fit = idx.fit([36, 40, 43, 48], [36, 40, 43, 48], None)
    assert fit[SYMBOLS.index("C")] > 0
    assert abs(fit[SYMBOLS.index("C")] - brute_fit(LOOKUP["C"], [36, 40, 43, 48], [36, 40, 43, 48], None)) < 1e-6


def test_low_keys_complete_by_pitch_class():
    # 2026-11-23: C2 E2 is completed by an ordinary C voicing, played from C3 up
    assert completion_added([48, 55, 64], [36, 40], [36, 40], None) == [48, 55, 64]
    assert completion_added([52, 60, 67], [36, 40], [36, 40], None) is None   # bass E, not C
    assert completion_added([45, 52, 60, 64], [36, 40], [36, 40], None) is None  # Am voicing: bass A, not C
    assert completion_added([36, 43, 52, 60], [36, 40], [36, 40], None) == [52, 60]  # G2 below the floor dropped
    assert completion_added([48, 55, 64], [36, 40], [36, 40], 60) is None  # E4 above the ceiling
    assert completion_added([48, 55, 64], [36, 40, 55], [36, 40, 55], None) == [48, 64]  # G3 is a key
    idx = VoicingFitIndex(SYMBOLS, LOOKUP)
    fit = idx.fit([36, 40], [36, 40], None)
    for i, symbol in enumerate(SYMBOLS):
        voicings = LOOKUP.get(symbol) or LOOKUP.get(symbol.split("/")[0]) or []
        assert abs(fit[i] - brute_fit(voicings, [36, 40], [36, 40], None)) < 1e-6, symbol
    assert fit[SYMBOLS.index("C")] > 0


def test_index_matches_brute_force_with_low_keys():
    rng = random.Random(1)
    idx = VoicingFitIndex(SYMBOLS, LOOKUP)
    for _ in range(300):
        keys = sorted(rng.sample(range(30, 80), rng.randint(1, 3)))
        held = sorted(set(keys) | set(rng.sample(range(30, 90), rng.randint(0, 2))))
        ceiling = rng.choice([None, 60, 70, 80])
        fit = idx.fit(keys, held, ceiling)
        for i, symbol in enumerate(SYMBOLS):
            voicings = LOOKUP.get(symbol) or LOOKUP.get(symbol.split("/")[0]) or []
            assert abs(fit[i] - brute_fit(voicings, keys, held, ceiling)) < 1e-6, (symbol, keys, held, ceiling)


def test_gap_at_most_a_tenth():
    # 2026-12-10: F2 under F4 Ab4 Db5, and E3 under A5 C#6 F#6, left empty octaves; in the
    # sounding chord no two adjacent notes more than a major tenth (16) apart unless both are keys
    assert completion_added([53, 56, 61], [41], [41], None) == [53, 56, 61]    # F3: an octave
    assert completion_added([56, 61, 65], [41], [41], None) is None            # bass Ab, not F
    assert completion_added([57, 60, 65], [41], [41], None) is None            # Am-ish: bass A
    assert completion_added([65, 68, 73], [41], [41], None) is None            # F4: two octaves
    assert completion_added([41, 57, 60], [41], [41], None) == [57, 60]        # A3 = +16: allowed
    assert completion_added([41, 58, 61], [41], [41], None) is None            # Bb3 = +17: one too far
    assert completion_added([41, 60, 65], [41], [41], None) is None            # C4 = +19: too far
    # keys from C3 up: the voicing sounds as stored
    assert completion_added([52, 81, 85, 90], [52], [52], None) is None        # E3 ... A5: 29
    assert completion_added([52, 57, 61, 66], [52], [52], None) == [57, 61, 66]
    assert completion_added([48, 52, 55, 72], [48, 72], [48, 72], None) is None   # G3 -> C5 (17), G3 is the agent's
    assert completion_added([48, 72, 76, 79], [48, 72], [48, 72], None) == [76, 79]  # C3 -> C5: both keys, exempt
    assert completion_added([48, 52, 55, 60, 76], [48], [48], None) == [52, 55, 60, 76]  # C4 -> E5 = 16: allowed
    assert completion_added([48, 52, 55, 60, 77], [48], [48], None) is None    # C4 -> F5 = 17
    idx = VoicingFitIndex(SYMBOLS, LOOKUP)
    for keys in ([41], [36, 40], [38, 45], [52], [48, 72], [41, 50], [36, 60]):
        fit = idx.fit(keys, keys, None)
        for i, symbol in enumerate(SYMBOLS):
            voicings = LOOKUP.get(symbol) or LOOKUP.get(symbol.split("/")[0]) or []
            assert abs(fit[i] - brute_fit(voicings, keys, keys, None)) < 1e-6, (symbol, keys)
