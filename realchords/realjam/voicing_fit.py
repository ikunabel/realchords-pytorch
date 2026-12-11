"""How well the performer's keys fit each chord's stored voicings (complete mode).

For ReaLJam's complete mode (2026-11-18). The performer holds some keys; the
agent completes the chord with a stored voicing that contains those keys at
their exact pitches. For every chord of the model's vocabulary this module
gives the voicing likelihood

    fit(chord) = (count of the chord's playable stored voicings that contain
                  the keys at their pitches) / (count of all its stored voicings)

where "playable" is the completion's own rule (play_from_midi_input.js,
completionVoicing + voicingRegisterOk): the voicing meets the register rules,
and the notes it adds lie on no other held key and not above the melody
ceiling. The page draws the chord from p_model^(1/T) * fit, so the shape of
the hand (bass note, spacing, register) counts, and a chord is only chosen if
the agent can complete it (journal/reference/INTERACTION_MODES.md, "using the
keys in the chord choice", rule C2).

Voicings are indexed once as 128-bit pitch masks (two uint64 halves), so one
request is a few vectorised numpy operations over all stored voicings.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

# The register rules -- must match play_from_midi_input.js (voicingRegisterOk)
VOICING_LOWEST = 36           # C2: nothing lower
VOICING_MIN_SPAN = 12         # lowest to highest at least an octave
VOICING_LOW_REGISTER = 48     # below C3 ...
VOICING_LOW_MIN_INTERVAL = 7  # ... adjacent notes at least a fifth apart
# In the chord that sounds (the performer's keys and the agent's notes), two
# adjacent notes at most a major tenth apart, unless both are the performer's
# (2026-12-10, user: F2 under F4 Ab4 Db5, and E3 under A5 C#6 F#6, left
# empty octaves)
VOICING_MAX_GAP = 16


def register_exempt_notes(pitches: Sequence[int]) -> List[int]:
    """The notes that must all be the performer's own keys for this voicing to be
    allowed, or [] if it meets the register rules as it is.

    The rules judge only what the agent adds (2026-11-23: a performer playing
    close intervals below C3 got no completion at all, since every stored
    voicing containing their keys broke the rule): a note below C2, and both
    notes of a pair closer than a fifth below C3, are fine if the performer
    plays them; a voicing narrower than an octave is fine if it adds nothing.
    """
    p = sorted(set(pitches))
    need = {x for x in p if x < VOICING_LOWEST}
    for a, b in zip(p, p[1:]):
        if a < VOICING_LOW_REGISTER and b - a < VOICING_LOW_MIN_INTERVAL:
            need |= {a, b}
    if p and p[-1] - p[0] < VOICING_MIN_SPAN:
        need |= set(p)
    return sorted(need)


def register_ok(pitches: Sequence[int], keys: Sequence[int] = ()) -> bool:
    """The register rules on one voicing (as voicingRegisterOk), with the
    performer's `keys` exempt (register_exempt_notes)."""
    return set(register_exempt_notes(pitches)) <= set(keys)


def completion_added(pitches: Sequence[int], keys: Sequence[int], held: Sequence[int],
                     ceiling: Optional[int]) -> Optional[List[int]]:
    """The notes the agent adds to the performer's `keys` from a stored voicing,
    or None if the voicing can't complete them (as completionAdded in
    play_from_midi_input.js; the fit index below is its vectorised form).

    Keys from C3 up must be in the voicing at their pitches. Keys below C3
    (2026-11-23) only by pitch class: the performer plays the bass part, the
    voicing's lowest note must be the lowest key's pitch class, and the agent
    adds only the voicing's notes at least a fifth above the highest low key
    and from C3 up (so C2 E2 can be completed by any C voicing, played higher,
    instead of only by the rare stored voicings with C2 and E2). Added notes may
    not lie on another held key or above `ceiling`, and in the chord that sounds
    (keys and added notes) no two adjacent notes are more than a major tenth
    apart unless both are keys (gap_ok).
    """
    keys, held = list(keys), set(held)
    low = [k for k in keys if k < VOICING_LOW_REGISTER]
    if not low:
        if not set(keys) <= set(pitches) or not register_ok(pitches, keys):
            return None
        added = [p for p in pitches if p not in keys]
    else:
        pcs = {p % 12 for p in pitches}
        if min(pitches) % 12 != min(low) % 12 or not {k % 12 for k in low} <= pcs:
            return None
        if not {k for k in keys if k >= VOICING_LOW_REGISTER} <= set(pitches):
            return None
        floor = low_key_floor(low)
        added = [p for p in pitches if p >= floor and p not in keys]
        if not added:
            return None
    if any(p in held or (ceiling is not None and p > ceiling) for p in added):
        return None
    if not gap_ok(keys, added):
        return None
    return sorted(added)


def gap_ok(keys: Sequence[int], added: Sequence[int]) -> bool:
    """No two adjacent notes of the sounding chord (keys and added notes) more
    than VOICING_MAX_GAP apart, unless both are the performer's keys."""
    own = set(keys)
    notes = sorted(own | set(added))
    return all(b - a <= VOICING_MAX_GAP or (a in own and b in own) for a, b in zip(notes, notes[1:]))


def low_key_floor(low_keys: Sequence[int]) -> int:
    """With keys below C3: the lowest note the agent may add (C3, and at least a
    fifth above the highest low key)."""
    return max(VOICING_LOW_REGISTER, max(low_keys) + VOICING_LOW_MIN_INTERVAL)


def _mask(pitches: Sequence[int]) -> tuple:
    lo = hi = 0
    for p in pitches:
        if 0 <= p < 64:
            lo |= 1 << p
        elif 64 <= p < 128:
            hi |= 1 << (p - 64)
    return lo, hi


class VoicingFitIndex:
    """All stored voicings of every vocabulary chord, as pitch masks."""

    def __init__(self, symbols: List[str], lookup: Dict[str, List[Dict]]):
        """
        Args:
          symbols: the vocabulary's chord symbols, in the order fit() answers in
            (Agent.chord_vocab_entries)
          lookup: chord symbol -> [{pitches, count, ...}] (the voicing lookup).
            A slash chord without voicings uses its base chord's, as the page
            does (completionVoicing).
        """
        chord, count, lo, hi, need_lo, need_hi, pcm, low_pc, rows = [], [], [], [], [], [], [], [], []
        total = np.zeros(len(symbols))
        for i, symbol in enumerate(symbols):
            voicings = lookup.get(symbol) or []
            if not voicings and "/" in symbol:
                voicings = lookup.get(symbol.split("/")[0]) or []
            for v in voicings:
                if not v.get("count") or v.get("count") <= 0:
                    continue  # as loadVoicingCandidates
                m = _mask(v["pitches"])
                chord.append(i)
                count.append(v["count"])
                lo.append(m[0])
                hi.append(m[1])
                n = _mask(register_exempt_notes(v["pitches"]))
                need_lo.append(n[0])
                need_hi.append(n[1])
                pcm.append(sum(1 << pc for pc in {p % 12 for p in v["pitches"]}))
                low_pc.append(min(v["pitches"]) % 12)
                rows.append(sorted(set(v["pitches"])))
                total[i] += v["count"]
        self.n = len(symbols)
        self.chord = np.array(chord, dtype=np.int64)
        self.count = np.array(count, dtype=np.float64)
        self.lo = np.array(lo, dtype=np.uint64)
        self.hi = np.array(hi, dtype=np.uint64)
        self.need_lo = np.array(need_lo, dtype=np.uint64)  # notes that must be keys (register rules)
        self.need_hi = np.array(need_hi, dtype=np.uint64)
        self.pcm = np.array(pcm, dtype=np.int64)  # pitch classes (12 bits)
        self.low_pc = np.array(low_pc, dtype=np.int64)  # pitch class of the lowest note
        self.total = total
        # Each voicing's notes, sorted, padded with -1 (the gap rule, gap_ok)
        width = max((len(r) for r in rows), default=1)
        self.pitches = np.full((len(rows), width), -1, dtype=np.int16)
        for j, r in enumerate(rows):
            self.pitches[j, :len(r)] = r

    def fit(self, keys: Sequence[int], held: Sequence[int], ceiling: Optional[int]) -> List[float]:
        """fit(chord) for every vocabulary chord, in the symbols' order.

        Args:
          keys: the performer's chord keys (the chord body: without a top note
            read as melody); from C3 up the voicing must contain them at their
            pitches, below C3 by pitch class (completion_added)
          held: every key held now; the voicing's other notes may not be on them
          ceiling: the highest pitch an added note may have (None: no limit)
        """
        keys = list(keys)
        forbid = set(held) - set(keys)
        if ceiling is not None:
            forbid |= {p for p in range(int(ceiling) + 1, 128)}
        forbid_lo, forbid_hi = (np.uint64(x) for x in _mask(forbid - set(keys)))
        key_lo, key_hi = (np.uint64(x) for x in _mask(keys))
        low = [k for k in keys if k < VOICING_LOW_REGISTER]
        if not low:
            register = ((self.need_lo & key_lo) == self.need_lo) & ((self.need_hi & key_hi) == self.need_hi)
            playable = (register
                        & ((self.lo & key_lo) == key_lo) & ((self.hi & key_hi) == key_hi)
                        & ((self.lo & forbid_lo) == 0) & ((self.hi & forbid_hi) == 0))
        else:  # keys below C3 by pitch class; the agent adds from low_key_floor up (completion_added)
            high_lo, high_hi = (np.uint64(x) for x in _mask([k for k in keys if k >= VOICING_LOW_REGISTER]))
            low_pcs = sum(1 << pc for pc in {k % 12 for k in low})
            ge_lo, ge_hi = (np.uint64(x) for x in _mask(range(low_key_floor(low), 128)))
            add_lo = self.lo & ge_lo & ~key_lo
            add_hi = self.hi & ge_hi & ~key_hi
            playable = ((self.low_pc == min(low) % 12) & ((self.pcm & low_pcs) == low_pcs)
                        & ((self.lo & high_lo) == high_lo) & ((self.hi & high_hi) == high_hi)
                        & ((add_lo | add_hi) != 0)
                        & ((add_lo & forbid_lo) == 0) & ((add_hi & forbid_hi) == 0))
        rows = np.flatnonzero(playable)  # the gap rule only where everything else passed
        playable[rows] = self._gaps_ok(self.pitches[rows], keys, low)
        weight = np.bincount(self.chord, weights=self.count * playable, minlength=self.n)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(self.total > 0, weight / self.total, 0.0)
        return [round(float(x), 6) for x in share]

    @staticmethod
    def _gaps_ok(P: np.ndarray, keys: List[int], low: List[int]) -> np.ndarray:
        """gap_ok for the voicings in P (sorted notes, padded with -1), given the keys (vectorised).

        Without low keys the sounding chord is the voicing itself (it contains
        the keys). With low keys it is the keys plus the voicing's notes from
        low_key_floor up, a tail of its sorted notes: the gaps to check are the
        tail's own and the one from the highest key below the tail to its
        first note. Gaps between two keys are exempt.
        """
        valid = P >= 0
        is_key = np.isin(P, keys) & valid
        floor = low_key_floor(low) if low else -1
        tail = valid & (P >= floor)
        wide = (P[:, 1:] - P[:, :-1]) > VOICING_MAX_GAP
        bad = (tail[:, :-1] & tail[:, 1:] & wide & ~(is_key[:, :-1] & is_key[:, 1:])).any(axis=1)
        if low:
            below_top = max([k for k in keys if k < floor])
            first = np.minimum((valid & ~tail).sum(axis=1), P.shape[1] - 1)[:, None]
            f = np.take_along_axis(P, first, axis=1)[:, 0]
            f_tail = np.take_along_axis(tail, first, axis=1)[:, 0]
            f_key = np.take_along_axis(is_key, first, axis=1)[:, 0]
            bad |= f_tail & ~f_key & ((f - below_top) > VOICING_MAX_GAP)
        return ~bad
