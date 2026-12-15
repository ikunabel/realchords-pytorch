"""Serves frontend and model endpoints for genjam interface.

@Author Alex Scarlatos, Tia-Jane Fowler, Yusong Wu
"""

import base64
import json
import time
import os
import re
import flask

from realchords.constants import FRAME_PER_BEAT
import argparse

from realchords.realjam import agent_interface
from realchords.realjam import song_catalogue

DEFAULT_PORT = 8080

base_dir = os.path.dirname(os.path.abspath(__file__))
frontend_dir = os.path.join(base_dir, "frontend")

app = flask.Flask(__name__, static_url_path="", static_folder=frontend_dir)
# Session logs: logs/realjam in the realchords-pytorch checkout this file is in,
# whichever directory the server runs from. If it runs from an installed copy
# (site-packages, no checkout around it), logs/realjam under the directory it
# was started from instead -- never inside site-packages (2026-12-11).
# --log_dir overrides both; the path is printed at start-up.
def _default_session_log_dir() -> str:
    repo = os.path.dirname(os.path.dirname(base_dir))
    if os.path.exists(os.path.join(repo, "setup.py")) or os.path.isdir(os.path.join(repo, ".git")):
        return os.path.join(repo, "logs", "realjam")
    return os.path.join(os.getcwd(), "logs", "realjam")


SESSION_LOG_DIR = _default_session_log_dir()

agent: agent_interface.Agent = None

# Flat song list and (dataset, split, id) -> cache record lookup for the
# "robot melody" playback feature. Built once at startup (see main())
# -- read-only afterward, so safe to share across requests.
song_catalogue_index: list = []
song_record_index: dict = {}


@app.get("/")
def index() -> str:
    """Get index page."""
    return flask.send_file(os.path.join(frontend_dir, "index.html"))


@app.get("/models")
def get_models() -> str:
    """Get available model names."""
    assert agent is not None
    return json.dumps(agent.get_models())


@app.get("/bass_models")
def get_bass_models() -> str:
    """Bass (melody-lane) models, for playing against a song's ground-truth
    chords."""
    assert agent is not None
    return json.dumps(agent.get_bass_models())


_song_chord_frames_cache: dict = {}


@app.post("/bass")
def generate_bass() -> str:
    """Next bass frames for a song played with its ground-truth chords.

    Payload: model, dataset, split, id (the song), loopFrames (the song's
    loop length in frames, as the page plays it), frame (first frame to
    generate, counted from the song's start, looping), frames (how many),
    temperature, bassTokens (generated so far). Returns the new tokens and,
    per frame, {pitch, on}: the sounding bass pitch (null for a rest) and
    whether it starts there.
    """
    assert agent is not None
    payload = flask.request.get_json()
    key = (payload["dataset"], payload["split"], str(payload["id"]))
    record = song_record_index.get(key)
    if record is None:
        flask.abort(404, description="Song not found")
    # The page's loop length, so the chords the model hears loop exactly like
    # the ones that sound
    num_frames = int(payload["loopFrames"])
    # The song's chords in the bass model's own vocabulary
    tokenizer = agent.tokenizer_for(payload["model"])
    cache_key = key + (num_frames, tokenizer.num_tokens)
    if cache_key not in _song_chord_frames_cache:
        _song_chord_frames_cache[cache_key] = agent.song_chord_frames(
            record["annotations"].get("harmony", []), num_frames, tokenizer)
    tokens = agent.generate_bass(
        payload["model"],
        _song_chord_frames_cache[cache_key],
        payload.get("bassTokens", []),
        int(payload["frame"]),
        int(payload["frames"]),
        float(payload.get("temperature", 1.0)),
    )
    return json.dumps({
        "tokens": tokens,
        "frames": [agent.bass_token_info(t) for t in tokens],
    })


@app.get("/songs")
def get_songs() -> str:
    """Get the song list for the robot-melody feature's fuzzy search."""
    return json.dumps(song_catalogue_index)


@app.get("/songs/<dataset>/<split>/<song_id>/melody")
def get_song_melody(dataset: str, split: str, song_id: str) -> str:
    """Get a specific song's ground-truth melody notes for robot playback."""
    record = song_record_index.get((dataset, split, song_id))
    if record is None:
        flask.abort(404, description="Song not found")
    # num_beats sets the loop period: a melody that rests through its last
    # beats would otherwise be looped from its final note and drift off the
    # bar grid on every repetition.
    return json.dumps({
        "melody": song_catalogue.extract_melody_notes(record),
        "num_beats": record["annotations"].get("num_beats"),
    })


@app.get("/songs/<dataset>/<split>/<song_id>/reference")
def get_song_reference(dataset: str, split: str, song_id: str) -> str:
    """Get a song's ground-truth melody *and* its ground-truth chords.

    For A/B listening: play the original accompaniment the model was trained
    to reproduce, with no generation involved, against what the model does
    with the same melody.

    The chords are voiced through the same rule the live system would use
    (custom voicings when `?custom=1`, otherwise the fixed-octave fallback),
    and `prev_voicing` is threaded across the progression exactly as in live
    playback -- so the comparison isolates *which chords* were chosen rather
    than how they happen to be voiced.
    """
    assert agent is not None
    record = song_record_index.get((dataset, split, song_id))
    if record is None:
        flask.abort(404, description="Song not found")

    use_custom = flask.request.args.get("custom") == "1"
    # A walking bass line plays with these chords (the song's own, or the
    # bass model's): voice them from the lookup, above the line
    bass_line = flask.request.args.get("bassline") == "1"
    selector = agent.voicing_selector if use_custom else None
    melody = song_catalogue.extract_melody_notes(record)

    def melody_ceiling(onset: float, offset: float):
        """Lowest melody note sounding at any point during a chord.

        The live path re-voices every frame, so it can track the melody with
        a point sample of whatever is sounding now. A reference chord is
        voiced once and held for its whole duration, so it has to clear the
        lowest note the melody reaches anywhere in that span -- sampling only
        at the onset leaves the chord colliding with the tune as it rises.
        Returns None where the melody rests throughout (e.g. intro chords
        before the tune enters), leaving the voicing unconstrained.
        """
        sounding = [
            note["pitch"] for note in melody
            if note["onset"] < offset and note["offset"] > onset
        ]
        return min(sounding) if sounding else None

    chords = []
    prev_voicing = None
    for chord in song_catalogue.extract_reference_chords(record):
        pitches = chord.get("pitches")  # a demo song's exact keys, if given
        if pitches is None and bass_line:
            pitches = agent.select_voicing_above_bass_line(
                chord["symbol"], prev_voicing)
        if pitches is None and selector is not None:
            pitches = selector.select(
                chord["symbol"],
                prev_voicing=prev_voicing,
                update_state=False,
                # A bass line isn't a ceiling: the chords belong above it
                melody_pitch=(None if dataset in song_catalogue.BASS_DATASETS
                              else melody_ceiling(chord["onset"], chord["offset"])),
                melody_role="top",
            )
        if pitches is None:
            pitches = agent.legacy_chord_pitches(chord["symbol"])
        if not pitches:
            continue
        prev_voicing = pitches
        chords.append({**chord, "pitches": pitches})

    return json.dumps({
        "melody": melody,
        "chords": chords,
        "num_beats": record["annotations"].get("num_beats"),
    })


@app.get("/voicings/chords")
def get_voicing_chords() -> str:
    """Get the full chord vocabulary, for the standalone voicing-browser UI
    (independent of any session). Not limited to what the custom voicing
    lookup covers -- uncovered chords fall back to a legacy voicing, see
    get_voicings() below -- so every chord in the vocabulary is browsable."""
    assert agent is not None
    return json.dumps(agent.list_all_chords())


@app.get("/voicings")
def get_voicings() -> str:
    """Get the voicing list for one chord symbol, for browsing.

    Takes the chord name as a query param (`?chord=...`), not a path
    segment, since many chord symbols contain '/' (slash chords like "C/E")
    which would otherwise be misparsed as extra path segments. The original
    ReaLchords fixed-octave voicing (tagged "legacy": true) always comes
    first, followed by the custom lookup's voicings, if any.
    """
    assert agent is not None
    chord_name = flask.request.args.get("chord", "")
    return json.dumps(agent.get_voicings_for_browser(chord_name))


@app.get("/voicing_lookups")
def get_voicing_lookups() -> str:
    """The voicing lookups the page can switch between, and the active one."""
    assert agent is not None
    return json.dumps({"lookups": list(agent.voicing_lookup_paths), "active": agent.voicing_lookup_active})


@app.post("/voicing_lookup")
def set_voicing_lookup() -> str:
    """Switch the active voicing lookup (body {"name": ...}), for comparing
    lookups by ear (2026-11-23). Global for the server, like the lookup itself;
    complete mode's fit indexes are rebuilt for the new one here."""
    assert agent is not None
    name = (flask.request.get_json(silent=True) or {}).get("name", "")
    if name not in agent.voicing_lookup_paths:
        return flask.Response(json.dumps({"error": f"unknown lookup {name!r}"}), status=400)
    agent.set_voicing_lookup(name)
    for model_name in {agent.tokenizer_for(m).num_tokens: m for m in agent.get_models()}.values():
        agent.voicing_fit([60], [60], None, model_name)
    return json.dumps({"active": agent.voicing_lookup_active})


@app.post("/session_log")
def save_session_log() -> str:
    """Save a session's JSON to logs/realjam/ (SESSION_LOG_DIR).

    The browser can't choose where a download goes, so the page sends the
    session here instead (it falls back to a download if this fails). The
    file name comes from the page ("GenJam Session - <start> <settings>"),
    reduced to safe characters so it can't leave the directory. Since
    2026-12-11 the page also autosaves the running session every 10 s to the
    same name; "participant" (the opening page's field) picks a subfolder,
    and "replaces" names an earlier save of the same session to remove when
    its name changed. Written to a temporary file and renamed, so a crash
    mid-write can't leave a broken log.
    """
    def safe_name(value: object) -> str:
        return re.sub(r"[^A-Za-z0-9 ._+=-]", "_", str(value or "")).strip(" .")[:200]

    # Since 2026-12-11 the body is the session itself and name / participant /
    # replaces come in the query string, so the bytes are written without
    # parsing (re-serialising a 1.1 MB session took 77 ms, during which no
    # chord request is answered). The older {name, session} body still works.
    args = flask.request.args
    if "name" in args:
        meta, data = args, flask.request.get_data()
    else:
        meta = flask.request.get_json()
        data = json.dumps(meta["session"]).encode("utf-8")
    participant = re.sub(r"[^A-Za-z0-9_-]", "_", str(meta.get("participant") or "")).strip("_")[:40]
    log_dir = os.path.join(SESSION_LOG_DIR, participant) if participant else SESSION_LOG_DIR
    os.makedirs(log_dir, exist_ok=True)
    name = safe_name(meta.get("name")) or "GenJam Session"
    path = os.path.join(log_dir, name)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    replaces = safe_name(meta.get("replaces"))
    if replaces and replaces != name:
        for old in (os.path.join(log_dir, replaces), os.path.join(log_dir, replaces) + ".mid"):
            if os.path.isfile(old):
                os.remove(old)
    # The save at Stop (complete=1) also writes <log>.mid: participant and agent
    # tracks (realjam/session_midi.py). Not for autosaves (parsing costs time
    # the server can't answer chord requests); a failure never loses the log.
    midi_path = None
    if str(meta.get("complete", "")) in ("1", "true", "True"):
        try:
            from realchords.realjam.session_midi import write_session_midi
            midi_path = write_session_midi(json.loads(data), path + ".mid")
        except Exception as e:  # noqa: BLE001
            print(f"Could not write the session MIDI for {path}: {e}")
    return json.dumps({"path": path, "midi": midi_path})


def _f16(probs):
    """A probability vector as base64 float16 (numpy.frombuffer(base64.b64decode(s), numpy.float16))."""
    import numpy as np
    return {"f16": base64.b64encode(np.asarray(probs, dtype=np.float16).tobytes()).decode("ascii"),
            "n": len(probs)}


def _compact(obj):
    """The response as sent, with every "probs" / "fit" list (one value per chord) stored as float16."""
    if isinstance(obj, dict):
        return {k: (_f16(v) if k in ("probs", "fit") and isinstance(v, list) else _compact(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_compact(v) for v in obj]
    return obj


def log_predictions(payload: dict, endpoint: str, response: object, request: dict | None = None) -> None:
    """Record a prediction response the client receives (2026-12-15, user: "record all token pred that is send
    to client in every time step"), if the request names its session ("log": {"session": start ms,
    "participant": ...}): one JSON line per response in
    logs/realjam/[<participant>/]predictions/<session start>.jsonl -- server time, endpoint, model, frame and
    the response as sent; probability vectors as float16 (base64). Since the same day also /voicing_fit (the
    keys' fit to each chord's voicings, which weights the two-hand chord choice), with the keys asked about in
    "request". Never breaks the response."""
    meta = payload.get("log")
    if not isinstance(meta, dict):
        return
    try:
        session = re.sub(r"[^0-9]", "", str(meta.get("session", "")))
        if not session:
            return
        participant = re.sub(r"[^A-Za-z0-9_-]", "_", str(meta.get("participant") or "")).strip("_")[:40]
        log_dir = os.path.join(SESSION_LOG_DIR, participant, "predictions") if participant \
            else os.path.join(SESSION_LOG_DIR, "predictions")
        os.makedirs(log_dir, exist_ok=True)
        record = {"t": round(time.time(), 3), "endpoint": endpoint, "model": payload.get("model"),
                  "frame": payload.get("frame"), "response": _compact(response)}
        if request is not None:
            record["request"] = request
        with open(os.path.join(log_dir, f"{session}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"Could not record predictions: {e}")


@app.post("/play")
def play() -> str:
    """Generate new chords given context."""
    assert agent is not None
    payload = flask.request.get_json()
    new_chords, new_chord_tokens, intro_chord_tokens = agent.generate_live(
        payload["model"],
        payload["notes"],
        payload["chordTokens"],
        payload["frame"],
        payload["lookahead"],
        payload["commitahead"],
        float(payload["temperature"]),
        payload["silenceTill"],
        payload["introSet"],
        use_custom_voicings=payload.get("useCustomVoicings", False),
        prev_voicing=payload.get("prevVoicing"),
        vl_weight=payload.get("vlWeight"),
        reg_weight=payload.get("regWeight"),
        note_count_weight=payload.get("noteCountWeight"),
        density_weight=payload.get("densityWeight"),
        target_mid=payload.get("targetMid"),
        density_target=payload.get("densityTarget"),
        bass_line=payload.get("bassLine", False),
    )
    response = (
        {
            "newChords": new_chords,
            "newChordTokens": new_chord_tokens,
            "introChordTokens": intro_chord_tokens,
            "frame": payload["frame"],
            # lets the browser turn a chord hold into that chord's onset when it
            # splices a new plan onto chords that already sounded
            # in the model's own vocabulary, like its chord tokens
            "chordHoldRange": list(agent.tokenizer_for(payload["model"]).chord_hold_token_range),
            "chordOnsetOffset": (agent.tokenizer_for(payload["model"]).chord_on_token_range[0]
                                 - agent.tokenizer_for(payload["model"]).chord_hold_token_range[0]),
        }
    )
    log_predictions(payload, "play", response)
    return json.dumps(response)


@app.get("/chord_vocab")
def chord_vocab() -> str:
    """Every chord onset the model knows, in a fixed order: symbol, pitch
    classes (slash bass included), root, onset and hold token ids. Loaded once
    per session by complete and input mode; /chord_candidates with
    format "probs" then sends only the probabilities, in this order.
    `?model=` gives that model's vocabulary (models differ: 2,821 or 2,969
    chords, different token ids); without it, the old vocabulary."""
    assert agent is not None
    return json.dumps(agent.chord_vocab_entries(flask.request.args.get("model")))


@app.get("/chord_token_map")
def chord_token_map() -> str:
    """Every token id of one model's vocabulary in another's (`?from=` and
    `?to=` model names), by name: list[i] is token i's id there. A chord the
    target vocabulary lacks maps to SILENCE; melody and special ids map to
    themselves. For switching models mid-session: the page remaps its chord
    history with it (journal/reference/TOKENIZERS.md, section 0)."""
    assert agent is not None
    src = agent.tokenizer_for(flask.request.args.get("from"))
    dst = agent.tokenizer_for(flask.request.args.get("to"))
    return json.dumps(agent.remap_chord_tokens(list(range(src.num_tokens)), src, dst))


@app.post("/voicing_fit")
def voicing_fit() -> str:
    """How well the performer's keys fit each chord's stored voicings, in
    /chord_vocab's order (realjam/voicing_fit.py): complete mode draws the
    chord from the model's probabilities times this (2026-11-18)."""
    assert agent is not None
    payload = flask.request.get_json()
    ceiling = payload.get("ceiling")
    keys = [int(p) for p in payload.get("keys", [])]
    held = [int(p) for p in payload.get("held", [])]
    ceiling = None if ceiling is None else int(ceiling)
    response = {"fit": agent.voicing_fit(keys, held, ceiling, payload.get("model"))}
    log_predictions(payload, "voicing_fit", response, {"keys": keys, "held": held, "ceiling": ceiling})
    return json.dumps(response)


@app.post("/recognize_chord")
def recognize_chord() -> str:
    """music21's reading of played notes, mapped onto the model's chord
    vocabulary (chord_recognition.recognize) -- for input mode."""
    assert agent is not None
    from realchords.realjam.chord_recognition import recognize
    payload = flask.request.get_json()
    pitches = [int(p) for p in payload.get("pitches", [])]
    # a chord of the model's own vocabulary, so it can go into its history
    return json.dumps(recognize(pitches, agent.chord_vocab_entries(payload.get("model"))))


@app.post("/chord_candidates")
def chord_candidates() -> str:
    """Ranked chord onsets the model would start now, for chord-completion
    mode: the client picks the most probable one containing the notes the
    performer plays."""
    assert agent is not None
    payload = flask.request.get_json()
    if payload.get("format") == "probs" and payload.get("back") is not None:
        # The requested frame and the `back` frames before it, each with its
        # P(onset), from one forward pass (2026-11-25)
        response = {"frames": agent.chord_candidate_window(
            payload["model"], payload["notes"], payload["chordTokens"], payload["frame"],
            int(payload["back"]))}
        log_predictions(payload, "chord_candidates", response)
        return json.dumps(response)
    if payload.get("format") == "probs":
        # Only the probabilities of all chords, in /chord_vocab's order
        response = {"probs": agent.chord_candidate_probs(
            payload["model"], payload["notes"], payload["chordTokens"], payload["frame"])}
        log_predictions(payload, "chord_candidates", response)
        return json.dumps(response)
    response = agent.chord_candidates(
        payload["model"],
        payload["notes"],
        payload["chordTokens"],
        payload["frame"],
        top_k=int(payload.get("topK", 200)),
    )
    log_predictions(payload, "chord_candidates", response)
    return json.dumps(response)


def main() -> None:
    global agent, song_catalogue_index, song_record_index, SESSION_LOG_DIR

    parser = argparse.ArgumentParser(description="Run the RealJam server")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port to run the server on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--ssl", action="store_true", help="Enable SSL with adhoc certificate"
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=None,
        help=f"Where session logs are written (default: {SESSION_LOG_DIR})",
    )
    parser.add_argument(
        "--onnx", action="store_true", help="Use ONNX model instead of PyTorch"
    )
    parser.add_argument(
        "--mlx", action="store_true", help="Use MLX model instead of PyTorch"
    )
    parser.add_argument(
        "--onnx_provider",
        type=str,
        default=None,
        help=(
            "Execution provider for ONNX Runtime. "
            "If omitted, the script selects `CUDAExecutionProvider` when CUDA is "
            "available, otherwise `CPUExecutionProvider`. "
            "Use this flag to override the default—for example: "
            "`--onnx_provider CUDAExecutionProvider` or "
            "`--onnx_provider CPUExecutionProvider`."
        ),
    )
    args = parser.parse_args()
    if args.log_dir:
        SESSION_LOG_DIR = os.path.abspath(args.log_dir)
    print(f"Session logs go to {SESSION_LOG_DIR}")
    if args.onnx and args.mlx:
        parser.error("--onnx and --mlx cannot be used together")

    agent = agent_interface.Agent(
        onnx=args.onnx,
        mlx=args.mlx,
        provider=args.onnx_provider,
    )

    try:
        song_catalogue_index, song_record_index = song_catalogue.build_catalogue()
        n_real = sum(e["dataset"] != "demo" for e in song_catalogue_index)
        print(
            f"Loaded robot-melody song catalogue: "
            f"{len(song_catalogue_index)} songs ({n_real} from datasets)"
        )
        if n_real == 0:
            print(
                "  No dataset songs found under data/cache/ (data/ is git-ignored, "
                "so a fresh checkout has none). Copy data/cache/<dataset>/"
                "{train,valid,test}.jsonl for hooktheory, pop909, nottingham, "
                "wikifonia, chord_melody_dataset and jazzmus from a machine that "
                "has them, and start the server from the repository root."
            )
    except Exception as e:
        print(
            f"Could not build song catalogue ({e}); "
            "robot-melody feature will show an empty list."
        )

    # Build complete mode's voicing index now (one per vocabulary), not at
    # the first chord gesture
    for model_name in {agent.tokenizer_for(m).num_tokens: m for m in agent.get_models()}.values():
        agent.voicing_fit([60], [60], None, model_name)

    ssl_context = "adhoc" if args.ssl else None
    app.run(
        host="0.0.0.0", port=args.port, ssl_context=ssl_context, threaded=False
    )


if __name__ == "__main__":
    main()
