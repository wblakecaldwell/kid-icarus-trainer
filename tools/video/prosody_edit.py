"""Pitch-only prosody edits on verified narration cues (Praat PSOLA overlap-add; durations unchanged).

Some intonation cannot be reached through text alone with the locked Kokoro voice (for example a proud rise on a
name at the end of a sentence). A cue in script.yaml may list edits:

    prosody:
      - {word: "Pit", occurrence: 1, mode: contour, from_st: 0.0, to_st: 4.0}
      - {word: "almost", occurrence: 1, from_st: 2.5, to_st: 1.0}

mode "scale" (default) multiplies the word's own pitch by a factor gliding from `from_st` to `to_st` semitones;
mode "contour" replaces it with a glide from the word's onset pitch (+from_st) to +to_st semitones above it.
Words are located with the cue's Whisper word timestamps. The edited cue is written beside the original as
<id>.prosody.wav and cues_verified.json is pointed at it, with before/after pitch figures recorded. Run after
synthesize_and_verify.py (which rewrites the plain cue WAVs from its cache on every run).

Run from repo/:
    KID_ICARUS_SCRIPT=... KID_ICARUS_VIDEO_WORK_DIR=... ~/.local/bin/uv run --python 3.12 \
      --with praat-parselmouth --with soundfile --with numpy --with pyyaml --with mlx-whisper \
      python3 tools/video/prosody_edit.py kokoro_v2
"""
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import soundfile as sf
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent.parent
WORK_DIR = Path(os.environ.get("KID_ICARUS_VIDEO_WORK_DIR", REPO_DIR.parent / "videos" / "voice_engine"))


def _norm(w):
    return re.sub(r"[^a-z]", "", w.lower())


def _find_word(words, target, occurrence, total):
    """(start, end) of the word; the end runs on to just before the next word (or the end of the cue), since
    Whisper often closes a phrase-final word before its voiced tail has finished."""
    t = _norm(target)
    idx = [i for i, w in enumerate(words) if _norm(w["word"]) == t or (_norm(w["word"]).startswith(t) and len(_norm(w["word"])) <= len(t) + 1)]
    if len(idx) < occurrence:
        raise SystemExit(f"word '{target}' (occurrence {occurrence}) not found in {[w['word'] for w in words]}")
    i = idx[occurrence - 1]
    end = float(words[i + 1]["start"]) - 0.03 if i + 1 < len(words) else total - 0.05
    return words[i]["word"], float(words[i]["start"]), max(float(words[i]["end"]), end)


def _semitones_over(pitch, t0, t1):
    vals = [pitch.get_value_at_time(t) for t in np.linspace(t0, t1, 40)]
    vals = np.array([v for v in vals if v and not np.isnan(v)])
    if len(vals) < 4:
        return None
    st = 12 * np.log2(vals / 100.0)
    k = max(1, len(st) // 3)
    return {"mean_st": round(float(st.mean()), 2), "rise_st": round(float(st[-k:].mean() - st[:k].mean()), 2)}


def edit_cue(cue_meta, edits):
    import parselmouth
    from parselmouth.praat import call
    wav = Path(cue_meta["wav"]).with_suffix("").as_posix()
    src = Path(wav.removesuffix(".prosody") + ".wav")
    data, sr = sf.read(str(src), dtype="float64")
    mono = data.mean(axis=1) if data.ndim > 1 else data
    snd = parselmouth.Sound(mono, sampling_frequency=sr)
    before = snd.to_pitch(time_step=0.005, pitch_floor=70, pitch_ceiling=320)
    manip = call(snd, "To Manipulation", 0.005, 70, 320)
    tier = call(manip, "Extract pitch tier")
    words = cue_meta["verification"]["words"]
    report = []
    for e in edits:
        word, t0, t1 = _find_word(words, e["word"], int(e.get("occurrence", 1)), len(mono) / sr)
        n = call(tier, "Get number of points")
        pts = [(call(tier, "Get time from index", i), call(tier, "Get value at index", i)) for i in range(1, n + 1)]
        inside = [(t, v) for t, v in pts if t0 <= t <= t1]
        call(tier, "Remove points between", t0, t1)
        base = float(np.median([v for _t, v in inside[:4]])) if inside else 0.0
        for t, v in inside:
            u = (t - t0) / max(1e-6, t1 - t0)
            st = e["from_st"] + (e["to_st"] - e["from_st"]) * u
            # "scale" keeps the word's own contour and lifts it; "contour" replaces it with a glide that starts at
            # the word's onset pitch (+from_st) and ends +to_st above it (used for phrase-final names, whose
            # natural contour falls hard into a creaky tail).
            call(tier, "Add point", t, (base if e.get("mode") == "contour" else v) * 2 ** (st / 12))
        report.append({"word": word, "start": t0, "end": t1, "edit": e, "before": _semitones_over(before, t0, t1)})
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    y = np.asarray(out.values).reshape(-1)[: len(mono)]
    if len(y) < len(mono):
        y = np.pad(y, (0, len(mono) - len(y)))
    peak = float(np.max(np.abs(y)))
    if peak > 0.89:                                    # stay under the cue limiter's -1.5 dBFS ceiling
        y *= 0.89 / peak
    after = parselmouth.Sound(y, sampling_frequency=sr).to_pitch(time_step=0.005, pitch_floor=70, pitch_ceiling=320)
    for r in report:
        r["after"] = _semitones_over(after, r["start"], r["end"])
    dst = src.with_suffix(".prosody.wav")
    sf.write(str(dst), np.column_stack([y, y]).astype(np.float32), sr, subtype="PCM_16")
    return dst, report


def main():
    speaker = sys.argv[1] if len(sys.argv) > 1 else "kokoro_v2"
    script = yaml.safe_load(Path(os.environ["KID_ICARUS_SCRIPT"]).read_text())
    edits = {c["id"]: c["prosody"] for c in script["cues"] if c.get("prosody")}
    vpath = WORK_DIR / "runs" / speaker / "cues_verified.json"
    cues = json.loads(vpath.read_text())
    import mlx_whisper
    for cue in cues:
        if cue["id"] not in edits:
            continue
        dst, report = edit_cue(cue, edits[cue["id"]])
        heard = mlx_whisper.transcribe(str(dst), path_or_hf_repo="mlx-community/whisper-base-mlx")["text"].strip()
        cue["wav"] = str(dst)
        cue["prosody_edit"] = {"report": report, "whisper_after": heard}
        print(f"{cue['id']}: heard after edit: {heard!r}")
        for r in report:
            print(f"   {r['word']:>10} {r['start']:.2f}-{r['end']:.2f}s  before {r['before']}  after {r['after']}")
    vpath.write_text(json.dumps(cues, indent=2))


if __name__ == "__main__":
    main()
