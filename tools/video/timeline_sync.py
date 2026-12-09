"""Compute per-speaker anchor-word offsets, freeze holds, timeline.json, and captions.srt (VIDEO_NARRATION_SPEC.md Section 7)."""
import difflib
import json
from pathlib import Path
import re
import sys

import os
TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent.parent
WORK_DIR = Path(os.environ.get("KID_ICARUS_VIDEO_WORK_DIR", REPO_DIR.parent / "videos" / "voice_engine"))
RUNS_DIR = WORK_DIR / "runs"
MIN_GAP = 0.32


def _clean_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def find_word_offset(cue: dict, target_word: str) -> float:
    target = _clean_word(target_word)
    words = cue["verification"].get("words", [])
    dur = float(cue["verification"]["duration_s"])
    disp_tokens = [_clean_word(t) for t in cue["display_text"].split() if _clean_word(t)]
    whisp_tokens = [_clean_word(w["word"]) for w in words]

    # Locate target index in display_text first so duplicate words (e.g. first 'door' vs second 'door') never swap
    target_disp_idx = next(
        (i for i, tok in enumerate(disp_tokens) if tok == target or (len(target) >= 4 and tok.startswith(target))),
        None,
    )
    if target_disp_idx is not None and whisp_tokens:
        sm = difflib.SequenceMatcher(None, disp_tokens, whisp_tokens)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if i1 <= target_disp_idx < i2 and j1 < len(words):
                rel = target_disp_idx - i1
                mapped_j = min(j2 - 1, j1 + rel) if j2 > j1 else min(len(words) - 1, j1)
                return float(words[max(0, mapped_j)]["start"])

    for w in words:
        cw = _clean_word(w["word"])
        if cw == target or (len(target) >= 4 and (cw.startswith(target) or target.startswith(cw))):
            return float(w["start"])
    disp = cue["display_text"].lower()
    idx = disp.find(target_word.lower())
    if idx >= 0 and len(disp) > 0:
        return round((idx / len(disp)) * dur, 3)
    return round(min(1.0, dur * 0.25), 3)


def format_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def write_srt(placed_cues: list[dict], out_srt: Path):
    blocks = []
    for idx, c in enumerate(placed_cues, 1):
        t0 = format_srt_time(c["start"])
        t1 = format_srt_time(c["end"])
        blocks.append(f"{idx}\n{t0} --> {t1}\n{c['display_text']}\n")
    out_srt.write_text("\n".join(blocks))


def build_timeline_for_speaker(speaker: str) -> dict:
    sp_dir = RUNS_DIR / speaker
    cues = json.loads((sp_dir / "cues_verified.json").read_text())
    by_id = {c["id"]: c for c in cues}

    placed = []

    def record_cue(cue, start_s: float, anchor_note: str = ""):
        dur = float(cue["verification"]["duration_s"])
        entry = {
            "id": cue["id"],
            "segment": cue["segment"],
            "tag": cue["tag"],
            "caption": cue["caption"],
            "display_text": cue["display_text"],
            "spoken_text": cue["spoken_text"],
            "wav": cue["wav"],
            "start": round(start_s, 3),
            "end": round(start_s + dur, 3),
            "duration": round(dur, 3),
            "words": cue["verification"].get("words", []),
            "anchor_note": anchor_note,
        }
        placed.append(entry)
        return entry

    # --- Segment 1A: gym_climb (seed 205, raw ~13.43s) ---
    c01 = record_cue(by_id["01_hook"], 0.30, "offset 0.30s")
    c02 = record_cue(by_id["02_gym_levels"], c01["end"] + 0.45, "after 01_hook + 0.45s")
    seg1a_end = round(max(13.80, c02["end"] + 0.48), 3)

    # --- Segment 1B: gym_nose (seed 214, raw ~7.30s) ---
    t_1b = seg1a_end
    c03 = record_cue(by_id["03_nose_drill"], t_1b + 0.30, "offset +0.30s into nose drill")
    seg1b_dur = round(max(7.70, (c03["end"] - t_1b) + 0.48), 3)
    t_s1 = round(t_1b + seg1b_dur, 3)

    # --- Segment 2: Stage 1 (seed 111, raw ~77.07s) with dynamic freeze holds ---
    s1_freezes = []

    def s1_global(raw_s: float) -> float:
        held = sum(f["hold_s"] for f in s1_freezes if f["raw_s"] <= raw_s + 1e-6)
        return t_s1 + raw_s + held

    c04 = record_cue(by_id["04_s1_intro"], t_s1 + 0.25, "stage1 start +0.25s")
    c05 = record_cue(by_id["05_vision"], c04["end"] + 0.45, "after 04_s1_intro + 0.45s")

    for cid, freeze_raw_hint, freeze_label, min_gap_before in [
        ("06_wrap_jump", 0.05, "FREEZE HOLD // STAGE 1 OPENING", 1.15),
        ("07_attrition", 37.50, "FREEZE HOLD // MID-CLIMB COMBAT", 0.65),
        ("08_side_room", None, "FREEZE HOLD // SPECKNOSE AMBUSH RADAR", 0.65),
        ("09_upper_tower", 62.00, "FREEZE HOLD // HIGH-TOWER CLIMB", 0.65),
        ("10_s1_fall", 72.30, "FREEZE HOLD // 2,000+ PX SUMMIT", 0.65),
    ]:
        cue = by_id[cid]
        sync = cue["sync"]
        prev_end = placed[-1]["end"]

        if sync["mode"] == "single_anchor":
            aw = sync["anchor_word"]
            ev_raw = float(sync["event_local_s"])
            w_off = find_word_offset(cue, aw)
            ev_g = s1_global(ev_raw)
            st = ev_g - w_off
            if st < prev_end + min_gap_before:
                need = round((prev_end + min_gap_before) - st, 3)
                f_raw = min(ev_raw - 0.15, freeze_raw_hint)
                s1_freezes.append({"raw_s": round(f_raw, 3), "hold_s": need, "label": freeze_label})
                s1_freezes.sort(key=lambda x: x["raw_s"])
                ev_g = s1_global(ev_raw)
                st = ev_g - w_off
            record_cue(cue, st, f"'{aw}' (+{w_off:.2f}s) locked to S1 {ev_raw:.2f}s -> global {ev_g:.2f}s")

        elif sync["mode"] == "two_anchor_freeze":
            aw1, ev1 = sync["anchor_word_1"], float(sync["event_1_local_s"])
            aw2, ev2 = sync["anchor_word_2"], float(sync["event_2_local_s"])
            w1 = find_word_offset(cue, aw1)
            w2 = find_word_offset(cue, aw2)
            if w2 <= w1 + 0.5:
                w2 = max(w1 + 2.5, float(cue["verification"]["duration_s"]) - 1.2)
            ev1_g = s1_global(ev1)
            st = ev1_g - w1
            if st < prev_end + min_gap_before:
                need = round((prev_end + min_gap_before) - st, 3)
                s1_freezes.append({"raw_s": round(ev1 - 1.0, 3), "hold_s": need, "label": "FREEZE HOLD // DOOR APPROACH"})
                s1_freezes.sort(key=lambda x: x["raw_s"])
                ev1_g = s1_global(ev1)
                st = ev1_g - w1

            dt_voice = w2 - w1
            dt_game = ev2 - ev1
            if dt_voice > dt_game:
                hold_s = round(dt_voice - dt_game, 3)
                # Freeze 0.25s after entering room so room layout + amber Side-Room Mode bar are visible on screen!
                s1_freezes.append({"raw_s": round(ev1 + 0.25, 3), "hold_s": hold_s, "label": freeze_label})
                s1_freezes.sort(key=lambda x: x["raw_s"])
            ev2_g = s1_global(ev2)
            record_cue(
                cue, st,
                f"'{aw1}' (+{w1:.2f}s) -> {ev1_g:.2f}s & '{aw2}' (+{w2:.2f}s) -> {ev2_g:.2f}s (freeze={max(0.0, dt_voice-dt_game):.2f}s)",
            )

    s1_raw_end_g = s1_global(77.07)
    t_s2a = round(max(s1_raw_end_g + 1.30, placed[-1]["end"] + 0.55), 3)
    s1_total_dur = round(t_s2a - t_s1, 3)

    # --- Segment 3A: Stage 2 opening (seed 100, raw 0..23.0s) ---
    s2a_freezes = []

    def s2a_global(raw_s: float) -> float:
        held = sum(f["hold_s"] for f in s2a_freezes if f["raw_s"] <= raw_s + 1e-6)
        return t_s2a + raw_s + held

    c11 = record_cue(by_id["11_s2_intro"], t_s2a + 0.45, "stage2_a start +0.45s")
    cue12 = by_id["12_s2_generalize"]
    w12 = find_word_offset(cue12, "movement")
    ev12_raw = 14.90
    st12 = s2a_global(ev12_raw) - w12
    if st12 < c11["end"] + MIN_GAP:
        need = round((c11["end"] + MIN_GAP) - st12, 3)
        s2a_freezes.append({"raw_s": 10.80, "hold_s": need, "label": "FREEZE HOLD // STAGE 2 RADAR"})
        st12 = s2a_global(ev12_raw) - w12
    c12 = record_cue(cue12, st12, f"'movement' (+{w12:.2f}s) locked to S2 14.90s")

    t_s2b = round(max(s2a_global(23.00), c12["end"] + 0.50), 3)
    s2a_total_dur = round(t_s2b - t_s2a, 3)

    # --- Segment 3B: Stage 2 upper tower (seed 100, raw 45.0..62.16s => local 0..17.16s) + Outro Card ---
    s2b_freezes = []

    def s2b_global(local_s: float) -> float:
        held = sum(f["hold_s"] for f in s2b_freezes if f["raw_s"] <= local_s + 1e-6)
        return t_s2b + local_s + held

    c13 = record_cue(by_id["13_s2_upper"], t_s2b + 0.50, "stage2_b start +0.50s")
    cue14 = by_id["14_outro"]
    w14 = find_word_offset(cue14, "Episode")
    ev14_local = 17.16
    st14 = s2b_global(ev14_local) - w14
    if st14 < c13["end"] + MIN_GAP:
        need = round((c13["end"] + MIN_GAP) - st14, 3)
        s2b_freezes.append({"raw_s": 12.50, "hold_s": need, "label": "FREEZE HOLD // UPPER STAGE 2"})
        st14 = s2b_global(ev14_local) - w14
    c14 = record_cue(cue14, st14, f"'Episode' (+{w14:.2f}s) locked to S2 death/outro transition")

    s2b_death_g = s2b_global(17.16)
    outro_card_start_g = round(s2b_death_g + 0.90, 3)
    total_end_g = round(max(outro_card_start_g + 4.80, c14["end"] + 1.25), 3)
    s2b_total_dur = round(total_end_g - t_s2b, 3)

    # Verify strict non-overlap invariant across all 14 cues
    for a, b in zip(placed, placed[1:]):
        gap = round(b["start"] - a["end"], 3)
        assert gap >= 0.25, f"Overlap/tight gap ({gap}s) between {a['id']} and {b['id']} for {speaker}!"

    timeline = {
        "speaker": speaker,
        "total_duration_s": total_end_g,
        "segments": {
            "seg1": {"start_s": 0.0, "climb_end_s": seg1a_end, "end_s": t_s1, "duration_s": t_s1},
            "seg2": {"start_s": t_s1, "end_s": t_s2a, "duration_s": s1_total_dur, "freezes": s1_freezes},
            "seg3": {
                "start_s": t_s2a,
                "part_a_end_s": t_s2b,
                "part_a_dur_s": s2a_total_dur,
                "part_a_freezes": s2a_freezes,
                "part_b_start_s": t_s2b,
                "part_b_freezes": s2b_freezes,
                "outro_card_start_s": outro_card_start_g,
                "end_s": total_end_g,
                "duration_s": round(total_end_g - t_s2a, 3),
            },
        },
        "cues": placed,
    }
    (sp_dir / "timeline.json").write_text(json.dumps(timeline, indent=2))
    write_srt(placed, sp_dir / "captions.srt")
    print(f"[{speaker}] Timeline synced ({total_end_g:.2f}s total, S1 freezes={s1_freezes}):")
    for c in placed:
        print(f"  {c['id']:16s}: {c['start']:6.2f}s -> {c['end']:6.2f}s | {c['anchor_note']}")
    return timeline


def main():
    speakers = sys.argv[1:] or ["kokoro_v2"]
    for sp in speakers:
        build_timeline_for_speaker(sp)


if __name__ == "__main__":
    main()
