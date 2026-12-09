"""Render a native 1080x1920 (9:16) 60.1 fps YouTube Short for Kid Icarus AI Episode 1.

Subcommands (kept separate so Pillow/audio deps run under `uv` and FCEUmm runs one instance per process under `repo/venv`):
  python3 tools/video/render_short.py timeline kokoro_v2
  uv run ... python3 tools/video/render_short.py cards kokoro_v2
  repo/venv/bin/python tools/video/render_short.py seg1 kokoro_v2
  repo/venv/bin/python tools/video/render_short.py seg2 kokoro_v2
  repo/venv/bin/python tools/video/render_short.py seg3 kokoro_v2
  uv run ... python3 tools/video/render_short.py mux kokoro_v2
"""
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent.parent
SHORT_DIR = REPO_DIR.parent / "videos" / "short-01-pure-gym"
WORK_DIR = Path(os.environ.get("KID_ICARUS_VIDEO_WORK_DIR", SHORT_DIR / "work"))
RUNS_DIR = WORK_DIR / "runs"
CARDS_DIR = WORK_DIR / "cards_short"
FONT_PATH = "/System/Library/Fonts/Avenir Next.ttc"

W, H = 1080, 1920
TILE = 24  # 16*24 = 384w, 18*24 = 432h

# Layout geometry (respects YouTube Shorts top bar, right buttons x>=930 below y=950, bottom overlay y>=1610)
CAP_X0, CAP_Y0, CAP_W, CAP_H = 56, 976, 864, 118
GAME_X0, GAME_Y0 = 180, 286  # 720x672 (exact integer 3x NES)
GRID_X0, GRID_Y0 = 76, 1146  # 384x432 (16x18 @ 24px)
RADAR_BOX_X0, RADAR_BOX_Y0, RADAR_BOX_W, RADAR_BOX_H = 482, 1384, 410, 78
CTA_BOX_X0, CTA_BOX_Y0, CTA_BOX_W, CTA_BOX_H = 482, 1474, 410, 106
ARROW_X0, ARROW_Y0, ARROW_W, ARROW_H = 56, 1612, 420, 56

MODES = {
    "gym_climb": ("PROCEDURAL GYM", (56, 189, 248), "HEIGHT"),
    "gym_nose": ("AMBUSH ROOM DRILL", (245, 158, 11), "KILLS"),
    "stage1": ("BLIND REAL STAGE 1", (52, 211, 153), "HEIGHT"),
    "stage2": ("BLIND REAL STAGE 2", (192, 132, 252), "HEIGHT"),
}

MAP_COLOURS = [
    (200, 90, 40),
    (240, 170, 200),
    (70, 110, 230),
    (60, 200, 90),
    (55, 58, 70),
]

LEGEND_ITEMS = [
    ((255, 255, 255), "Pit (Always Centered)"),
    ((200, 90, 40), "Solid Block / Wall"),
    ((240, 170, 200), "Thin Drop-Through Ledge"),
    ((60, 200, 90), "Visited Breadcrumb Trail"),
    ((70, 110, 230), "Door / Room Portal"),
    ((230, 40, 40), "Hostile Enemy Radar Box"),
    ((40, 220, 40), "Heart Pickup"),
]


def _clean_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _format_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _align_display_words(cue: dict) -> list[dict]:
    """Map every display_text word to an exact [start, end] relative to cue start using Whisper word timestamps."""
    disp_words = cue["display_text"].split()
    dur = float(cue["verification"]["duration_s"])
    w_list = cue["verification"].get("words", [])

    if not disp_words:
        return []
    if not w_list:
        step = dur / len(disp_words)
        return [
            {"text": dw, "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
            for i, dw in enumerate(disp_words)
        ]

    # Expand multi-token display words like "2.4" or "2,000" only for matching, keeping original display text
    disp_norm = [_clean_word(t) for t in disp_words]
    whisp_norm = [_clean_word(w["word"]) for w in w_list]

    mapped = [None] * len(disp_words)
    sm = difflib.SequenceMatcher(None, disp_norm, whisp_norm)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        n_d = i2 - i1
        n_w = j2 - j1
        if n_d <= 0:
            continue
        if n_w > 0:
            t0 = float(w_list[j1]["start"])
            t1 = float(w_list[j2 - 1]["end"])
            if tag == "equal" and n_d == n_w:
                for k in range(n_d):
                    mapped[i1 + k] = (float(w_list[j1 + k]["start"]), float(w_list[j1 + k]["end"]))
            else:
                span = max(0.08 * n_d, t1 - t0)
                for k in range(n_d):
                    a = t0 + span * (k / n_d)
                    b = t0 + span * ((k + 1) / n_d)
                    mapped[i1 + k] = (a, b)

    # Interpolate any remaining gaps smoothly
    out = []
    for idx, dw in enumerate(disp_words):
        if mapped[idx] is not None:
            s, e = mapped[idx]
        else:
            prev_e = out[-1]["end"] if out else 0.0
            next_s = next((mapped[k][0] for k in range(idx + 1, len(disp_words)) if mapped[k] is not None), dur)
            s = prev_e
            e = max(s + 0.08, (prev_e + next_s) / 2.0)
        s = max(0.0, min(dur, s))
        e = max(s + 0.06, min(dur, e))
        out.append({"text": dw, "start": round(s, 3), "end": round(e, 3)})
    return out


def _find_word_offset(aligned_words: list[dict], target_word: str) -> float:
    target = _clean_word(target_word)
    for w in aligned_words:
        cw = _clean_word(w["text"])
        if cw == target or (len(target) >= 4 and cw.startswith(target)):
            return float(w["start"])
    return 0.5


def _build_kinetic_chunks(placed_cues: list[dict]) -> list[dict]:
    """Split each cue into punchy 3-4 word display chunks with per-word highlight intervals."""
    mode_for_seg = {
        "gym_climb": "gym_climb",
        "gym_nose": "gym_nose",
        "stage1_wrap": "stage1",
        "stage1_door": "stage1",
        "stage1_high": "stage1",
        "stage2_tease": "stage2",
    }
    events = []
    for cue in placed_cues:
        mode = mode_for_seg[cue["segment"]]
        c_start = cue["start"]
        words = cue["aligned_words"]

        # Group into chunks of 3-4 words, breaking naturally on sentence/clause punctuation
        chunks = []
        cur = []
        for w in words:
            cur.append(w)
            ends_clause = w["text"][-1:] in ".?!:,"
            char_len = sum(len(x["text"]) + 1 for x in cur)
            if len(cur) >= 4 or (ends_clause and len(cur) >= 2) or (char_len >= 24 and len(cur) >= 3):
                chunks.append(cur)
                cur = []
        if cur:
            if len(cur) == 1 and chunks and len(chunks[-1]) <= 3:
                chunks[-1].extend(cur)
            else:
                chunks.append(cur)

        # Emit one state per active word in each chunk
        for ch_idx, ch in enumerate(chunks):
            ch_texts = [w["text"] for w in ch]
            next_ch_start = chunks[ch_idx + 1][0]["start"] if ch_idx + 1 < len(chunks) else cue["duration"]
            for wi, w in enumerate(ch):
                t0 = c_start + w["start"]
                if wi + 1 < len(ch):
                    t1 = c_start + ch[wi + 1]["start"]
                else:
                    t1 = c_start + min(next_ch_start, w["end"] + 0.24)
                if t1 <= t0 + 0.02:
                    t1 = t0 + 0.06
                events.append({
                    "id": len(events),
                    "mode": mode,
                    "words": ch_texts,
                    "active_idx": wi,
                    "start": round(t0, 3),
                    "end": round(t1, 3),
                })
    return events


def build_timeline(speaker: str):
    sp_dir = RUNS_DIR / speaker
    cues = json.loads((sp_dir / "cues_verified.json").read_text())
    by_id = {c["id"]: c for c in cues}
    for c in cues:
        c["aligned_words"] = _align_display_words(c)

    placed = []

    def place(cue, start_s: float, note: str):
        dur = float(cue["verification"]["duration_s"])
        entry = {
            "id": cue["id"],
            "segment": cue["segment"],
            "display_text": cue["display_text"],
            "wav": cue["wav"],
            "start": round(start_s, 3),
            "end": round(start_s + dur, 3),
            "duration": round(dur, 3),
            "words": cue["verification"].get("words", []),
            "aligned_words": cue["aligned_words"],
            "note": note,
        }
        placed.append(entry)
        return entry

    # --- Seg 1A: Procedural Gym Climb (seed 205, raw ~13.43s) ---
    c01 = place(by_id["01_hook"], 0.12, "hook offset 0.12s")
    seg1a_end = round(c01["end"] + 0.26, 3)

    # --- Seg 1B: Procedural Ambush Room Drill (seed 214, raw ~7.30s) ---
    t_1b = seg1a_end
    c02 = place(by_id["02_gym_drill"], t_1b + 0.16, "gym_nose offset +0.16s")
    seg1b_dur = round(max(7.35, (c02["end"] - t_1b) + 0.26), 3)
    t_2a = round(t_1b + seg1b_dur, 3)

    # --- Seg 2A: Blind Stage 1 — Screen-Wrap Jump (seed 111, jump @ raw 18.90s) ---
    cue03 = by_id["03_s1_wrap"]
    w_jump = _find_word_offset(cue03["aligned_words"], "jump")
    c03_lead = 0.18
    c03 = place(cue03, t_2a + c03_lead, f"'jump' (+{w_jump:.2f}s) -> S1 raw 18.90s")
    s2a_raw_start = round(max(0.5, 18.90 - (c03_lead + w_jump)), 3)
    s2a_dur = round((c03["end"] - t_2a) + 0.30, 3)
    s2a_raw_end = round(s2a_raw_start + s2a_dur, 3)
    t_2b = round(t_2a + s2a_dur, 3)

    # --- Seg 2B: Blind Stage 1 — Mid-Stage Door Trap (seed 111, door @ 54.82s, slips @ 57.50s) ---
    cue04 = by_id["04_s1_door"]
    w_door = _find_word_offset(cue04["aligned_words"], "door")
    w_slips = _find_word_offset(cue04["aligned_words"], "slips")
    # Give ~1.0s approach to the door so viewers see Pit walk up to it right as he says "Watch this door"
    s2b_raw_start = 53.70
    c04_lead = round(max(0.16, (54.82 - s2b_raw_start) - w_door), 3)
    s2b_raw_start = round(54.82 - (c04_lead + w_door), 3)
    dt_voice = w_slips - w_door
    dt_game = 57.50 - 54.82
    s2b_hold = round(max(0.0, dt_voice - dt_game), 3)
    c04 = place(
        cue04,
        t_2b + c04_lead,
        f"'door' (+{w_door:.2f}s)->54.82s & 'slips' (+{w_slips:.2f}s)->57.50s (hold={s2b_hold:.2f}s @ 55.07s)",
    )
    s2b_dur = round((c04["end"] - t_2b) + 0.32, 3)
    s2b_raw_end = round(s2b_raw_start + (s2b_dur - s2b_hold), 3)
    t_2c = round(t_2b + s2b_dur, 3)

    # --- Seg 2C: Blind Stage 1 — High Tower 1 HP Cliffhanger (seed 111, hit @ 65.56s, cut BEFORE 76.25s fall!) ---
    cue05 = by_id["05_cliffhanger"]
    w_oof = _find_word_offset(cue05["aligned_words"], "oof")
    c05_lead = 0.16
    c05 = place(cue05, t_2c + c05_lead, f"'oof' (+{w_oof:.2f}s) -> S1 raw 65.56s (cliffhanger cut before 76.25s)")
    s2c_raw_start = round(65.56 - (c05_lead + w_oof), 3)
    s2c_dur = round((c05["end"] - t_2c) + 0.28, 3)
    s2c_raw_end = round(min(74.20, s2c_raw_start + s2c_dur), 3)
    t_3 = round(t_2c + s2c_dur, 3)

    # --- Seg 3: Blind Stage 2 Tease + CTA (seed 100, raw 11.8s..21.5s) ---
    cue06 = by_id["06_cta"]
    c06 = place(cue06, t_3 + 0.16, "stage2 blind tease + Related Video CTA")
    w_tap = _find_word_offset(cue06["aligned_words"], "Tap")
    cta_show_s = round(c06["start"] + max(0.0, w_tap - 0.15), 3)
    s3_raw_start = 11.80
    total_end = round(c06["end"] + 0.85, 3)
    s3_dur = round(total_end - t_3, 3)
    s3_raw_end = round(s3_raw_start + s3_dur, 3)

    kinetic = _build_kinetic_chunks(placed)

    tl = {
        "speaker": speaker,
        "total_duration_s": total_end,
        "cta_show_s": cta_show_s,
        "segments": {
            "seg1": {
                "start_s": 0.0,
                "climb_end_s": seg1a_end,
                "end_s": t_2a,
                "duration_s": t_2a,
            },
            "seg2": {
                "start_s": t_2a,
                "end_s": t_3,
                "duration_s": round(t_3 - t_2a, 3),
                "clips": [
                    {
                        "name": "stage1_wrap",
                        "global_start_s": t_2a,
                        "global_end_s": t_2b,
                        "raw_start_s": s2a_raw_start,
                        "raw_end_s": s2a_raw_end,
                        "freezes": [],
                    },
                    {
                        "name": "stage1_door",
                        "global_start_s": t_2b,
                        "global_end_s": t_2c,
                        "raw_start_s": s2b_raw_start,
                        "raw_end_s": s2b_raw_end,
                        "freezes": [{"raw_s": 55.07, "hold_s": s2b_hold}] if s2b_hold > 0 else [],
                    },
                    {
                        "name": "stage1_high",
                        "global_start_s": t_2c,
                        "global_end_s": t_3,
                        "raw_start_s": s2c_raw_start,
                        "raw_end_s": s2c_raw_end,
                        "freezes": [],
                    },
                ],
            },
            "seg3": {
                "start_s": t_3,
                "end_s": total_end,
                "duration_s": s3_dur,
                "raw_start_s": s3_raw_start,
                "raw_end_s": s3_raw_end,
            },
        },
        "cues": placed,
        "kinetic_captions": kinetic,
    }

    (sp_dir / "short_timeline.json").write_text(json.dumps(tl, indent=2))

    # Write soft captions.srt
    srt_blocks = []
    for idx, c in enumerate(placed, 1):
        srt_blocks.append(f"{idx}\n{_format_srt_time(c['start'])} --> {_format_srt_time(c['end'])}\n{c['display_text']}\n")
    (sp_dir / "captions.srt").write_text("\n".join(srt_blocks))

    print(f"[{speaker}] Short timeline synced ({total_end:.2f}s total, {len(kinetic)} kinetic caption states, CTA @ {cta_show_s:.2f}s):")
    for c in placed:
        print(f"  {c['id']:15s}: {c['start']:5.2f}s -> {c['end']:5.2f}s | {c['note']}")
    print("  Stage 1 clips:", [(cl["name"], cl["raw_start_s"], cl["raw_end_s"], cl["freezes"]) for cl in tl["segments"]["seg2"]["clips"]])


def build_cards(speaker: str):
    """Pre-render 1080x1920 HUD backgrounds, radar badges, CTA cards, and all kinetic caption strips via Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    sp_dir = RUNS_DIR / speaker
    tl = json.loads((sp_dir / "short_timeline.json").read_text())

    f_title = ImageFont.truetype(FONT_PATH, 25, index=0)
    f_sub = ImageFont.truetype(FONT_PATH, 16, index=2)
    f_pill = ImageFont.truetype(FONT_PATH, 17, index=0)
    f_panel = ImageFont.truetype(FONT_PATH, 16, index=0)
    f_small = ImageFont.truetype(FONT_PATH, 14, index=2)
    f_legend = ImageFont.truetype(FONT_PATH, 16, index=2)
    f_badge_h = ImageFont.truetype(FONT_PATH, 17, index=0)
    f_badge_s = ImageFont.truetype(FONT_PATH, 14, index=2)
    f_cta_h = ImageFont.truetype(FONT_PATH, 22, index=0)
    f_cta_s = ImageFont.truetype(FONT_PATH, 15, index=2)
    f_arrow = ImageFont.truetype(FONT_PATH, 20, index=0)
    f_cap = ImageFont.truetype(FONT_PATH, 42, index=0)

    # 1. Base 1080x1920 HUD per mode
    for mode_key, (badge_text, accent, meter_label) in MODES.items():
        img = Image.new("RGB", (W, H), (15, 18, 25))
        d = ImageDraw.Draw(img)

        # Header card (y=136..244)
        d.rounded_rectangle([56, 136, 1024, 244], radius=14, fill=(22, 26, 36), outline=(45, 53, 72), width=2)
        d.text((78, 150), "KID ICARUS AI", font=f_title, fill=(245, 247, 250))
        d.text((274, 156), "•  0% REAL GAME", font=f_sub, fill=(148, 163, 184))

        # Mode pill
        px0, py0, px1, py1 = 636, 148, 1004, 188
        d.rounded_rectangle([px0, py0, px1, py1], radius=8, fill=(30, 36, 50), outline=accent, width=2)
        tw = d.textlength(badge_text, font=f_pill)
        d.text((px0 + (px1 - px0 - tw) / 2, py0 + 8), badge_text, font=f_pill, fill=accent)

        # Meter labels
        d.text((78, 203), meter_label, font=f_small, fill=(148, 163, 184))
        d.rectangle([152, 204, 620, 220], fill=(38, 44, 60), outline=(55, 65, 85))
        d.text((766, 203), "HP", font=f_small, fill=(148, 163, 184))

        # Top card: NES GAMEPLAY (centered x=168..912, y=256..966)
        d.rounded_rectangle([168, 256, 912, 966], radius=14, fill=(22, 26, 36), outline=(45, 53, 72), width=2)
        d.text((184, 262), "NES GAMEPLAY", font=f_panel, fill=(226, 232, 240))
        rw = d.textlength("1.0x REAL SPEED", font=f_small)
        d.text((898 - rw, 264), "1.0x REAL SPEED", font=f_small, fill=(148, 163, 184))

        # Bottom card: WHAT THE AI ACTUALLY SEES (x=56..912, y=1104..1598 — clears Shorts right buttons & bottom UI)
        d.rounded_rectangle([56, 1104, 912, 1598], radius=14, fill=(22, 26, 36), outline=(45, 53, 72), width=2)
        d.text((76, 1114), "WHAT THE AI ACTUALLY SEES  (18x16 GRID + ENEMY RADAR)", font=f_panel, fill=(226, 232, 240))

        # World Grid Key (right side of bottom card)
        d.text((482, 1146), "WORLD GRID KEY", font=f_panel, fill=(148, 163, 184))
        for i, (col, label) in enumerate(LEGEND_ITEMS):
            ly = 1176 + i * 28
            d.rounded_rectangle([482, ly, 498, ly + 16], radius=3, fill=col, outline=(90, 100, 120))
            d.text((510, ly - 2), label, font=f_legend, fill=(215, 222, 234))

        # Static compact footer inside bottom card (default state before CTA)
        d.rounded_rectangle(
            [CTA_BOX_X0, CTA_BOX_Y0, CTA_BOX_X0 + CTA_BOX_W, CTA_BOX_Y0 + CTA_BOX_H],
            radius=10,
            fill=(26, 32, 46),
            outline=(45, 53, 72),
            width=2,
        )
        d.text((CTA_BOX_X0 + 18, CTA_BOX_Y0 + 18), "2.4 MB NEURAL NETWORK", font=f_badge_h, fill=(226, 232, 240))
        d.text((CTA_BOX_X0 + 18, CTA_BOX_Y0 + 46), "Trained locally on a MacBook Pro", font=f_badge_s, fill=(148, 163, 184))
        d.text((CTA_BOX_X0 + 18, CTA_BOX_Y0 + 68), "Zero real-stage practice", font=f_badge_s, fill=accent)

        np.save(CARDS_DIR / f"bg_{mode_key}.npy", np.asarray(img, dtype=np.uint8))

    # 2. Radar Mode Status Box (normal vs side-room active)
    for name, fill, border, dot, title, sub in [
        ("radar_normal", (28, 34, 48), (55, 65, 85), (52, 211, 153), "CLIMB RADAR  •  ACTIVE", "Tracking terrain & moving enemies"),
        ("radar_sideroom", (64, 34, 16), (251, 146, 60), (251, 146, 60), "SIDE-ROOM MODE  •  ACTIVE", "Ambush room detected — radar switched"),
    ]:
        im = Image.new("RGB", (RADAR_BOX_W, RADAR_BOX_H), (22, 26, 36))
        dr = ImageDraw.Draw(im)
        dr.rounded_rectangle([0, 0, RADAR_BOX_W - 1, RADAR_BOX_H - 1], radius=10, fill=fill, outline=border, width=2)
        dr.ellipse([16, 17, 28, 29], fill=dot)
        dr.text((38, 13), title, font=f_badge_h, fill=(248, 250, 252) if name == "radar_sideroom" else (226, 232, 240))
        dr.text((18, 44), sub, font=f_badge_s, fill=(254, 215, 170) if name == "radar_sideroom" else (148, 163, 184))
        np.save(CARDS_DIR / f"{name}.npy", np.asarray(im, dtype=np.uint8))

    # 3. CTA Replacement Card (inside bottom card during final CTA beat)
    cta = Image.new("RGB", (CTA_BOX_W, CTA_BOX_H), (22, 26, 36))
    dc = ImageDraw.Draw(cta)
    dc.rounded_rectangle([0, 0, CTA_BOX_W - 1, CTA_BOX_H - 1], radius=10, fill=(20, 44, 66), outline=(56, 189, 248), width=3)
    dc.text((18, 14), "WATCH FULL EPISODE 1", font=f_cta_h, fill=(248, 250, 252))
    dc.text((18, 46), "Full Blind Stage 1 & Stage 2 Exam", font=f_cta_s, fill=(186, 230, 253))
    dc.text((18, 70), "Tap linked video below", font=f_badge_h, fill=(56, 189, 248))
    # Crisp vector downward arrow next to CTA copy
    ax, ay = 224, 73
    dc.rectangle([ax + 5, ay, ax + 9, ay + 12], fill=(56, 189, 248))
    dc.polygon([(ax, ay + 10), (ax + 14, ay + 10), (ax + 7, ay + 19)], fill=(56, 189, 248))
    np.save(CARDS_DIR / "cta_box.npy", np.asarray(cta, dtype=np.uint8))

    # 4. Subtle Bottom-Left Pointer Pill (just above YouTube Shorts' native Related Video link)
    arr = Image.new("RGB", (ARROW_W, ARROW_H), (15, 18, 25))
    da = ImageDraw.Draw(arr)
    da.rounded_rectangle([0, 4, ARROW_W - 1, ARROW_H - 4], radius=12, fill=(22, 34, 52), outline=(56, 189, 248), width=2)
    # Crisp vector downward arrow on left of pill
    px, py = 20, 16
    da.rectangle([px + 6, py, px + 11, py + 14], fill=(125, 211, 252))
    da.polygon([(px, py + 12), (px + 17, py + 12), (px + 8.5, py + 23)], fill=(125, 211, 252))
    da.text((48, 13), "FULL EPISODE 1 LINKED BELOW", font=f_arrow, fill=(125, 211, 252))
    np.save(CARDS_DIR / "cta_arrow.npy", np.asarray(arr, dtype=np.uint8))

    # 5. Pre-render every kinetic caption strip into one stacked numpy array (N, CAP_H, CAP_W, 3)
    cap_events = tl["kinetic_captions"]
    strips = np.zeros((len(cap_events), CAP_H, CAP_W, 3), dtype=np.uint8)
    for idx, ev in enumerate(cap_events):
        accent = MODES[ev["mode"]][1]
        words = ev["words"]
        active = ev["active_idx"]

        im = Image.new("RGB", (CAP_W, CAP_H), (15, 18, 25))
        dr = ImageDraw.Draw(im)

        # Measure words to wrap cleanly into 1 or 2 centered lines if needed
        gap = 14
        pad_x = 12
        lines = []
        cur_line = []
        cur_w = 0
        for wi, word in enumerate(words):
            ww = int(round(dr.textlength(word, font=f_cap)))
            add_w = ww + (gap if cur_line else 0)
            if cur_line and cur_w + add_w > CAP_W - 64:
                lines.append(cur_line)
                cur_line = [(wi, word, ww)]
                cur_w = ww
            else:
                cur_line.append((wi, word, ww))
                cur_w += add_w
        if cur_line:
            lines.append(cur_line)

        line_h = 52
        total_h = len(lines) * line_h
        start_y = (CAP_H - total_h) // 2

        # Draw sleek pill behind caption block
        max_lw = max(sum(w for _, _, w in ln) + gap * (len(ln) - 1) for ln in lines)
        bx0 = max(8, (CAP_W - max_lw) // 2 - 26)
        bx1 = min(CAP_W - 8, (CAP_W + max_lw) // 2 + 26)
        by0 = max(4, start_y - 10)
        by1 = min(CAP_H - 4, start_y + total_h + 10)
        dr.rounded_rectangle([bx0, by0, bx1, by1], radius=16, fill=(22, 26, 36), outline=(45, 53, 72), width=2)

        for li, ln in enumerate(lines):
            lw = sum(w for _, _, w in ln) + gap * (len(ln) - 1)
            x = (CAP_W - lw) // 2
            y = start_y + li * line_h
            for wi, word, ww in ln:
                if wi == active:
                    dr.rounded_rectangle([x - pad_x + 2, y - 3, x + ww + pad_x - 2, y + 48], radius=10, fill=accent)
                    dr.text((x, y - 2), word, font=f_cap, fill=(15, 18, 25))
                else:
                    dr.text((x, y - 2), word, font=f_cap, fill=(241, 245, 249))
                x += ww + gap

        strips[idx] = np.asarray(im, dtype=np.uint8)

    np.save(CARDS_DIR / "kinetic_strips.npy", strips)

    # 6. Pre-render tiny crisp bitmap glyphs for live altitude / kill readout at (636, 200)
    f_val = ImageFont.truetype(FONT_PATH, 17, index=0)
    glyph_chars = "0123456789,px/ KILS"
    glyphs = {}
    for ch in glyph_chars:
        gw = max(6, int(round(ImageDraw.Draw(Image.new("L", (40, 24))).textlength(ch, font=f_val))) + 1)
        gim = Image.new("L", (gw, 24), 0)
        ImageDraw.Draw(gim).text((0, 0), ch, font=f_val, fill=255)
        glyphs[ch] = np.asarray(gim, dtype=np.uint8)
    np.savez(CARDS_DIR / "val_glyphs.npz", **glyphs)

    print(f"[{speaker}] Built 1080x1920 Short cards + {len(cap_events)} kinetic caption strips in {CARDS_DIR}")


def render_grid_short(obs):
    from experiments.train_screen import block_map, enemy_list

    shown = obs["map"]
    rows, cols = shown.shape[1], shown.shape[2]
    out = np.full((rows * TILE, cols * TILE, 3), 18, np.uint8)
    out[::TILE, :] = (42, 48, 62)
    out[:, ::TILE] = (42, 48, 62)
    for r in range(rows):
        y0, y1 = r * TILE + 1, (r + 1) * TILE
        for c in range(cols):
            color = None
            for layer_i in range(5):
                if shown[layer_i, r, c] > 0.5:
                    color = MAP_COLOURS[layer_i]
            if color is not None:
                out[y0:y1, c * TILE + 1:(c + 1) * TILE] = color
            if shown.shape[0] > 9 and shown[9, r, c] > 0.5:
                cy, cx = r * TILE + TILE // 2, c * TILE + TILE // 2
                out[cy - 3:cy + 3, cx - 5:cx + 5] = (250, 220, 60)
    pt, pl = block_map.PIT_ROW * TILE, block_map.PIT_COLUMN * TILE
    out[pt + 5:pt + TILE - 5, pl + 6:pl + TILE - 5] = (255, 255, 255)
    if "entities" in obs:
        half_x = max(3, int(enemy_list.HIT_ACROSS / 2 / 16 * TILE))
        half_y = max(4, int(enemy_list.HIT_DOWN / 2 / 16 * TILE))
        for present, across, down, _vx, _vy, is_heart, _is_hostile in np.asarray(obs["entities"]):
            if present < 0.5:
                continue
            x = int(pl + TILE / 2 + across * 128 / 16 * TILE) % (cols * TILE)
            y = int(pt + TILE / 2 + down * 120 / 16 * TILE)
            col = (40, 230, 80) if is_heart > 0.5 else (245, 55, 55)
            y0, y1 = max(0, y - half_y), min(rows * TILE, y + half_y)
            x0, x1 = max(0, x - half_x), min(cols * TILE, x + half_x)
            if y1 - y0 >= 4 and x1 - x0 >= 4:
                out[y0:y0 + 2, x0:x1] = col
                out[y1 - 2:y1, x0:x1] = col
                out[y0:y1, x0:x0 + 2] = col
                out[y0:y1, x1 - 2:x1] = col
    return out


class ShortCompositor:
    def __init__(self, tl: dict, mode_key: str):
        self.bg = np.load(CARDS_DIR / f"bg_{mode_key}.npy")
        self.accent = MODES[mode_key][1]
        self.radar_normal = np.load(CARDS_DIR / "radar_normal.npy")
        self.radar_sideroom = np.load(CARDS_DIR / "radar_sideroom.npy")
        self.cta_box = np.load(CARDS_DIR / "cta_box.npy")
        self.cta_arrow = np.load(CARDS_DIR / "cta_arrow.npy")
        self.strips = np.load(CARDS_DIR / "kinetic_strips.npy")
        self.glyphs = dict(np.load(CARDS_DIR / "val_glyphs.npz"))
        self.cap_events = tl["kinetic_captions"]
        self.cta_show_s = float(tl["cta_show_s"])
        self._cap_cursor = 0

    def _draw_val_text(self, canvas: np.ndarray, text: str, x0: int, y0: int, color):
        x = x0
        col = np.array(color, dtype=np.float32)
        for ch in text:
            g = self.glyphs.get(ch)
            if g is None:
                continue
            gh, gw = g.shape
            if x + gw > W - 20:
                break
            alpha = (g.astype(np.float32) / 255.0)[:, :, None]
            roi = canvas[y0:y0 + gh, x:x + gw].astype(np.float32)
            canvas[y0:y0 + gh, x:x + gw] = (roi * (1.0 - alpha) + col * alpha).astype(np.uint8)
            x += gw

    def _find_caption_strip(self, gt: float):
        evs = self.cap_events
        n = len(evs)
        c = self._cap_cursor
        while c < n and evs[c]["end"] < gt:
            c += 1
        while c > 0 and evs[c - 1]["end"] >= gt:
            c -= 1
        self._cap_cursor = c
        if c < n and evs[c]["start"] <= gt <= evs[c]["end"]:
            return self.strips[c]
        return None

    def compose(self, game_rgb, grid_rgb, side_room_active: bool, meter_val: int, meter_max: int, meter_text: str, health: int, global_t: float):
        canvas = self.bg.copy()

        # NES gameplay (720x672) & AI 18x16 grid (384x432)
        canvas[GAME_Y0:GAME_Y0 + 672, GAME_X0:GAME_X0 + 720] = game_rgb
        canvas[GRID_Y0:GRID_Y0 + 432, GRID_X0:GRID_X0 + 384] = grid_rgb

        # Progress meter bar + live readout
        fill = int(min(1.0, max(0.0, meter_val / max(1, meter_max))) * 466)
        if fill > 0:
            canvas[205:219, 153:153 + fill] = self.accent
        self._draw_val_text(canvas, meter_text, 634, 199, self.accent)

        # 7 HP pips (highlight critical 1 HP in crimson!)
        hp_col = (244, 63, 94) if health == 1 else (52, 211, 153)
        for hp in range(7):
            hx = 804 + hp * 28
            canvas[202:222, hx:hx + 22] = hp_col if hp < health else (65, 30, 38)

        # Live Radar Mode box
        rb = self.radar_sideroom if side_room_active else self.radar_normal
        canvas[RADAR_BOX_Y0:RADAR_BOX_Y0 + RADAR_BOX_H, RADAR_BOX_X0:RADAR_BOX_X0 + RADAR_BOX_W] = rb

        # Kinetic captions strip
        strip = self._find_caption_strip(global_t)
        if strip is not None:
            canvas[CAP_Y0:CAP_Y0 + CAP_H, CAP_X0:CAP_X0 + CAP_W] = strip

        # Final CTA highlight & bottom-left pointer arrow
        if global_t >= self.cta_show_s:
            canvas[CTA_BOX_Y0:CTA_BOX_Y0 + CTA_BOX_H, CTA_BOX_X0:CTA_BOX_X0 + CTA_BOX_W] = self.cta_box
            # Gentle vertical bob on the bottom-left arrow pill (+-4px @ 2Hz)
            bob = int(round(4.0 * np.sin((global_t - self.cta_show_s) * 2.0 * np.pi * 1.6)))
            ay0 = ARROW_Y0 + bob
            canvas[ay0:ay0 + ARROW_H, ARROW_X0:ARROW_X0 + ARROW_W] = self.cta_arrow

        return canvas


def _open_pipe(fps: float, out_mp4: Path):
    return subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-crf", "17",
        "-an", str(out_mp4),
    ], stdin=subprocess.PIPE)


def _emit_hold(pipe, snd_f, fn, n_frames, fps, gframe_box, spf, speakers):
    silence = np.zeros((spf, speakers), dtype="<i2").tobytes()
    for _ in range(n_frames):
        gt = gframe_box[0] / fps
        pipe.stdin.write(fn(gt).tobytes())
        snd_f.write(silence)
        gframe_box[0] += 1


def render_seg1(speaker: str):
    sys.path.insert(0, str(REPO_DIR))
    import yaml
    from stable_baselines3 import PPO
    from experiments.runs import find_run
    from experiments.train_gym.env import GymEnv
    from experiments.train_screen import enemy_list
    from experiments.train_screen.preview_views import enlarged

    sp_dir = RUNS_DIR / speaker
    tl = json.loads((sp_dir / "short_timeline.json").read_text())
    seg_tl = tl["segments"]["seg1"]

    run_dir = find_run("050")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = PPO.load(run_dir / "model.zip", device="cpu")
    cfg = dict(saved, starts=dict(saved["starts"], true_start_share=1.0))

    env = GymEnv(cfg)
    fps = env.emulator.frame_rate()
    srate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    spf = int(round(srate / fps))
    seg_dir = sp_dir / "segments_short"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "audio_meta.json").write_text(json.dumps({"fps": fps, "sound_rate": srate, "speakers": speakers}))

    pipe = _open_pipe(fps, seg_dir / "seg1.video.mp4")
    snd_f = open(seg_dir / "seg1.sound.raw", "wb")
    gframe = [0]

    try:
        for seed, mode_key, end_s, max_val in [
            (205, "gym_climb", seg_tl["climb_end_s"], 480),
            (214, "gym_nose", seg_tl["end_s"], 8),
        ]:
            comp = ShortCompositor(tl, mode_key)
            model.set_random_seed(seed)
            obs, _ = env.reset(seed=seed)
            cur_grid = [render_grid_short(obs)]
            cur_sr = [bool(obs["numbers"][9] > 0.5)]
            last_game = [None]
            best_v = [0]
            orig_step = env.emulator.step
            target_f = int(round(end_s * fps))

            def wrapped_step(buttons=(), frames=1):
                for _ in range(frames):
                    orig_step(buttons, 1)
                    if gframe[0] >= target_f:
                        continue
                    game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), 3)
                    last_game[0] = game
                    if mode_key == "gym_nose":
                        best_v[0] = max(best_v[0], int(env.kills))
                        m_txt = f"{best_v[0]}/8 KILLS"
                    else:
                        best_v[0] = max(best_v[0], max(0, int(env.altitude(env.reading) - 70)))
                        m_txt = f"{best_v[0]:,} px"
                    frame = comp.compose(game, cur_grid[0], cur_sr[0], best_v[0], max_val, m_txt, env.reading.health, gframe[0] / fps)
                    pipe.stdin.write(frame.tobytes())
                    snd_f.write(env.emulator.audio().astype("<i2").tobytes())
                    gframe[0] += 1

            env.emulator.step = wrapped_step
            try:
                while gframe[0] < target_f:
                    action, _ = model.predict(obs, deterministic=False)
                    obs, _, d1, d2, _ = env.step(action)
                    cur_grid[0] = render_grid_short(obs)
                    cur_sr[0] = bool(obs["numbers"][9] > 0.5)
                    if d1 or d2:
                        break
            finally:
                env.emulator.step = orig_step

            rem = target_f - gframe[0]
            if rem > 0 and last_game[0] is not None:
                hp_now = env.reading.health
                end_val = max_val if mode_key == "gym_nose" else best_v[0]
                end_txt = "8/8 KILLS" if mode_key == "gym_nose" else f"{best_v[0]:,} px"
                _emit_hold(
                    pipe, snd_f,
                    lambda gt: comp.compose(last_game[0], cur_grid[0], cur_sr[0], end_val, max_val, end_txt, hp_now, gt),
                    rem, fps, gframe, spf, speakers,
                )
    finally:
        env.close()
        snd_f.close()
        pipe.stdin.close()
        pipe.wait()
    print(f"[{speaker}] seg1 rendered ({gframe[0]} frames)")


def render_seg2(speaker: str):
    """Render all 3 Stage 1 Blind highlights (screen-wrap, door trap w/ grounded hold, 2000px 1HP cliffhanger) in one pass."""
    sys.path.insert(0, str(REPO_DIR))
    import yaml
    from stable_baselines3 import PPO
    from experiments.play_real import stage_env
    from experiments.runs import find_run
    from experiments.train_screen import enemy_list
    from experiments.train_screen.preview_views import enlarged

    sp_dir = RUNS_DIR / speaker
    tl = json.loads((sp_dir / "short_timeline.json").read_text())
    seg_tl = tl["segments"]["seg2"]
    clips = seg_tl["clips"]

    run_dir = find_run("050")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = PPO.load(run_dir / "model.zip", device="cpu")
    env, _ = stage_env(dict(saved, judge_stage=1))
    fps = env.emulator.frame_rate()
    srate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    spf = int(round(srate / fps))
    seg_dir = sp_dir / "segments_short"

    comp = ShortCompositor(tl, "stage1")
    pipe = _open_pipe(fps, seg_dir / "seg2.video.mp4")
    snd_f = open(seg_dir / "seg2.sound.raw", "wb")

    # Prepare frame windows for each clip
    clip_specs = []
    for cl in clips:
        clip_specs.append({
            "name": cl["name"],
            "g_start": int(round(cl["global_start_s"] * fps)),
            "g_end": int(round(cl["global_end_s"] * fps)),
            "r_start": int(round(cl["raw_start_s"] * fps)),
            "freezes": [(int(round(f["raw_s"] * fps)), int(round(f["hold_s"] * fps))) for f in cl["freezes"]],
            "fired": set(),
        })

    gframe = [clip_specs[0]["g_start"]]
    final_g_end = clip_specs[-1]["g_end"]
    raw_f = [0]
    cur_ci = [0]

    try:
        model.set_random_seed(111)
        obs, _ = env.reset(seed=111)
        cur_grid = [render_grid_short(obs)]
        cur_sr = [bool(obs["numbers"][9] > 0.5)]
        last_game = [None]
        best_h = [0]
        orig_step = env.emulator.step

        def wrapped_step(buttons=(), frames=1):
            for _ in range(frames):
                orig_step(buttons, 1)
                rf = raw_f[0]
                raw_f[0] += 1
                best_h[0] = max(best_h[0], int(env.best_altitude - env.first_altitude))

                ci = cur_ci[0]
                if ci >= len(clip_specs):
                    continue
                cs = clip_specs[ci]

                if rf < cs["r_start"]:
                    continue

                if gframe[0] >= cs["g_end"]:
                    cur_ci[0] += 1
                    continue

                game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), 3)
                last_game[0] = game
                hp_now = env.reading.health
                m_txt = f"{best_h[0]:,} px"

                for f_idx, (trig_rf, hold_nf) in enumerate(cs["freezes"]):
                    if f_idx not in cs["fired"] and rf >= trig_rf and hold_nf > 0:
                        cs["fired"].add(f_idx)
                        n_do = min(hold_nf, cs["g_end"] - gframe[0])
                        _emit_hold(
                            pipe, snd_f,
                            lambda gt: comp.compose(game, cur_grid[0], cur_sr[0], best_h[0], 2635, m_txt, hp_now, gt),
                            n_do, fps, gframe, spf, speakers,
                        )

                if gframe[0] >= cs["g_end"]:
                    cur_ci[0] += 1
                    continue

                frame = comp.compose(game, cur_grid[0], cur_sr[0], best_h[0], 2635, m_txt, hp_now, gframe[0] / fps)
                pipe.stdin.write(frame.tobytes())
                snd_f.write(env.emulator.audio().astype("<i2").tobytes())
                gframe[0] += 1

                if gframe[0] >= cs["g_end"]:
                    cur_ci[0] += 1

        env.emulator.step = wrapped_step
        try:
            while cur_ci[0] < len(clip_specs):
                action, _ = model.predict(obs, deterministic=False)
                obs, _, d1, d2, _ = env.step(action)
                cur_grid[0] = render_grid_short(obs)
                cur_sr[0] = bool(obs["numbers"][9] > 0.5)
                if d1 or d2:
                    break
        finally:
            env.emulator.step = orig_step

        rem = final_g_end - gframe[0]
        if rem > 0 and last_game[0] is not None:
            hp_now = env.reading.health
            m_txt = f"{best_h[0]:,} px"
            _emit_hold(
                pipe, snd_f,
                lambda gt: comp.compose(last_game[0], cur_grid[0], cur_sr[0], best_h[0], 2635, m_txt, hp_now, gt),
                rem, fps, gframe, spf, speakers,
            )
    finally:
        env.close()
        snd_f.close()
        pipe.stdin.close()
        pipe.wait()
    print(f"[{speaker}] seg2 rendered ({gframe[0] - clip_specs[0]['g_start']} frames across 3 Stage 1 clips)")


def render_seg3(speaker: str):
    """Render Stage 2 Blind tease + CTA overlay."""
    sys.path.insert(0, str(REPO_DIR))
    import yaml
    from stable_baselines3 import PPO
    from experiments.play_real import stage_env
    from experiments.runs import find_run
    from experiments.train_screen import enemy_list
    from experiments.train_screen.preview_views import enlarged

    sp_dir = RUNS_DIR / speaker
    tl = json.loads((sp_dir / "short_timeline.json").read_text())
    seg_tl = tl["segments"]["seg3"]

    run_dir = find_run("050")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = PPO.load(run_dir / "model.zip", device="cpu")
    env, _ = stage_env(dict(saved, judge_stage=2))
    fps = env.emulator.frame_rate()
    srate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    spf = int(round(srate / fps))
    seg_dir = sp_dir / "segments_short"

    comp = ShortCompositor(tl, "stage2")
    pipe = _open_pipe(fps, seg_dir / "seg3.video.mp4")
    snd_f = open(seg_dir / "seg3.sound.raw", "wb")

    g_start = int(round(seg_tl["start_s"] * fps))
    g_end = int(round(seg_tl["end_s"] * fps))
    r_start = int(round(seg_tl["raw_start_s"] * fps))
    gframe = [g_start]
    raw_f = [0]

    try:
        model.set_random_seed(100)
        obs, _ = env.reset(seed=100)
        cur_grid = [render_grid_short(obs)]
        cur_sr = [bool(obs["numbers"][9] > 0.5)]
        last_game = [None]
        best_h = [0]
        orig_step = env.emulator.step

        def wrapped_step(buttons=(), frames=1):
            for _ in range(frames):
                orig_step(buttons, 1)
                rf = raw_f[0]
                raw_f[0] += 1
                best_h[0] = max(best_h[0], int(env.best_altitude - env.first_altitude))
                if rf < r_start or gframe[0] >= g_end:
                    continue
                game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), 3)
                last_game[0] = game
                m_txt = f"{best_h[0]:,} px"
                frame = comp.compose(game, cur_grid[0], cur_sr[0], best_h[0], 3360, m_txt, env.reading.health, gframe[0] / fps)
                pipe.stdin.write(frame.tobytes())
                snd_f.write(env.emulator.audio().astype("<i2").tobytes())
                gframe[0] += 1

        env.emulator.step = wrapped_step
        try:
            while gframe[0] < g_end:
                action, _ = model.predict(obs, deterministic=False)
                obs, _, d1, d2, _ = env.step(action)
                cur_grid[0] = render_grid_short(obs)
                cur_sr[0] = bool(obs["numbers"][9] > 0.5)
                if d1 or d2:
                    break
        finally:
            env.emulator.step = orig_step

        rem = g_end - gframe[0]
        if rem > 0 and last_game[0] is not None:
            hp_now = env.reading.health
            m_txt = f"{best_h[0]:,} px"
            _emit_hold(
                pipe, snd_f,
                lambda gt: comp.compose(last_game[0], cur_grid[0], cur_sr[0], best_h[0], 3360, m_txt, hp_now, gt),
                rem, fps, gframe, spf, speakers,
            )
    finally:
        env.close()
        snd_f.close()
        pipe.stdin.close()
        pipe.wait()
    print(f"[{speaker}] seg3 rendered ({gframe[0] - g_start} frames)")


def mux_short(speaker: str):
    sys.path.insert(0, str(TOOLS_DIR))
    import soundfile as sf
    import mastering

    SR = mastering.SR
    sp_dir = RUNS_DIR / speaker
    seg_dir = sp_dir / "segments_short"
    tl = json.loads((sp_dir / "short_timeline.json").read_text())
    meta = json.loads((seg_dir / "audio_meta.json").read_text())
    srate, speakers = meta["sound_rate"], meta["speakers"]

    concat_txt = seg_dir / "concat.txt"
    concat_txt.write_text(
        f"file '{seg_dir / 'seg1.video.mp4'}'\n"
        f"file '{seg_dir / 'seg2.video.mp4'}'\n"
        f"file '{seg_dir / 'seg3.video.mp4'}'\n"
    )
    merged_vid = seg_dir / "merged.video.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", str(merged_vid),
    ], check=True)

    total_dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(merged_vid),
    ]).decode().strip())
    total_samples = int(round(total_dur * SR))

    merged_raw = seg_dir / "merged.sound.raw"
    with open(merged_raw, "wb") as out_f:
        for name in ("seg1.sound.raw", "seg2.sound.raw", "seg3.sound.raw"):
            out_f.write((seg_dir / name).read_bytes())

    game_stem = sp_dir / "game.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "s16le", "-ar", f"{int(round(srate))}", "-ac", f"{int(speakers)}", "-i", str(merged_raw),
        "-ar", str(SR), "-ac", "2", str(game_stem),
    ], check=True)

    game_audio, _ = sf.read(str(game_stem), dtype="float32")
    if len(game_audio) < total_samples:
        game_audio = np.vstack([game_audio, np.zeros((total_samples - len(game_audio), 2), np.float32)])
    else:
        game_audio = game_audio[:total_samples]

    voice_bus = mastering.make_room_tone_48k(total_samples, level_db=-56.0, seed=77)
    duck_mask = np.zeros(total_samples, np.float32)
    lookahead = int(0.180 * SR)
    release = int(0.240 * SR)

    for cue in tl["cues"]:
        clip, _ = sf.read(str(cue["wav"]), dtype="float32")
        if clip.ndim == 1:
            clip = np.column_stack([clip, clip])
        s0 = int(round(cue["start"] * SR))
        s1 = min(total_samples, s0 + len(clip))
        if s1 > s0:
            voice_bus[s0:s1] += clip[:s1 - s0]
            words = cue.get("words", [])
            if words:
                w_start = int(round((cue["start"] + words[0]["start"]) * SR))
                w_end = int(round((cue["start"] + words[-1]["end"]) * SR))
                m0 = max(0, min(s0, w_start) - lookahead)
                m1 = min(total_samples, max(s1, w_end) + release)
            else:
                m0 = max(0, s0 - lookahead)
                m1 = min(total_samples, s1 + release)
            duck_mask[m0:m1] = 1.0

    voice_stem = sp_dir / "voice.wav"
    sf.write(str(voice_stem), np.clip(voice_bus, -0.98, 0.98), SR, subtype="PCM_16")

    k_len = int(0.240 * SR)
    kern = np.hanning(k_len).astype(np.float32)
    kern /= kern.sum()
    smooth_duck = np.convolve(duck_mask, kern, mode="same")
    game_gain = (0.38 * (1.0 - smooth_duck) + 0.10 * smooth_duck)[:, None]

    premix = game_audio * game_gain + voice_bus
    end_fn = int(0.55 * SR)
    premix[-end_fn:] *= np.linspace(1.0, 0.0, end_fn, dtype=np.float32)[:, None]

    premix_path = seg_dir / "premix_48k.wav"
    sf.write(str(premix_path), np.clip(premix, -0.98, 0.98), SR, subtype="PCM_16")

    master_stem = sp_dir / "master.wav"
    ln_stats = mastering.two_pass_loudnorm(premix_path, master_stem, target_i=-14.0, target_tp=-2.4, target_lra=11.0)

    srt_path = sp_dir / "captions.srt"
    SHORT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = SHORT_DIR / "kid-icarus-ep1-short.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(merged_vid),
        "-i", str(master_stem),
        "-i", str(srt_path),
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)
    shutil.copy2(srt_path, SHORT_DIR / "captions.srt")
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[{speaker}] SHORT COMPLETE: {out_mp4} ({mb:.2f} MB, {total_dur:.2f}s, input_LUFS={ln_stats['input_i']} -> -14.0 LUFS)")


def main():
    mode = sys.argv[1]
    speaker = sys.argv[2] if len(sys.argv) > 2 else "kokoro_v2"
    if mode == "timeline":
        build_timeline(speaker)
    elif mode == "cards":
        build_cards(speaker)
    elif mode == "seg1":
        render_seg1(speaker)
    elif mode == "seg2":
        render_seg2(speaker)
    elif mode == "seg3":
        render_seg3(speaker)
    elif mode == "mux":
        mux_short(speaker)
    else:
        raise SystemExit(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
