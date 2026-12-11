"""Episode 2 YouTube Short renderer (1080x1920, 9:16, 60.1 fps).

Reuses the deterministic 1.0x NES captures, isolated SFX library, Stage 1 music bed, and 864-run failure wall
from ../videos/episode-02-eight-blind-clears/ and composites a native vertical Short:
  1. Cold open on the four-Specknose swarm death (death15)
  2. Rapid-fire 3x4 vertical death wall -> zoom out across all 864 failed blind runs
  3. 2x4 vertical grid of all eight blind Stage 1 clears exiting on the exact same frame (FINISHED!)
  4. Dimmed 864-run closing card + animated vector CTA pointer to Full Episode 2

Subcommands (run from repo/):
    venv/bin/python tools/video/render_ep2_short.py timeline [voice=qwen_am_fenrir]
    uv run --with pillow --with numpy python3 tools/video/render_ep2_short.py cards
    venv/bin/python tools/video/render_ep2_short.py render [workers=14] [at=T1,T2,...]
    uv run --with numpy --with scipy --with soundfile --with pedalboard python3 tools/video/render_ep2_short.py mux
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import time

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parent.parent
EP2_DIR = Path(os.environ.get("KID_ICARUS_EP2_DIR", REPO.parent / "videos" / "episode-02-eight-blind-clears"))
OUT = Path(os.environ.get("KID_ICARUS_SHORT2_DIR", REPO.parent / "videos" / "short-02-eight-blind-clears"))
CLIPS = EP2_DIR / "clips"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TOOLS_DIR))

import numpy as np

W, H = 1080, 1920
NES_W, NES_H = 240, 224
FONT_PATH = "/System/Library/Fonts/Avenir Next.ttc"

# Compact top header (clears top 136px Shorts status bar)
HDR_Y0, HDR_Y1 = 136, 212
# Kinetic captions safe band (clears x>=930 right buttons & y>=1602 bottom chrome)
CAP_X0, CAP_Y0, CAP_W, CAP_H = 56, 1472, 864, 118
# Related Video animated CTA pointer pill (bottom-left above YouTube's Related Video link)
ARROW_X0, ARROW_Y0, ARROW_W, ARROW_H = 56, 1612, 430, 56

# Cold open centered gameplay box (x1 = 924 < 930 right buttons)
COLD_RECT = (156.0, 368.0, 768.0, 717.0)
# Rapid death wall: 3 cols x 4 rows inside x=56..920, y=236..1452 (each tile 276x258)
DEATH_COLS, DEATH_ROWS = 3, 4
DEATH_CLIPS = [
    ("fall1", 1.15, 0.20),
    ("death01", 0.90, 0.16),
    ("death26", 0.72, 0.14),
    ("death05", 0.58, 0.12),
    ("death10", 0.48, 0.12),
    ("death38", 0.42, 0.10),
    ("death14", 0.38, 0.10),
    ("death02", 0.35, 0.10),
    ("death31", 0.32, 0.10),
    ("death19", 0.30, 0.10),
    ("death42", 0.28, 0.10),
    ("death15", 0.35, 0.15),
]
DEATH_CENTER_RECT = (196.0, 480.0, 688.0, 642.0)

# Full 864-run vertical mosaic: 24 cols x 36 rows = 864 cells!
WALL_COLS, WALL_ROWS = 24, 36
WALL_CW = W / WALL_COLS                    # 45.0 px
WALL_CH = WALL_CW * NES_H / NES_W          # 42.0 px
WALL_H_FULL = WALL_ROWS * WALL_CH          # 1512 px centered vertically
WALL_Y_FULL = (H - WALL_H_FULL) / 2.0      # 204 px
WALL_S0 = min(W / (DEATH_COLS * WALL_CW), H / (DEATH_ROWS * WALL_CH))  # zoom factor where 3x4 fills screen

# 2x4 vertical clear grid: centered horizontally AND clear of x>=930 right buttons
CLEAR_ORDER = [f"clear{i}" for i in range(1, 9)]
GRID_COLS, GRID_ROWS = 2, 4
GRID_TW, GRID_TH = 320, 299
GRID_GX, GRID_GY = 16, 12
GRID_X0 = (W - (GRID_COLS * GRID_TW + (GRID_COLS - 1) * GRID_GX)) // 2   # 212..868
GRID_Y0 = 228                                                             # 228..1460

GAME_GAIN = 2.2
OTHER_TILE_SFX = 0.22

MODES = {
    "warn": ("BLIND REAL STAGE 1", (251, 146, 60)),
    "wall": ("95% OF BLIND RUNS", (251, 146, 60)),
    "stage1": ("8 BLIND STAGE 1 CLEARS", (52, 211, 153)),
    "gym_climb": ("0% REAL GAME IN TRAINING", (56, 189, 248)),
}


def smooth(u):
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return u * u * (3.0 - 2.0 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def _clip_meta(name):
    return json.loads((CLIPS / f"{name}.json").read_text())


def clear_marks(name):
    """Find top-door transition, corridor arrival, and synchronized exit frame for a Stage 1 clear."""
    m = _clip_meta(name)
    arr = np.load(CLIPS / f"{name}.npy", mmap_mode="r")
    e = m["end_frame"]
    door = next(i for i in range(e - 450, e) if np.asarray(arr[i]).max() < 20)
    corridor = next(i for i in range(door, e) if np.asarray(arr[i]).max() >= 20)
    xs = [r[0] for r in m["readings"]]
    lockstep = next(i for i in range(corridor + 30, e) if xs[i] >= 226)
    exit_ = next(i for i in range(lockstep, e) if xs[i] >= 250)
    return {"door": door, "corridor": corridor, "exit": exit_, "end": e}


def death_cell_rc(j):
    """Map index 0..11 into the center 3x4 block of the 24x36 vertical wall."""
    c0 = (WALL_COLS - DEATH_COLS) // 2
    r0 = (WALL_ROWS - DEATH_ROWS) // 2
    return c0 + (j % DEATH_COLS), r0 + (j // DEATH_COLS)


def wall_rect(cc, rr, s):
    """Screen rect of a wall cell at zoom s (s=1: full 24x36 wall centered; s=WALL_S0: 3x4 block fills frame symmetrically)."""
    c0 = (WALL_COLS - DEATH_COLS) // 2
    r0 = (WALL_ROWS - DEATH_ROWS) // 2
    u = 0.0 if WALL_S0 <= 1.0 else max(0.0, min(1.0, (s - 1.0) / (WALL_S0 - 1.0)))
    cx_cell = lerp(WALL_COLS / 2.0, c0 + DEATH_COLS / 2.0, u)
    cy_cell = lerp(WALL_ROWS / 2.0, r0 + DEATH_ROWS / 2.0, u)
    bw, bh = WALL_CW * s, WALL_CH * s
    x = W / 2.0 + (cc - cx_cell) * bw
    y = H / 2.0 + (rr - cy_cell) * bh
    return x, y, bw, bh


def clear_cell_rect(i):
    col, row = i % GRID_COLS, i // GRID_COLS
    return (
        float(GRID_X0 + col * (GRID_TW + GRID_GX)),
        float(GRID_Y0 + row * (GRID_TH + GRID_GY)),
        float(GRID_TW),
        float(GRID_TH),
    )


def _clean_word(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _align_display_words(display_text, whisper_words, dur):
    """Map display_text tokens cleanly to Whisper word timestamps."""
    dwords = display_text.split()
    if not whisper_words:
        step = dur / max(1, len(dwords))
        return [{"text": w, "start": round(i * step, 3), "end": round((i + 1) * step, 3)} for i, w in enumerate(dwords)]
    # Proportional interpolation when counts differ (e.g. '864' vs 'eight hundred sixty-four' or em-dash)
    if len(dwords) == len(whisper_words):
        return [
            {"text": dw, "start": round(float(ww["start"]), 3), "end": round(float(ww["end"]), 3)}
            for dw, ww in zip(dwords, whisper_words)
        ]
    # Walk both lists greedily by normalized match with linear fallback
    out = []
    n_d, n_w = len(dwords), len(whisper_words)
    wi = 0
    for di, dw in enumerate(dwords):
        cd = _clean_word(dw)
        if not cd:
            prev_end = out[-1]["end"] if out else 0.0
            out.append({"text": dw, "start": prev_end, "end": round(min(dur, prev_end + 0.08), 3)})
            continue
        matched = None
        for k in range(wi, min(n_w, wi + 4)):
            cw = _clean_word(whisper_words[k]["word"])
            if cw and (cw == cd or (len(cd) >= 3 and cw.startswith(cd[:3]))):
                matched = k
                break
        if matched is not None:
            s = float(whisper_words[matched]["start"])
            e = float(whisper_words[matched]["end"])
            wi = matched + 1
        else:
            frac0 = di / max(1, n_d)
            frac1 = (di + 1) / max(1, n_d)
            t0 = float(whisper_words[0]["start"])
            t1 = float(whisper_words[-1]["end"])
            s = t0 + (t1 - t0) * frac0
            e = t0 + (t1 - t0) * frac1
            if out and s < out[-1]["end"]:
                s = out[-1]["end"]
                e = max(s + 0.08, e)
        out.append({"text": dw, "start": round(min(dur, s), 3), "end": round(min(dur, max(s + 0.06, e)), 3)})
    return out


def _build_kinetic_chunks(voice_cues):
    """Split each cue into punchy 3-4 word display chunks with per-word highlight intervals."""
    events = []
    for cue in voice_cues:
        mode = cue["mode"]
        c_start = cue["start"]
        words = cue["aligned_words"]
        chunks = []
        cur = []
        for w in words:
            cur.append(w)
            punct = w["text"].endswith((".", "!", "?", ",", ";", ":", "—"))
            if len(cur) >= 4 or (punct and len(cur) >= 2):
                chunks.append(cur)
                cur = []
        if cur:
            if chunks and len(cur) == 1 and len(chunks[-1]) <= 3:
                chunks[-1].extend(cur)
            else:
                chunks.append(cur)
        for chunk in chunks:
            texts = [w["text"] for w in chunk]
            for idx, w in enumerate(chunk):
                t0 = c_start + w["start"]
                if idx + 1 < len(chunk):
                    t1 = c_start + chunk[idx + 1]["start"]
                else:
                    t1 = c_start + w["end"] + 0.16
                if t1 <= t0 + 0.02:
                    t1 = t0 + 0.08
                events.append({
                    "start": round(t0, 3),
                    "end": round(t1, 3),
                    "mode": mode,
                    "words": texts,
                    "active_idx": idx,
                })
    # Clamp overlaps
    for i in range(len(events) - 1):
        if events[i]["end"] > events[i + 1]["start"]:
            events[i]["end"] = events[i + 1]["start"]
    return events


def _srt_time(s):
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def cmd_timeline(opts):
    voice_run = opts.get("voice", "qwen_am_fenrir")
    voice_path = OUT / "voice" / "runs" / voice_run / "cues_verified.json"
    voice = json.loads(voice_path.read_text())
    cues = {c["id"]: c for c in voice}
    fps = _clip_meta("clear1")["fps"]
    dur = {k: float(c["verification"]["duration_s"]) for k, c in cues.items()}

    # Act 1: Cold open (death15 4-Specknose swarm) + 01_hook
    t_hook = 0.25
    act1_end = round(t_hook + dur["01_hook"] + 0.35, 3)

    # Act 2: 12 rapid-fire deaths into 3x4 wall -> 864-run zoom-out
    act2_t = act1_end
    t_brutal = round(act2_t + 0.15, 3)
    clips2 = []
    t2 = act2_t
    for j, (name, play, hold) in enumerate(DEATH_CLIPS):
        m = _clip_meta(name)
        freeze = m["end_frame"] - 2 if name.startswith("fall") else m["end_frame"] + 3
        clips2.append({
            "clip": name, "start_t": round(t2, 3), "play": play, "hold": hold,
            "freeze_f": freeze, "n_frames": m["n_frames"], "cell": j, "land_t": round(t2 + play + hold, 3),
        })
        t2 += play + hold

    reveal_t = round(t2, 3)
    wall_zoom_t = round(reveal_t + 0.30, 3)
    wall_zoom_dur = 2.60
    wall_hold_end = round(max(wall_zoom_t + wall_zoom_dur + 0.85, t_brutal + dur["02_brutal"] + 0.45 + dur["03_wall"] + 0.40), 3)
    t_wall_cue = round(max(t_brutal + dur["02_brutal"] + 0.35, wall_zoom_t + 0.55), 3)
    act3_t = round(max(wall_hold_end, t_wall_cue + dur["03_wall"] + 0.45), 3)

    # Act 3: 2x4 vertical grid of all 8 blind Stage 1 clears synced to exit on one frame
    t_payoff = round(act3_t + 0.20, 3)
    marks = {n: clear_marks(n) for n in CLEAR_ORDER}
    # Give ~2.6s of pure gameplay/anticipation after 04_payoff finishes before all 8 walk out the door!
    min_climb = max(10.5, dur["04_payoff"] + 2.8)
    t_exit = round((act3_t + min_climb) * fps) / fps
    tiles = []
    for n in CLEAR_ORDER:
        mk = marks[n]
        tiles.append({
            "clip": n, "door_f": mk["door"], "exit_f": mk["exit"],
            "door_t": t_exit - (mk["exit"] - mk["door"]) / fps,
        })
    act3_end = round(t_exit + 2.65, 3)

    # Act 4: Dimmed 864-run closing card + CTA pointer
    act4_t = act3_end
    t_cta = round(act4_t + 0.35, 3)
    end_t = round(t_cta + dur["05_cta"] + 1.05, 3)

    placed_raw = [
        ("01_hook", t_hook),
        ("02_brutal", t_brutal),
        ("03_wall", t_wall_cue),
        ("04_payoff", t_payoff),
        ("05_cta", t_cta),
    ]
    voice_cues = []
    cta_arrow_t = t_cta + 2.5
    for cid, start in placed_raw:
        c = cues[cid]
        aligned = _align_display_words(c["display_text"], c["verification"]["words"], dur[cid])
        if cid == "05_cta":
            for w in aligned:
                if _clean_word(w["text"]) == "tap":
                    cta_arrow_t = round(start + max(0.0, w["start"] - 0.15), 3)
                    break
        voice_cues.append({
            "id": cid, "start": start, "end": round(start + dur[cid], 3),
            "wav": c["wav"], "duration": dur[cid], "mode": c["mode"],
            "display_text": c["display_text"], "words": c["verification"]["words"],
            "aligned_words": aligned,
        })

    kinetic = _build_kinetic_chunks(voice_cues)

    # Audio segments: continuous Stage 1 music bed + isolated NES SFX -> real Stage Clear fanfare at exit door
    segs = []
    door1_t = tiles[0]["door_t"]
    # Music bed from 0.0 to door1_t (ducking handled in mux via voice envelope!)
    segs.append({
        "kind": "file", "src": "bed.wav", "src_t0": 0.0, "dst_t0": 0.0, "dur": door1_t + 0.04,
        "env": [(0.0, 0.0), (0.04, 0.85), (door1_t - 0.02, 0.85), (door1_t + 0.04, 0.0)],
    })
    # Cold open death15 SFX
    m15 = _clip_meta("death15")
    d15_freeze = m15["end_frame"] + 3
    cold_play = min(4.2, act1_end - 0.65)
    segs.append({
        "kind": "sfx", "clip": "death15",
        "f0": max(0.0, d15_freeze - cold_play * fps),
        "f1": min(m15["n_frames"], d15_freeze + 0.30 * fps),
        "dst_t0": 0.0,
        "env": [(0.0, 0.0), (0.02, 0.9), (cold_play + 0.15, 0.9), (cold_play + 0.30, 0.0)],
    })
    # Act 2 rapid death SFX
    for c in clips2:
        f0 = c["freeze_f"] - c["play"] * fps
        f1 = min(c["n_frames"], c["freeze_f"] + 0.25 * fps)
        d = (f1 - f0) / fps
        segs.append({
            "kind": "sfx", "clip": c["clip"], "f0": f0, "f1": f1, "dst_t0": c["start_t"],
            "env": [(0.0, 0.0), (0.01, 0.95), (max(0.02, d - 0.06), 0.95), (d, 0.0)],
        })
    # Act 3 2x4 clears SFX up to top door
    for i, tile in enumerate(tiles):
        f0 = tile["exit_f"] - (t_exit - act3_t) * fps
        lvl = 1.0 if i == 0 else OTHER_TILE_SFX
        d_len = max(0.1, tile["door_t"] - act3_t)
        segs.append({
            "kind": "sfx", "clip": tile["clip"], "f0": f0, "f1": float(tile["door_f"]), "dst_t0": act3_t,
            "env": [(0.0, 0.0), (0.25, lvl), (max(0.26, d_len - 0.03), lvl), (d_len, 0.0)],
        })
    # Real NES Stage Clear fanfare from #1's door through act3_end!
    fanfare_dur = act3_end - door1_t + 0.45
    segs.append({
        "kind": "file", "src": "clips/clear1.wav", "src_t0": marks["clear1"]["door"] / fps,
        "dst_t0": door1_t, "dur": fanfare_dur,
        "env": [(0.0, 0.0), (0.02, 1.0), (max(0.1, fanfare_dur - 0.65), 1.0), (fanfare_dur, 0.0)],
    })
    # Gentle low bed under closing CTA
    cta_bed_dur = end_t - act4_t
    segs.append({
        "kind": "file", "src": "bed.wav", "src_t0": 0.0, "dst_t0": act4_t, "dur": cta_bed_dur,
        "env": [(0.0, 0.0), (0.5, 0.45), (max(0.6, cta_bed_dur - 0.85), 0.45), (cta_bed_dur, 0.0)],
    })

    wall = json.loads((EP2_DIR / "wall" / "wall.json").read_text())
    tl = {
        "fps": fps, "end_t": end_t, "act1_end": act1_end, "cold_play": cold_play, "cold_freeze_f": d15_freeze,
        "act2_t": act2_t, "act2": clips2, "reveal_t": reveal_t,
        "wall_zoom_t": wall_zoom_t, "wall_zoom_dur": wall_zoom_dur, "wall_count": 864,
        "act3_t": act3_t, "exit_t": t_exit, "act3_end": act3_end, "tiles": tiles,
        "act4_t": act4_t, "cta_arrow_t": cta_arrow_t,
        "game_segments": segs, "voice_cues": voice_cues, "kinetic_captions": kinetic,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timeline.json").write_text(json.dumps(tl, indent=1))

    # Write clean short_captions.srt
    srt_lines = []
    for idx, c in enumerate(voice_cues, 1):
        srt_lines.append(f"{idx}\n{_srt_time(c['start'])} --> {_srt_time(c['end'])}\n{c['display_text']}\n")
    (OUT / "short_captions.srt").write_text("\n".join(srt_lines))
    print(
        f"Short timeline built: {end_t:.2f}s | act1_end={act1_end:.2f}s | reveal={reveal_t:.2f}s | "
        f"wall_zoom={wall_zoom_t:.2f}s | act3={act3_t:.2f}s | exit={t_exit:.2f}s | act4={act4_t:.2f}s | "
        f"{len(kinetic)} kinetic strips"
    )


def cmd_cards(opts):
    from PIL import Image, ImageDraw, ImageFont

    def font(size, face):
        return ImageFont.truetype(FONT_PATH, size, index=face)

    tl = json.loads((OUT / "timeline.json").read_text())
    cards = OUT / "cards"
    cards.mkdir(parents=True, exist_ok=True)

    def centered(draw, text, f, cx, cy, fill, spacing=0):
        if spacing:
            widths = [draw.textlength(ch, font=f) for ch in text]
            total = sum(widths) + spacing * (len(text) - 1)
            x = cx - total / 2
            for ch, w_ in zip(text, widths):
                draw.text((x, cy), ch, font=f, fill=fill, anchor="lm")
                x += w_ + spacing
        else:
            draw.text((cx, cy), text, font=f, fill=fill, anchor="mm")

    # 1. Compact header bars per mode (968 x 76 at x=56, y=136)
    f_title = font(21, 0)
    f_pill = font(16, 0)
    for mkey, (label, accent) in MODES.items():
        im = Image.new("RGBA", (968, 76), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, 967, 75], radius=14, fill=(22, 26, 36, 232), outline=(45, 53, 72, 255), width=2)
        d.text((22, 38), "KID ICARUS AI  •  0% REAL GAME", font=f_title, fill=(245, 247, 250, 255), anchor="lm")
        pw = int(round(d.textlength(label, font=f_pill))) + 34
        px1 = 948
        px0 = px1 - pw
        d.rounded_rectangle([px0, 18, px1, 58], radius=9, fill=(30, 36, 50, 255), outline=accent + (255,), width=2)
        d.text(((px0 + px1) / 2, 38), label, font=f_pill, fill=accent + (255,), anchor="mm")
        np.save(cards / f"hdr_{mkey}.npy", np.asarray(im))

    # 2. FINISHED! banner for 320x299 clear tile
    im = Image.new("RGBA", (GRID_TW, GRID_TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    band_h = 62
    y0 = (GRID_TH - band_h) // 2
    d.rectangle([0, y0, GRID_TW, y0 + band_h], fill=(12, 15, 22, 206))
    d.rectangle([0, y0, GRID_TW, y0 + 2], fill=(52, 211, 153, 255))
    d.rectangle([0, y0 + band_h - 2, GRID_TW, y0 + band_h], fill=(52, 211, 153, 255))
    centered(d, "FINISHED!", font(36, 0), GRID_TW / 2, GRID_TH / 2 + 1, (248, 250, 252, 255), spacing=3)
    np.save(cards / "finished.npy", np.asarray(im))

    # 3. 864 Failed Blind Runs counter card + digits atlas
    bw, bh = 580, 240
    im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=24, fill=(15, 18, 25, 226), outline=(251, 146, 60, 255), width=3)
    centered(d, "FAILED BLIND RUNS", font(28, 0), bw / 2, 202, (251, 146, 60, 255), spacing=4)
    np.save(cards / "counter_bg.npy", np.asarray(im))
    f_dig = font(142, 0)
    cw = int(max(d.textlength(str(k), font=f_dig) for k in range(10))) + 6
    atlas = []
    for k in range(10):
        g = Image.new("RGBA", (cw, 162), (0, 0, 0, 0))
        ImageDraw.Draw(g).text((cw / 2, 81), str(k), font=f_dig, fill=(248, 250, 252, 255), anchor="mm")
        atlas.append(np.asarray(g))
    np.save(cards / "digits.npy", np.stack(atlas))

    # 4. Act 4 portrait closing + CTA card (864 x 660 at x=56, y=420)
    im = Image.new("RGBA", (864, 660), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, 863, 659], radius=24, fill=(18, 22, 32, 236), outline=(56, 189, 248, 255), width=3)
    centered(d, "EPISODE 2  •  PURE GYM AI", font(22, 0), 432, 68, (52, 211, 153, 255), spacing=3)
    centered(d, "8 Blind Stage 1 Clears.", font(56, 0), 432, 168, (248, 250, 252, 255))
    centered(d, "0% Real Game in Training.", font(46, 0), 432, 242, (226, 232, 240, 255))
    d.rectangle([120, 304, 744, 307], fill=(45, 53, 72, 255))
    centered(d, "No scripts  •  No memorization", font(28, 2), 432, 360, (203, 213, 225, 255))
    centered(d, "Trained locally on a MacBook Pro", font(24, 2), 432, 408, (148, 163, 184, 255))
    d.rounded_rectangle([126, 480, 738, 594], radius=18, fill=(22, 34, 52, 255), outline=(56, 189, 248, 255), width=3)
    centered(d, "WATCH FULL EPISODE 2", font(34, 0), 432, 524, (248, 250, 252, 255), spacing=2)
    centered(d, "Tap the linked video below", font(22, 2), 432, 566, (125, 211, 252, 255))
    np.save(cards / "closing.npy", np.asarray(im))

    # 5. Bottom-left animated Related Video pointer pill (vector arrow — zero Unicode!)
    arr = Image.new("RGBA", (ARROW_W, ARROW_H), (0, 0, 0, 0))
    da = ImageDraw.Draw(arr)
    da.rounded_rectangle([0, 4, ARROW_W - 1, ARROW_H - 4], radius=12, fill=(22, 34, 52, 245), outline=(56, 189, 248, 255), width=2)
    px, py = 20, 16
    da.rectangle([px + 6, py, px + 11, py + 14], fill=(125, 211, 252, 255))
    da.polygon([(px, py + 12), (px + 17, py + 12), (px + 8.5, py + 23)], fill=(125, 211, 252, 255))
    da.text((48, 28), "FULL EPISODE 2 LINKED BELOW", font=font(21, 0), fill=(125, 211, 252, 255), anchor="lm")
    np.save(cards / "cta_arrow.npy", np.asarray(arr))

    # 6. Pre-render kinetic caption strips (N, CAP_H, CAP_W, 4) RGBA so they float cleanly over dark/wall backgrounds
    f_cap = font(39, 0)
    cap_events = tl["kinetic_captions"]
    strips = np.zeros((len(cap_events), CAP_H, CAP_W, 4), dtype=np.uint8)
    for idx, ev in enumerate(cap_events):
        accent = MODES[ev["mode"]][1]
        words = ev["words"]
        active = ev["active_idx"]

        im = Image.new("RGBA", (CAP_W, CAP_H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        gap, pad_x = 14, 12
        lines, cur_line, cur_w = [], [], 0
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

        line_h = 50
        total_h = len(lines) * line_h
        start_y = (CAP_H - total_h) // 2
        max_lw = max(sum(w for _, _, w in ln) + gap * (len(ln) - 1) for ln in lines)
        bx0 = max(8, (CAP_W - max_lw) // 2 - 26)
        bx1 = min(CAP_W - 8, (CAP_W + max_lw) // 2 + 26)
        by0 = max(4, start_y - 10)
        by1 = min(CAP_H - 4, start_y + total_h + 10)
        dr.rounded_rectangle([bx0, by0, bx1, by1], radius=16, fill=(18, 22, 32, 232), outline=(45, 53, 72, 255), width=2)

        for li, ln in enumerate(lines):
            lw = sum(w for _, _, w in ln) + gap * (len(ln) - 1)
            x = (CAP_W - lw) // 2
            y = start_y + li * line_h
            for wi, word, ww in ln:
                if wi == active:
                    dr.rounded_rectangle([x - pad_x + 2, y - 3, x + ww + pad_x - 2, y + 46], radius=10, fill=accent + (255,))
                    dr.text((x, y - 2), word, font=f_cap, fill=(15, 18, 25, 255))
                else:
                    dr.text((x, y - 2), word, font=f_cap, fill=(241, 245, 249, 255))
                x += ww + gap
        strips[idx] = np.asarray(im, dtype=np.uint8)

    np.save(cards / "kinetic_strips.npy", strips)
    print(f"Built Short cards + {len(cap_events)} RGBA kinetic strips in {cards}")


# ---------------- Compositor ----------------

def _axis_weights(n_src, dst0, dst_len, n_canvas):
    p0 = max(0, int(math.floor(dst0)))
    p1 = min(n_canvas, int(math.ceil(dst0 + dst_len)))
    if p1 <= p0:
        return p0, p1, None, None, None
    scale = dst_len / n_src
    t = (np.arange(p0, p1, dtype=np.float32) + 0.5 - dst0) / scale
    if scale >= 1.0:
        u = np.clip(t - 0.5, 0.0, n_src - 1.0001)
        i0 = np.floor(u).astype(np.int32)
        f = u - i0
        sharp = np.clip((f - 0.5) * scale + 0.5, 0.0, 1.0)
        return p0, p1, i0, np.minimum(i0 + 1, n_src - 1), sharp
    u = np.clip(t, 0.0, n_src - 0.0001)
    i0 = np.floor(u).astype(np.int32)
    return p0, p1, i0, i0, np.zeros_like(u)


def place(canvas, src, rect, alpha=1.0, gain=1.0):
    if alpha <= 0.001:
        return
    x, y, rw, rh = rect
    x0, x1, ix0, ix1, wx = _axis_weights(src.shape[1], x, rw, canvas.shape[1])
    y0, y1, iy0, iy1, wy = _axis_weights(src.shape[0], y, rh, canvas.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    f = src.astype(np.float32)
    h_ = f[iy0] * (1.0 - wy[:, None, None]) + f[iy1] * wy[:, None, None]
    out = h_[:, ix0] * (1.0 - wx[None, :, None]) + h_[:, ix1] * wx[None, :, None]
    if gain != 1.0:
        out *= gain
    if alpha >= 0.999:
        canvas[y0:y1, x0:x1] = out
    else:
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - alpha) + out * alpha


def frame_border(canvas, rect, width, color, alpha=1.0):
    x, y, rw, rh = rect
    x0, y0 = max(0, int(round(x)) - width), max(0, int(round(y)) - width)
    x1, y1 = min(canvas.shape[1], int(round(x + rw)) + width), min(canvas.shape[0], int(round(y + rh)) + width)
    ix0, iy0 = max(0, int(round(x))), max(0, int(round(y)))
    ix1, iy1 = min(canvas.shape[1], int(round(x + rw))), min(canvas.shape[0], int(round(y + rh)))
    col = np.array(color, np.float32)
    for sl in ((slice(y0, iy0), slice(x0, x1)), (slice(iy1, y1), slice(x0, x1)),
               (slice(iy0, iy1), slice(x0, ix0)), (slice(iy0, iy1), slice(ix1, x1))):
        canvas[sl] = canvas[sl] * (1.0 - alpha) + col * alpha


def darken_rect(canvas, rect, pad, factor):
    x, y, rw, rh = rect
    x0, y0 = max(0, int(round(x)) - pad), max(0, int(round(y)) - pad)
    x1, y1 = min(canvas.shape[1], int(round(x + rw)) + pad), min(canvas.shape[0], int(round(y + rh)) + pad)
    canvas[y0:y1, x0:x1] *= factor


def overlay_rgba(canvas, img, x0, y0, alpha=1.0):
    if alpha <= 0.001:
        return
    h_, w_ = img.shape[:2]
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(canvas.shape[1], x0 + w_), min(canvas.shape[0], y0 + h_)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    sub = img[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = (sub[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    canvas[ay0:ay1, ax0:ax1] = canvas[ay0:ay1, ax0:ax1] * (1.0 - a) + sub[:, :, :3].astype(np.float32) * a


class ShortCompositor:
    def __init__(self, tl):
        self.tl = tl
        self.fps = tl["fps"]
        self.clips = {}
        cards = OUT / "cards"
        self.hdrs = {k: np.load(cards / f"hdr_{k}.npy") for k in MODES}
        self.finished = np.load(cards / "finished.npy")
        self.counter_bg = np.load(cards / "counter_bg.npy")
        self.digits = np.load(cards / "digits.npy")
        self.closing = np.load(cards / "closing.npy")
        self.cta_arrow = np.load(cards / "cta_arrow.npy")
        self.kinetic_strips = np.load(cards / "kinetic_strips.npy")
        self._block = None
        self._cells = None
        self._full_wall = None

    def nes(self, name, f):
        if name not in self.clips:
            self.clips[name] = np.load(CLIPS / f"{name}.npy", mmap_mode="r")
        arr = self.clips[name]
        return np.asarray(arr[int(min(max(0, math.floor(f + 1e-6)), arr.shape[0] - 1))])

    def block_tiles(self):
        if self._block is None:
            self._block = []
            for j, c in enumerate(self.tl["act2"]):
                x, y, w_, h_ = wall_rect(*death_cell_rc(j), WALL_S0)
                xi, yi = int(round(x)), int(round(y))
                wi, hi = int(round(x + w_)) - xi, int(round(y + h_)) - yi
                img = np.zeros((max(1, hi), max(1, wi), 3), np.float32)
                place(img, self.nes(c["clip"], c["freeze_f"]), (0.0, 0.0, float(wi), float(hi)))
                self._block.append((xi, yi, img))
        return self._block

    def cells(self):
        if self._cells is None:
            frames = np.load(EP2_DIR / "wall" / "wall.npy", mmap_mode="r")
            block = {death_cell_rc(j): (lambda c=c: self.nes(c["clip"], c["freeze_f"])) for j, c in enumerate(self.tl["act2"])}
            rest = [(cc, rr) for rr in range(WALL_ROWS) for cc in range(WALL_COLS) if (cc, rr) not in block]
            self._cells = [(cc, rr, g) for (cc, rr), g in block.items()]
            n_f = len(frames)
            for k, (cc, rr) in enumerate(rest):
                idx = k % n_f
                self._cells.append((cc, rr, (lambda idx=idx: np.asarray(frames[idx]))))
        return self._cells

    def full_wall(self):
        if self._full_wall is None:
            img = np.full((H, W, 3), (15.0, 18.0, 25.0), np.float32)
            for cc, rr, g in self.cells():
                place(img, g(), wall_rect(cc, rr, 1.0))
            self._full_wall = img
        return self._full_wall

    def wall_scale(self, t):
        u = smooth((t - self.tl["wall_zoom_t"]) / self.tl["wall_zoom_dur"])
        return math.exp(math.log(WALL_S0) * (1.0 - u))

    def draw_counter(self, canvas, value, alpha):
        if alpha <= 0.001:
            return
        bh, bw = self.counter_bg.shape[:2]
        x0, y0 = (W - bw) // 2, 720
        overlay_rgba(canvas, self.counter_bg, x0, y0, alpha)
        digits = str(int(value))
        dh, dw = self.digits.shape[1:3]
        dx = (W - dw * len(digits)) // 2
        for k, ch in enumerate(digits):
            overlay_rgba(canvas, self.digits[int(ch)], dx + k * dw, y0 + 20, alpha)

    def draw_kinetic(self, canvas, t):
        for idx, ev in enumerate(self.tl["kinetic_captions"]):
            if ev["start"] <= t < ev["end"]:
                overlay_rgba(canvas, self.kinetic_strips[idx], CAP_X0, CAP_Y0, 1.0)
                return

    def frame(self, t):
        tl = self.tl
        canvas = np.full((H, W, 3), (15.0, 18.0, 25.0), np.float32)
        hdr_mode = "warn"

        if t < tl["act1_end"]:
            # Cold open: death15 4-Specknose swarm
            f = tl["cold_freeze_f"] - max(0.0, tl["cold_play"] - t) * self.fps
            frame_border(canvas, COLD_RECT, 4, (245, 247, 250), 0.92)
            place(canvas, self.nes("death15", f), COLD_RECT)
            hdr_mode = "warn"
        elif t < tl["reveal_t"]:
            # Rapid 3x4 death wall
            clips2 = tl["act2"]
            for j, c in enumerate(clips2):
                if c["land_t"] <= t:
                    x0, y0, img = self.block_tiles()[j]
                    ax0, ay0 = max(0, x0), max(0, y0)
                    ax1, ay1 = min(W, x0 + img.shape[1]), min(H, y0 + img.shape[0])
                    if ax1 > ax0 and ay1 > ay0:
                        canvas[ay0:ay1, ax0:ax1] = img[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] * 0.55
            active = next((c for c in clips2 if t < c["land_t"]), None)
            if active is not None:
                lt = t - active["start_t"]
                f = active["freeze_f"] - max(0.0, active["play"] - lt) * self.fps
                darken_rect(canvas, DEATH_CENTER_RECT, 14, 0.50)
                frame_border(canvas, DEATH_CENTER_RECT, 4, (226, 232, 240), 0.90)
                place(canvas, self.nes(active["clip"], f), DEATH_CENTER_RECT)
            hdr_mode = "wall"
        elif t < tl["act3_t"]:
            # Zoom out across all 864 failed blind runs
            zt = tl["wall_zoom_t"]
            if t < zt:
                g = lerp(0.55, 1.0, smooth((t - tl["reveal_t"]) / 0.25))
                for x0, y0, img in self.block_tiles():
                    ax0, ay0 = max(0, x0), max(0, y0)
                    ax1, ay1 = min(W, x0 + img.shape[1]), min(H, y0 + img.shape[0])
                    if ax1 > ax0 and ay1 > ay0:
                        canvas[ay0:ay1, ax0:ax1] = img[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] * g
            else:
                s = self.wall_scale(t)
                if s <= 1.0 + 1e-6:
                    canvas[:] = self.full_wall()
                else:
                    for cc, rr, g in self.cells():
                        r = wall_rect(cc, rr, s)
                        if r[0] + r[2] > 0 and r[0] < W and r[1] + r[3] > 0 and r[1] < H:
                            place(canvas, g(), r)
                shown = sum(
                    1 for cc, rr, _g in self.cells()
                    if 0 <= wall_rect(cc, rr, s)[0] + wall_rect(cc, rr, s)[2] / 2 <= W
                    and 0 <= wall_rect(cc, rr, s)[1] + wall_rect(cc, rr, s)[3] / 2 <= H
                )
                ca = smooth((t - zt) / 0.25) * (1.0 - smooth((t - (tl["act3_t"] - 0.30)) / 0.30))
                self.draw_counter(canvas, shown, ca)
            hdr_mode = "wall"
        elif t < tl["act4_t"]:
            # 2x4 vertical grid of all 8 blind Stage 1 clears synced to exit on one frame!
            t_exit = tl["exit_t"]
            done = t >= t_exit - 1e-9
            gain = lerp(1.0, 0.45, smooth((t - t_exit) / 0.35)) if done else 1.0
            banner = smooth((t - t_exit) / 0.30) if done else 0.0
            fade = 1.0 - smooth((t - (tl["act4_t"] - 0.45)) / 0.45)
            for i, tile in enumerate(tl["tiles"]):
                rect = clear_cell_rect(i)
                f = min(tile["exit_f"] + (t - t_exit) * self.fps, tile["exit_f"])
                frame_border(canvas, rect, 2, (45, 53, 72), fade)
                place(canvas, self.nes(tile["clip"], f), rect, alpha=fade, gain=gain)
                if banner > 0:
                    overlay_rgba(canvas, self.finished, int(rect[0]), int(rect[1]), banner * fade)
            hdr_mode = "stage1"
        else:
            # Closing dimmed 864-run mosaic + portrait CTA card + bobbing vector pointer pill
            fade_in = smooth((t - tl["act4_t"]) / 0.45)
            canvas[:] = self.full_wall() * (0.24 * fade_in) + np.array([15.0, 18.0, 25.0], np.float32) * (1.0 - fade_in)
            overlay_rgba(canvas, self.closing, 56, 360, smooth((t - tl["act4_t"] - 0.10) / 0.40))
            if t >= tl["cta_arrow_t"]:
                aa = smooth((t - tl["cta_arrow_t"]) / 0.30)
                bob = int(round(4.0 * math.sin((t - tl["cta_arrow_t"]) * 5.0)))
                overlay_rgba(canvas, self.cta_arrow, ARROW_X0, ARROW_Y0 + bob, aa)
            hdr_mode = "gym_climb"

        overlay_rgba(canvas, self.hdrs[hdr_mode], 56, HDR_Y0, 1.0)
        self.draw_kinetic(canvas, t)

        # Clean fade out on final 0.85s
        out_fade = 1.0 - smooth((t - (tl["end_t"] - 0.85)) / 0.85)
        if out_fade < 0.999:
            canvas *= out_fade
        return np.clip(canvas + 0.5, 0, 255).astype(np.uint8)


def _render_chunk(task):
    idx, f0, f1, path = task
    tl = json.loads((OUT / "timeline.json").read_text())
    comp = ShortCompositor(tl)
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", "937978/15607", "-i", "-", "-c:v", "libx264", "-preset", "fast",
         "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2", "-an", str(path)],
        stdin=subprocess.PIPE,
    )
    for f in range(f0, f1):
        pipe.stdin.write(comp.frame(f / tl["fps"]).tobytes())
    pipe.stdin.close()
    if pipe.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on chunk {idx}")
    return idx, f1 - f0


def cmd_render(opts):
    tl = json.loads((OUT / "timeline.json").read_text())
    n = int(round(tl["end_t"] * tl["fps"]))
    if "at" in opts:
        comp = ShortCompositor(tl)
        insp = OUT / "inspect"
        insp.mkdir(exist_ok=True)
        for s in opts["at"].split(","):
            img = comp.frame(float(s))
            (insp / f"still_{float(s):06.2f}.ppm").write_bytes(f"P6 {W} {H} 255\n".encode() + img.tobytes())
        print("stills written to", insp)
        return
    workers = int(opts.get("workers", 14))
    parts = OUT / "render_parts"
    parts.mkdir(exist_ok=True)
    bounds = np.linspace(0, n, workers * 2 + 1).astype(int)
    tasks = [(i, int(bounds[i]), int(bounds[i + 1]), parts / f"part{i:03d}.mp4") for i in range(len(bounds) - 1)]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for idx, cnt in pool.map(_render_chunk, tasks):
            print(f"chunk {idx} done ({cnt} frames, {time.time() - t0:.0f}s)", flush=True)
    (parts / "concat.txt").write_text("".join(f"file '{p}'\n" for *_, p in tasks))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(parts / "concat.txt"),
         "-c", "copy", str(OUT / "video_only.mp4")],
        check=True,
    )
    print(f"wrote {OUT / 'video_only.mp4'}: {n} frames in {time.time() - t0:.0f}s")


def cmd_mux(opts):
    import soundfile as sf
    from scipy import signal
    import mastering
    from render_ep2 import SfxSynth

    sr = mastering.SR
    tl = json.loads((OUT / "timeline.json").read_text())
    video = OUT / "video_only.mp4"
    total = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "default=noprint_wrappers=1:nokey=1", str(video)]
    ).decode().strip())
    n = int(round(total * sr))

    cache = {}
    def clip_audio(rel):
        if rel not in cache:
            data, rate = sf.read(str(EP2_DIR / rel), dtype="float32")
            g = math.gcd(sr, int(rate))
            cache[rel] = signal.resample_poly(data, sr // g, int(rate) // g, axis=0).astype(np.float32)
        return cache[rel]

    synth = SfxSynth(sr)
    game = np.zeros((n, 2), np.float32)
    for seg in tl["game_segments"]:
        if seg["kind"] == "sfx":
            src = synth.render(seg["clip"], seg["f0"], seg["f1"], tl["fps"])
            s0, d0, cnt = 0, int(round(seg["dst_t0"] * sr)), len(src)
        else:
            src = clip_audio(seg["src"])
            s0, d0, cnt = int(round(seg["src_t0"] * sr)), int(round(seg["dst_t0"] * sr)), int(round(seg["dur"] * sr))
        if s0 < 0:
            d0, cnt, s0 = d0 - s0, cnt + s0, 0
        cnt = min(cnt, len(src) - s0, n - d0)
        if cnt <= 0:
            continue
        ts, gs = zip(*seg["env"])
        env = np.interp(np.arange(cnt) / sr, ts, gs).astype(np.float32)
        game[d0:d0 + cnt] += src[s0:s0 + cnt] * env[:, None] * GAME_GAIN

    # Word-aligned -11.5 dB game ducking during narration (180ms lookahead, 240ms release)
    duck_gain = 10.0 ** (-11.5 / 20.0)
    duck_env = np.ones(n, dtype=np.float32)
    for cue in tl["voice_cues"]:
        a = max(0, int((cue["start"] - 0.18) * sr))
        b = min(n, int(cue["start"] * sr))
        c = min(n, int(cue["end"] * sr))
        d = min(n, int((cue["end"] + 0.24) * sr))
        if b > a:
            duck_env[a:b] = np.minimum(duck_env[a:b], np.linspace(1.0, duck_gain, b - a, dtype=np.float32))
        if c > b:
            duck_env[b:c] = duck_gain
        if d > c:
            duck_env[c:d] = np.minimum(duck_env[c:d], np.linspace(duck_gain, 1.0, d - c, dtype=np.float32))
    game *= duck_env[:, None]
    sf.write(str(OUT / "game.wav"), game, sr, subtype="FLOAT")

    voice = mastering.make_room_tone_48k(n, level_db=-56.0, seed=79)
    for cue in tl["voice_cues"]:
        clip, _ = sf.read(cue["wav"], dtype="float32")
        if clip.ndim == 1:
            clip = np.column_stack([clip, clip])
        s0 = int(round(cue["start"] * sr))
        s1 = min(n, s0 + len(clip))
        voice[s0:s1] += clip[:s1 - s0]
    sf.write(str(OUT / "voice.wav"), np.clip(voice, -0.98, 0.98), sr, subtype="PCM_16")

    premix = game + voice
    tail = int(0.85 * sr)
    premix[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    pre = OUT / "premix.wav"
    sf.write(str(pre), premix, sr, subtype="FLOAT")

    # Two-pass loudnorm targeting -14.0 LUFS / -2.4 dBTP (strictly <= -1.3 dBTP after AAC encode!)
    p1 = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(pre),
         "-af", "loudnorm=I=-14.0:TP=-2.4:LRA=7:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    j_str = p1[p1.rindex("{"):p1.rindex("}") + 1]
    m = json.loads(j_str)
    master = OUT / "master.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(pre),
         "-af", (f"loudnorm=I=-14.0:TP=-2.4:LRA=7:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
                 f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
                 f"linear=true:print_format=summary"),
         "-ar", str(sr), "-c:a", "pcm_s24le", str(master)],
        check=True,
    )

    srt = OUT / "short_captions.srt"
    final = OUT / "kid-icarus-ep2-short.mp4"
    # Map without -shortest so full 0.85s fade-out tail is preserved
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(master), "-i", str(srt),
         "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
         "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart",
         str(final)],
        check=True,
    )
    eb = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(final), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    summ = eb[eb.rindex("Summary:"):]
    i_val = float(summ.split("I:")[1].split("LUFS")[0])
    tp_val = float(summ.split("Peak:")[1].split("dBFS")[0])
    print(f"wrote {final} ({final.stat().st_size / 1e6:.1f} MB, {total:.2f}s) | final MP4: {i_val:.1f} LUFS, {tp_val:.1f} dBFS")


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    opts = dict(a.split("=", 1) for a in args[1:] if "=" in a)
    cmd = args[0]
    if cmd == "timeline":
        cmd_timeline(opts)
    elif cmd == "cards":
        cmd_cards(opts)
    elif cmd == "render":
        cmd_render(opts)
    elif cmd == "mux":
        cmd_mux(opts)
    else:
        raise SystemExit(f"unknown subcommand {cmd}")


if __name__ == "__main__":
    main()
