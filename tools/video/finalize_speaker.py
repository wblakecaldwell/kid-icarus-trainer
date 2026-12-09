"""Pre-render speaker HUD cards & mux final -14 LUFS Episode 1 MP4 + separate audio stems + SRT per speaker."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import soundfile as sf

import os
TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent.parent
WORK_DIR = Path(os.environ.get("KID_ICARUS_VIDEO_WORK_DIR", REPO_DIR.parent / "videos" / "voice_engine"))
sys.path.insert(0, str(TOOLS_DIR))

import mastering

RUNS_DIR = WORK_DIR / "runs"
CLEAN_CARDS_DIR = WORK_DIR / "cards"
FONT_PATH = "/System/Library/Fonts/Avenir Next.ttc"
SR = mastering.SR
PANEL_DY = 80

MODES = {
    "gym_climb": ("PROCEDURAL GYM TRAINING", (56, 189, 248)),
    "gym_nose": ("PROCEDURAL GYM  •  AMBUSH ROOM DRILL", (245, 158, 11)),
    "stage1": ("BLIND EXAM #1  •  REAL STAGE 1 (0% EXPOSURE)", (52, 211, 153)),
    "stage2": ("BLIND EXAM #2  •  REAL STAGE 2 (0% EXPOSURE)", (192, 132, 252)),
}

LEGEND_ITEMS = [
    ((255, 255, 255), "Pit (Always Centered)"),
    ((200, 90, 40), "Solid Block / Wall"),
    ((240, 170, 200), "Thin Drop-Through Ledge"),
    ((60, 200, 90), "Visited Breadcrumb Trail"),
    ((70, 110, 230), "Door / Room Portal"),
    ((230, 40, 40), "Hostile Enemy Radar Box"),
    ((40, 220, 40), "Heart Pickup"),
]

SCALAR_LABELS = [
    "Sub-Tile X",
    "Sub-Tile Y",
    "Velocity X",
    "Velocity Y",
    "Floor Margin",
    "Health Ratio",
    "Facing Right/Left",
    "Grounded Flag",
    "Invincible Frames",
    "Side-Room Mode",
]


def build_cards(speaker: str):
    """Build clean YouTube-ready backgrounds and end-screen card (no dev tags, no freeze badge, no bottom quote boxes)."""
    CLEAN_CARDS_DIR.mkdir(parents=True, exist_ok=True)

    f_title = ImageFont.truetype(FONT_PATH, 26, index=0)
    f_sub = ImageFont.truetype(FONT_PATH, 15, index=2)
    f_panel = ImageFont.truetype(FONT_PATH, 17, index=0)
    f_legend = ImageFont.truetype(FONT_PATH, 15, index=2)
    f_bar = ImageFont.truetype(FONT_PATH, 14, index=2)
    f_tag = ImageFont.truetype(FONT_PATH, 17, index=0)
    f_cap = ImageFont.truetype(FONT_PATH, 17, index=7)
    f_outro_h1 = ImageFont.truetype(FONT_PATH, 44, index=0)
    f_outro_h2 = ImageFont.truetype(FONT_PATH, 24, index=2)
    f_outro_stat = ImageFont.truetype(FONT_PATH, 22, index=0)

    dy = PANEL_DY
    for mode_key, (badge_text, accent) in MODES.items():
        img = Image.new("RGB", (1920, 1080), (15, 18, 25))
        d = ImageDraw.Draw(img)

        # Clean top header bar (no voice/prototype tags)
        d.rectangle([0, 0, 1920, 84], fill=(22, 26, 36))
        d.rectangle([0, 82, 1920, 84], fill=(42, 49, 66))

        d.text((56, 16), "KID ICARUS AI  //  EPISODE 1", font=f_title, fill=(245, 247, 250))
        d.text((56, 50), "0% REAL STAGES IN TRAINING  •  2.4 MB MODEL  •  MACBOOK PRO", font=f_sub, fill=(148, 163, 184))

        # Mode pill badge
        pill_x0, pill_y0, pill_x1, pill_y1 = 832, 22, 1415, 62
        d.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=8, fill=(30, 36, 50), outline=accent, width=2)
        d.text((pill_x0 + 16, pill_y0 + 9), badge_text, font=f_tag, fill=accent)

        # Altitude & HP labels
        d.text((1445, 16), "HEIGHT CLIMBED", font=f_bar, fill=(148, 163, 184))
        d.text((1745, 16), "HEALTH", font=f_bar, fill=(148, 163, 184))

        # Left panel (NES Gameplay)
        d.rounded_rectangle([48, 102 + dy, 784, 830 + dy], radius=10, fill=(22, 26, 36), outline=(45, 53, 72), width=2)
        d.text((62, 113 + dy), "NES GAMEPLAY", font=f_panel, fill=(226, 232, 240))

        # Right panel (AI Vision)
        d.rounded_rectangle([820, 102 + dy, 1872, 830 + dy], radius=10, fill=(22, 26, 36), outline=(45, 53, 72), width=2)
        d.text((836, 113 + dy), "WHAT THE AI ACTUALLY SEES  (18x16 GRID + ENEMY RADAR)", font=f_panel, fill=(226, 232, 240))

        # Legend
        d.text((1436, 148 + dy), "WORLD GRID KEY", font=f_tag, fill=(148, 163, 184))
        for i, (col, label) in enumerate(LEGEND_ITEMS):
            ly = 178 + dy + i * 29
            d.rounded_rectangle([1436, ly, 1454, ly + 18], radius=3, fill=col, outline=(90, 100, 120))
            d.text((1466, ly - 1), label, font=f_legend, fill=(215, 222, 234))

        # 10 Body Telemetry Inputs
        d.text((1436, 400 + dy), "10 BODY TELEMETRY INPUTS", font=f_tag, fill=(148, 163, 184))
        for i, label in enumerate(SCALAR_LABELS):
            by = 432 + dy + i * 36
            d.text((1436, by), label, font=f_bar, fill=(203, 213, 225))
            d.rectangle([1620, by + 2, 1852, by + 18], fill=(35, 41, 56), outline=(55, 65, 85))

        np.save(CLEAN_CARDS_DIR / f"bg_{mode_key}.npy", np.asarray(img, dtype=np.uint8))

    # Clean YouTube End-Screen Card (no internal checkpoint/split IDs)
    outro = Image.new("RGB", (1920, 1080), (15, 18, 25))
    do = ImageDraw.Draw(outro)
    do.rounded_rectangle([120, 110, 1800, 970], radius=18, fill=(22, 27, 39), outline=(56, 189, 248), width=3)
    do.text((180, 165), "EPISODE 1 BASELINE  •  PURE GYM AI", font=f_tag, fill=(56, 189, 248))
    do.text((180, 205), "Zero Real-Stage Practice. 100% Blind NES Evaluation.", font=f_outro_h1, fill=(248, 250, 252))

    stats = [
        ("Held-Out Procedural Gym", "267 / 308  (86.7% with enemies)"),
        ("Random-HP Specknose Ambush Rooms", "40 / 50   (80% cleared, 97–100% Stage 1 escape)"),
        ("Blind Real Stage 1 (50-run exam)", "1,682 px median  •  2,128 px p90  •  2,387 px max"),
        ("Blind Real Stage 2 (50-run exam)", "1,281 px median  •  1,958 px p90  •  2,150 px max"),
    ]
    for i, (k, v) in enumerate(stats):
        sy = 315 + i * 86
        do.rounded_rectangle([180, sy, 1740, sy + 68], radius=10, fill=(30, 37, 54), outline=(55, 65, 88))
        do.text((210, sy + 19), k, font=f_outro_h2, fill=(203, 213, 225))
        do.text((980, sy + 19), v, font=f_outro_stat, fill=(52, 211, 153))

    do.text((180, 700), "WHAT PIT IS WORKING ON FOR EPISODE 2:", font=f_tag, fill=(251, 146, 60))
    do.text((180, 738), "1. High-altitude combat endurance — conserving HP through Stage 1 & Stage 2 upper flier waves", font=f_outro_h2, fill=(241, 245, 249))
    do.text((180, 782), "2. Narrow upper-ledge precision above 2,000 px to turn deep climbs into consistent blind clears", font=f_outro_h2, fill=(241, 245, 249))
    do.text((180, 880), "Trained locally on a MacBook Pro  •  2.4 MB neural network  •  0% real stages in training", font=f_cap, fill=(148, 163, 184))
    np.save(CLEAN_CARDS_DIR / "outro_ep2.npy", np.asarray(outro, dtype=np.uint8))
    print(f"[{speaker}] Built clean YouTube-ready backgrounds & end-screen card in {CLEAN_CARDS_DIR}")


def master_and_mux(speaker: str):
    sp_dir = RUNS_DIR / speaker
    seg_dir = sp_dir / "segments"
    tl = json.loads((sp_dir / "timeline.json").read_text())
    meta = json.loads((seg_dir / "audio_meta.json").read_text())
    srate, speakers = meta["sound_rate"], meta["speakers"]

    # 1. Lossless video concat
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

    # 2. Export game.wav stem (48 kHz stereo)
    merged_raw = seg_dir / "merged.sound.raw"
    with open(merged_raw, "wb") as out_f:
        for name in ("seg1.sound.raw", "seg2.sound.raw", "seg3.sound.raw"):
            out_f.write((seg_dir / name).read_bytes())

    game_stem_path = sp_dir / "game.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "s16le", "-ar", f"{int(round(srate))}", "-ac", f"{int(speakers)}", "-i", str(merged_raw),
        "-ar", str(SR), "-ac", "2", str(game_stem_path),
    ], check=True)

    game_audio, _ = sf.read(str(game_stem_path), dtype="float32")
    if len(game_audio) < total_samples:
        game_audio = np.vstack([game_audio, np.zeros((total_samples - len(game_audio), 2), np.float32)])
    else:
        game_audio = game_audio[:total_samples]

    # 3. Export voice.wav stem (48 kHz stereo with -56 dBFS room tone) + word-aligned ducking mask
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
            # Use Whisper word intervals when available, else cue span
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

    voice_stem_path = sp_dir / "voice.wav"
    sf.write(str(voice_stem_path), np.clip(voice_bus, -0.98, 0.98), SR, subtype="PCM_16")

    # 4. Duck game.wav by ~11.5 dB (0.38 -> 0.10) with smooth 240 ms Hann transition
    k_len = int(0.240 * SR)
    kern = np.hanning(k_len).astype(np.float32)
    kern /= kern.sum()
    smooth_duck = np.convolve(duck_mask, kern, mode="same")
    game_gain = (0.38 * (1.0 - smooth_duck) + 0.10 * smooth_duck)[:, None]

    premix = game_audio * game_gain + voice_bus
    end_fn = int(0.85 * SR)
    premix[-end_fn:] *= np.linspace(1.0, 0.0, end_fn, dtype=np.float32)[:, None]

    premix_path = seg_dir / "premix_48k.wav"
    sf.write(str(premix_path), np.clip(premix, -0.98, 0.98), SR, subtype="PCM_16")

    # 5. Two-pass EBU R128 / ITU-R BS.1770-4 loudnorm to -14.0 LUFS / -1.5 dBTP -> master.wav
    master_stem_path = sp_dir / "master.wav"
    ln_stats = mastering.two_pass_loudnorm(premix_path, master_stem_path, target_i=-14.0, target_tp=-1.5, target_lra=11.0)

    # 6. Mux final master.mp4 with soft captions.srt track embedded
    srt_path = sp_dir / "captions.srt"
    out_mp4 = sp_dir / f"kid-icarus-ep1-{speaker}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(merged_vid),
        "-i", str(master_stem_path),
        "-i", str(srt_path),
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
        "-movflags", "+faststart",
        "-shortest", str(out_mp4),
    ], check=True)
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[{speaker}] MASTER COMPLETE: {out_mp4} ({mb:.2f} MB, {total_dur:.2f}s, input_LUFS={ln_stats['input_i']} -> -14.0 LUFS)")


def main():
    mode, speaker = sys.argv[1], sys.argv[2]
    if mode == "cards":
        build_cards(speaker)
    elif mode == "mux":
        master_and_mux(speaker)
    else:
        raise SystemExit(f"Unknown mode {mode}")


if __name__ == "__main__":
    main()
