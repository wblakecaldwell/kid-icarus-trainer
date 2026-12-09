"""Render 1080p60 freeze-synced gameplay segments and master -14 LUFS Episode 1 MP4 + stems per speaker."""
import json
from pathlib import Path
import subprocess
import sys
import wave

import os
TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parent.parent
WORK_DIR = Path(os.environ.get("KID_ICARUS_VIDEO_WORK_DIR", REPO.parent / "videos" / "voice_engine"))
sys.path.insert(0, str(REPO))

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.play_real import stage_env
from experiments.runs import find_run
from experiments.train_gym.env import GymEnv
from experiments.train_screen import block_map, enemy_list
from experiments.train_screen.preview_views import enlarged

CARDS_DIR = WORK_DIR / "cards"
RUNS_DIR = WORK_DIR / "runs"
TILE = 36
PANEL_DY = 80
MAP_COLOURS = [
    (200, 90, 40),
    (240, 170, 200),
    (70, 110, 230),
    (60, 200, 90),
    (55, 58, 70),
]


def render_grid_hd(obs):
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
                out[cy - 4:cy + 4, cx - 7:cx + 7] = (250, 220, 60)
    pt, pl = block_map.PIT_ROW * TILE, block_map.PIT_COLUMN * TILE
    out[pt + 8:pt + TILE - 7, pl + 9:pl + TILE - 8] = (255, 255, 255)
    if "entities" in obs:
        half_x = max(4, int(enemy_list.HIT_ACROSS / 2 / 16 * TILE))
        half_y = max(5, int(enemy_list.HIT_DOWN / 2 / 16 * TILE))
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


class EpisodeCompositor:
    def __init__(self, sp_dir: Path, mode_key: str, accent_rgb):
        self.bg = np.load(CARDS_DIR / f"bg_{mode_key}.npy")
        self.outro = np.load(CARDS_DIR / "outro_ep2.npy")
        self.accent = accent_rgb

    def compose(self, game_rgb, grid_rgb, numbers, height_px, max_px, health, global_t, is_frozen=False, show_outro=False):
        if show_outro:
            return self.outro
        dy = PANEL_DY
        canvas = self.bg.copy()
        canvas[148 + dy:148 + dy + 672, 56:56 + 720] = game_rgb
        canvas[156 + dy:156 + dy + 648, 836:836 + 576] = grid_rgb

        mid_x = 1736
        for i, val in enumerate(numbers[:10]):
            by = 432 + dy + i * 36
            canvas[by + 3:by + 17, mid_x - 1:mid_x + 1] = (140, 150, 175)
            span = int(round(float(np.clip(val, -1.0, 1.0)) * 112))
            x0, x1 = sorted((mid_x, mid_x + span))
            bar_col = (251, 146, 60) if (i == 9 and val > 0) else ((56, 189, 248) if val >= 0 else (244, 114, 182))
            if x1 > x0:
                canvas[by + 4:by + 16, x0:x1] = bar_col

        canvas[42:58, 1445:1715] = (38, 44, 60)
        fill = int(min(1.0, max(0.0, height_px / max(1, max_px))) * 270)
        if fill > 0:
            canvas[42:58, 1445:1445 + fill] = self.accent

        for hp in range(7):
            hx = 1745 + hp * 18
            canvas[42:58, hx:hx + 13] = (52, 211, 153) if hp < health else (65, 30, 38)

        return canvas


def open_pipe(fps: float, out_mp4: Path):
    return subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-crf", "17",
        "-an", str(out_mp4),
    ], stdin=subprocess.PIPE)


def emit_hold(pipe, snd_f, fn, n_frames, fps, gframe_box, spf, speakers):
    silence = np.zeros((spf, speakers), dtype="<i2").tobytes()
    for _ in range(n_frames):
        gt = gframe_box[0] / fps
        pipe.stdin.write(fn(gt).tobytes())
        snd_f.write(silence)
        gframe_box[0] += 1


def render_seg1(sp_dir: Path, saved, model):
    tl = json.loads((sp_dir / "timeline.json").read_text())["segments"]["seg1"]
    cfg = dict(saved, starts=dict(saved["starts"], true_start_share=1.0))
    env = GymEnv(cfg)
    fps = env.emulator.frame_rate()
    srate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    spf = int(round(srate / fps))
    seg_dir = sp_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "audio_meta.json").write_text(json.dumps({"fps": fps, "sound_rate": srate, "speakers": speakers}))

    pipe = open_pipe(fps, seg_dir / "seg1.video.mp4")
    snd_f = open(seg_dir / "seg1.sound.raw", "wb")
    gframe = [0]

    try:
        for seed, mode_key, accent, end_s, max_px in [
            (205, "gym_climb", (56, 189, 248), tl["climb_end_s"], 480),
            (214, "gym_nose", (245, 158, 11), tl["end_s"], 100),
        ]:
            comp = EpisodeCompositor(sp_dir, mode_key, accent)
            model.set_random_seed(seed)
            obs, _ = env.reset(seed=seed)
            cur_grid = [render_grid_hd(obs)]
            cur_nums = [obs["numbers"]]
            last_game = [None]
            best_h = [0]
            orig_step = env.emulator.step
            target_f = int(round(end_s * fps))

            def wrapped_step(buttons=(), frames=1):
                for _ in range(frames):
                    orig_step(buttons, 1)
                    if gframe[0] >= target_f:
                        continue
                    game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), 3)
                    last_game[0] = game
                    h_val = int(env.kills * 12.5) if mode_key == "gym_nose" else max(0, int(env.altitude(env.reading) - 70))
                    best_h[0] = max(best_h[0], h_val)
                    frame = comp.compose(game, cur_grid[0], cur_nums[0], best_h[0], max_px, env.reading.health, gframe[0] / fps)
                    pipe.stdin.write(frame.tobytes())
                    snd_f.write(env.emulator.audio().astype("<i2").tobytes())
                    gframe[0] += 1

            env.emulator.step = wrapped_step
            try:
                while gframe[0] < target_f:
                    action, _ = model.predict(obs, deterministic=False)
                    obs, _, d1, d2, _ = env.step(action)
                    cur_grid[0] = render_grid_hd(obs)
                    cur_nums[0] = obs["numbers"]
                    if d1 or d2:
                        break
            finally:
                env.emulator.step = orig_step

            rem = target_f - gframe[0]
            if rem > 0 and last_game[0] is not None:
                hp_now = env.reading.health
                emit_hold(
                    pipe, snd_f,
                    lambda gt: comp.compose(last_game[0], cur_grid[0], cur_nums[0], max_px, max_px, hp_now, gt),
                    rem, fps, gframe, spf, speakers,
                )
    finally:
        env.close()
        snd_f.close()
        pipe.stdin.close()
        pipe.wait()


def render_seg2(sp_dir: Path, saved, model):
    tl = json.loads((sp_dir / "timeline.json").read_text())["segments"]["seg2"]
    env, _ = stage_env(dict(saved, judge_stage=1))
    fps = env.emulator.frame_rate()
    srate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    spf = int(round(srate / fps))
    seg_dir = sp_dir / "segments"

    comp = EpisodeCompositor(sp_dir, "stage1", (52, 211, 153))
    pipe = open_pipe(fps, seg_dir / "seg2.video.mp4")
    snd_f = open(seg_dir / "seg2.sound.raw", "wb")

    start_f = int(round(tl["start_s"] * fps))
    end_f = int(round(tl["end_s"] * fps))
    gframe = [start_f]
    raw_f = [0]
    freezes_f = [(int(round(f["raw_s"] * fps)), int(round(f["hold_s"] * fps))) for f in tl["freezes"]]
    fired = set()

    try:
        model.set_random_seed(111)
        obs, _ = env.reset(seed=111)
        cur_grid = [render_grid_hd(obs)]
        cur_nums = [obs["numbers"]]
        last_game = [None]
        best_h = [0]
        orig_step = env.emulator.step

        def wrapped_step(buttons=(), frames=1):
            for _ in range(frames):
                orig_step(buttons, 1)
                rf = raw_f[0]
                raw_f[0] += 1
                if gframe[0] >= end_f:
                    continue
                game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), 3)
                last_game[0] = game
                best_h[0] = max(best_h[0], int(env.best_altitude - env.first_altitude))
                hp_now = env.reading.health

                # Check if a telestrator freeze hold fires at this exact raw emulator frame!
                for idx, (trig_rf, hold_nf) in enumerate(freezes_f):
                    if idx not in fired and rf >= trig_rf and hold_nf > 0:
                        fired.add(idx)
                        n_do = min(hold_nf, end_f - gframe[0])
                        emit_hold(
                            pipe, snd_f,
                            lambda gt: comp.compose(game, cur_grid[0], cur_nums[0], best_h[0], 2635, hp_now, gt, is_frozen=True),
                            n_do, fps, gframe, spf, speakers,
                        )
                if gframe[0] >= end_f:
                    continue
                frame = comp.compose(game, cur_grid[0], cur_nums[0], best_h[0], 2635, hp_now, gframe[0] / fps)
                pipe.stdin.write(frame.tobytes())
                snd_f.write(env.emulator.audio().astype("<i2").tobytes())
                gframe[0] += 1

        env.emulator.step = wrapped_step
        try:
            while gframe[0] < end_f:
                action, _ = model.predict(obs, deterministic=False)
                obs, _, d1, d2, _ = env.step(action)
                cur_grid[0] = render_grid_hd(obs)
                cur_nums[0] = obs["numbers"]
                if d1 or d2:
                    break
        finally:
            env.emulator.step = orig_step

        rem = end_f - gframe[0]
        if rem > 0 and last_game[0] is not None:
            hp_now = env.reading.health
            emit_hold(
                pipe, snd_f,
                lambda gt: comp.compose(last_game[0], cur_grid[0], cur_nums[0], best_h[0], 2635, hp_now, gt),
                rem, fps, gframe, spf, speakers,
            )
    finally:
        env.close()
        snd_f.close()
        pipe.stdin.close()
        pipe.wait()


def render_seg3(sp_dir: Path, saved, model):
    tl = json.loads((sp_dir / "timeline.json").read_text())["segments"]["seg3"]
    env, _ = stage_env(dict(saved, judge_stage=2))
    fps = env.emulator.frame_rate()
    srate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    spf = int(round(srate / fps))
    seg_dir = sp_dir / "segments"

    comp = EpisodeCompositor(sp_dir, "stage2", (192, 132, 252))
    pipe = open_pipe(fps, seg_dir / "seg3.video.mp4")
    snd_f = open(seg_dir / "seg3.sound.raw", "wb")

    start_f = int(round(tl["start_s"] * fps))
    part_a_end_f = int(round(tl["part_a_end_s"] * fps))
    outro_start_f = int(round(tl["outro_card_start_s"] * fps))
    end_f = int(round(tl["end_s"] * fps))

    gframe = [start_f]
    raw_f = [0]
    cut_a_raw = int(round(23.0 * fps))
    resume_b_raw = int(round(45.0 * fps))

    freezes_a = [(int(round(f["raw_s"] * fps)), int(round(f["hold_s"] * fps))) for f in tl["part_a_freezes"]]
    freezes_b = [(resume_b_raw + int(round(f["raw_s"] * fps)), int(round(f["hold_s"] * fps))) for f in tl["part_b_freezes"]]
    all_freezes = freezes_a + freezes_b
    fired = set()

    try:
        model.set_random_seed(100)
        obs, _ = env.reset(seed=100)
        cur_grid = [render_grid_hd(obs)]
        cur_nums = [obs["numbers"]]
        last_game = [None]
        best_h = [0]
        orig_step = env.emulator.step

        def wrapped_step(buttons=(), frames=1):
            for _ in range(frames):
                orig_step(buttons, 1)
                rf = raw_f[0]
                raw_f[0] += 1
                best_h[0] = max(best_h[0], int(env.best_altitude - env.first_altitude))

                # At exact end of Part A (23.0s raw), pad any remaining Part A hold frames before fast-forwarding
                if rf == cut_a_raw and gframe[0] < part_a_end_f and last_game[0] is not None:
                    hp_now = env.reading.health
                    emit_hold(
                        pipe, snd_f,
                        lambda gt: comp.compose(last_game[0], cur_grid[0], cur_nums[0], best_h[0], 3360, hp_now, gt),
                        part_a_end_f - gframe[0], fps, gframe, spf, speakers,
                    )

                if cut_a_raw <= rf < resume_b_raw:
                    continue
                if gframe[0] >= end_f:
                    continue

                game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), 3)
                last_game[0] = game
                hp_now = env.reading.health

                for idx, (trig_rf, hold_nf) in enumerate(all_freezes):
                    if idx not in fired and rf >= trig_rf and hold_nf > 0:
                        fired.add(idx)
                        n_do = min(hold_nf, end_f - gframe[0])
                        emit_hold(
                            pipe, snd_f,
                            lambda gt: comp.compose(game, cur_grid[0], cur_nums[0], best_h[0], 3360, hp_now, gt, is_frozen=True),
                            n_do, fps, gframe, spf, speakers,
                        )

                if gframe[0] >= end_f:
                    continue
                frame = comp.compose(game, cur_grid[0], cur_nums[0], best_h[0], 3360, hp_now, gframe[0] / fps)
                pipe.stdin.write(frame.tobytes())
                snd_f.write(env.emulator.audio().astype("<i2").tobytes())
                gframe[0] += 1

        env.emulator.step = wrapped_step
        try:
            while gframe[0] < end_f:
                action, _ = model.predict(obs, deterministic=False)
                obs, _, d1, d2, _ = env.step(action)
                cur_grid[0] = render_grid_hd(obs)
                cur_nums[0] = obs["numbers"]
                if d1 or d2:
                    break
        finally:
            env.emulator.step = orig_step

        if gframe[0] < outro_start_f and last_game[0] is not None:
            hp_now = env.reading.health
            emit_hold(
                pipe, snd_f,
                lambda gt: comp.compose(last_game[0], cur_grid[0], cur_nums[0], best_h[0], 3360, hp_now, gt),
                min(outro_start_f, end_f) - gframe[0], fps, gframe, spf, speakers,
            )
        if gframe[0] < end_f:
            emit_hold(
                pipe, snd_f,
                lambda gt: comp.compose(None, None, None, 0, 1, 0, gt, show_outro=True),
                end_f - gframe[0], fps, gframe, spf, speakers,
            )
    finally:
        env.close()
        snd_f.close()
        pipe.stdin.close()
        pipe.wait()


def main():
    speaker, seg = sys.argv[1], sys.argv[2]
    sp_dir = RUNS_DIR / speaker
    run_dir = find_run("050")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = PPO.load(run_dir / "model.zip", device="cpu")
    if seg == "seg1":
        render_seg1(sp_dir, saved, model)
    elif seg == "seg2":
        render_seg2(sp_dir, saved, model)
    elif seg == "seg3":
        render_seg3(sp_dir, saved, model)
    else:
        raise SystemExit(f"Unknown seg {seg}")


if __name__ == "__main__":
    main()
