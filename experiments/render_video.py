"""On-demand retroactive video & head-to-head race renderer for ANY saved model (001 through latest).

Replays any model deterministically from a seed on Stage 1 or Stage 2 and renders:
  - single: TV game view, Pit's model view, or both side-by-side (with game sound)
  - h2h:    Two models racing head-to-head side-by-side on the exact same stage and seed

Usage (from repo/):
    venv/bin/python -m experiments.render_video single RUN [copy=model] [stage=1] [seed=100] [view=both|game|vision] [attempts=1] [out=NAME.mp4]
    venv/bin/python -m experiments.render_video h2h RUN_A RUN_B [copy_a=model] [copy_b=model] [stage=1] [seed=100] [out=h2h.mp4]
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml
from stable_baselines3 import PPO

from experiments.play_real import stage_env
from experiments.record_video import BACKGROUND, ENLARGE, GAP_PIXELS, VIDEOS, beside, model_view
from experiments.runs import find_run
from experiments.train_screen import enemy_list
from experiments.train_screen.preview_views import enlarged


def _draw_progress_bar(width, height_px, max_px, health, max_health, color):
    """Simple crisp RGB HUD strip (height bar + health pips) with zero external font dependencies."""
    bar = np.full((24, width, 3), 24, np.uint8)
    fill = int(min(1.0, max(0.0, height_px / max(1, max_px))) * (width - 80))
    bar[6:18, 8:8 + fill] = color
    bar[6:18, 8 + fill:width - 72] = (55, 55, 65)
    for hp in range(max_health):
        x0 = width - 64 + hp * 8
        c = (60, 220, 90) if hp < health else (70, 35, 35)
        bar[6:18, x0:x0 + 6] = c
    return bar


def _open_ffmpeg(width, height, fps, out_path, sound_rate=None, speakers=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.4f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
    ]
    if sound_rate is None:
        cmd += ["-an", str(out_path)]
    else:
        cmd += ["-an", str(out_path.with_suffix(".video.mp4"))]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _mux_audio(video_only, sound_raw, sound_rate, speakers, out_path):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_only),
        "-f", "s16le", "-ar", str(int(sound_rate)), "-ac", str(int(speakers)), "-i", str(sound_raw),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_path),
    ], check=True)
    video_only.unlink(missing_ok=True)
    sound_raw.unlink(missing_ok=True)


def render_single(run_ref, copy="model", stage=1, seed=100, view="both", attempts=1, out=None):
    run_dir = find_run(str(run_ref))
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = PPO.load(run_dir / f"{copy}.zip", device="cpu")
    env, cfg = stage_env(dict(saved, judge_stage=stage))
    fps = env.emulator.frame_rate()
    sound_rate, speakers = env.emulator.audio_rate(), env.emulator.audio().shape[1]
    out_path = Path(out) if out else VIDEOS / f"{run_dir.name}-{copy}-stage{stage}-seed{seed}-{view}.mp4"
    sound_path = out_path.with_suffix(".sound.raw")

    encoder = None
    sound_file = open(sound_path, "wb")
    try:
        for i in range(attempts):
            aseed = seed + i
            model.set_random_seed(aseed)
            obs, _ = env.reset(seed=aseed)
            step_orig = env.emulator.step
            cur_obs = [obs]

            def write_frame(obs_now):
                nonlocal encoder
                game = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), ENLARGE)
                vis = model_view(obs_now, cfg["frames_seen"])
                if view == "game":
                    frame = game
                elif view == "vision":
                    frame = vis
                else:
                    frame = beside(game, vis)
                if encoder is None:
                    encoder = _open_ffmpeg(frame.shape[1], frame.shape[0], fps, out_path, sound_rate, speakers)
                encoder.stdin.write(frame.tobytes())
                sound_file.write(env.emulator.audio().astype("<i2").tobytes())

            def wrapped_step(buttons=(), frames=1):
                for _ in range(frames):
                    step_orig(buttons, 1)
                    write_frame(cur_obs[0])

            env.emulator.step = wrapped_step
            try:
                while True:
                    action, _ = model.predict(cur_obs[0], deterministic=False)
                    obs, _, done, stopped, info = env.step(action)
                    cur_obs[0] = obs
                    if done or stopped:
                        s = info["episode_summary"]
                        print(f"attempt {i + 1} (seed {aseed}): climbed={s['player_climbed']}px died={s['died']} cleared={s['cleared']}")
                        break
            finally:
                env.emulator.step = step_orig
    finally:
        env.close()
        sound_file.close()
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait()
            _mux_audio(out_path.with_suffix(".video.mp4"), sound_path, sound_rate, speakers, out_path)
    print(f"wrote {out_path}")
    return out_path


def render_h2h(run_a, run_b, copy_a="model", copy_b="model", stage=1, seed=100, out=None):
    """Render two models racing side-by-side frame-for-frame on the exact same stage and seed."""
    dir_a, dir_b = find_run(str(run_a)), find_run(str(run_b))
    saved_a = yaml.safe_load((dir_a / "config.yaml").read_text())
    saved_b = yaml.safe_load((dir_b / "config.yaml").read_text())
    model_a = PPO.load(dir_a / f"{copy_a}.zip", device="cpu")
    model_b = PPO.load(dir_b / f"{copy_b}.zip", device="cpu")
    env_a, cfg_a = stage_env(dict(saved_a, judge_stage=stage))
    env_b, cfg_b = stage_env(dict(saved_b, judge_stage=stage))
    fps = env_a.emulator.frame_rate()
    max_px = 2635 if stage == 1 else 3360
    out_path = Path(out) if out else VIDEOS / f"h2h-{dir_a.name}-vs-{dir_b.name}-stage{stage}-seed{seed}.mp4"

    encoder = None
    try:
        model_a.set_random_seed(seed)
        model_b.set_random_seed(seed)
        obs_a, _ = env_a.reset(seed=seed)
        obs_b, _ = env_b.reset(seed=seed)
        done_a = done_b = False
        frames_per_step = cfg_a["frames_per_step"]
        last_img_a = enlarged(env_a.emulator.screen(), ENLARGE)
        last_img_b = enlarged(env_b.emulator.screen(), ENLARGE)
        h_a = h_b = 0

        while not (done_a and done_b):
            act_a = model_a.predict(obs_a, deterministic=False)[0] if not done_a else None
            act_b = model_b.predict(obs_b, deterministic=False)[0] if not done_b else None
            # Step frame-by-frame so both panes stay synchronized at 60 fps
            buf_a, buf_b = [], []
            if not done_a:
                orig_a = env_a.emulator.step
                def cap_a(buttons=(), frames=1):
                    for _ in range(frames):
                        orig_a(buttons, 1)
                        buf_a.append(enlarged(enemy_list.with_boxes(env_a.emulator.screen(), enemy_list.ram(env_a.emulator)), ENLARGE))
                env_a.emulator.step = cap_a
                obs_a, _, d1, d2, info_a = env_a.step(act_a)
                env_a.emulator.step = orig_a
                h_a = int(env_a.best_altitude - env_a.first_altitude)
                done_a = bool(d1 or d2)
            if not done_b:
                orig_b = env_b.emulator.step
                def cap_b(buttons=(), frames=1):
                    for _ in range(frames):
                        orig_b(buttons, 1)
                        buf_b.append(enlarged(enemy_list.with_boxes(env_b.emulator.screen(), enemy_list.ram(env_b.emulator)), ENLARGE))
                env_b.emulator.step = cap_b
                obs_b, _, d1, d2, info_b = env_b.step(act_b)
                env_b.emulator.step = orig_b
                h_b = int(env_b.best_altitude - env_b.first_altitude)
                done_b = bool(d1 or d2)

            n_frames = max(len(buf_a), len(buf_b), frames_per_step)
            for idx in range(n_frames):
                if idx < len(buf_a):
                    last_img_a = buf_a[idx]
                if idx < len(buf_b):
                    last_img_b = buf_b[idx]
                bar_a = _draw_progress_bar(last_img_a.shape[1], h_a, max_px, env_a.reading.health, 7, (70, 160, 255))
                bar_b = _draw_progress_bar(last_img_b.shape[1], h_b, max_px, env_b.reading.health, 7, (255, 160, 50))
                pane_a = np.vstack([bar_a, last_img_a])
                pane_b = np.vstack([bar_b, last_img_b])
                frame = beside(pane_a, pane_b)
                if encoder is None:
                    encoder = _open_ffmpeg(frame.shape[1], frame.shape[0], fps, out_path)
                encoder.stdin.write(frame.tobytes())
        print(f"H2H Stage {stage} (seed {seed}): {dir_a.name}={h_a}px vs {dir_b.name}={h_b}px")
    finally:
        env_a.close()
        env_b.close()
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait()
    print(f"wrote {out_path}")
    return out_path


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    mode = args[0]
    kv = dict(a.split("=", 1) for a in args[1:] if "=" in a)
    pos = [a for a in args[1:] if "=" not in a]
    if mode == "single":
        render_single(
            pos[0],
            copy=kv.get("copy", "model"),
            stage=int(kv.get("stage", 1)),
            seed=int(kv.get("seed", 100)),
            view=kv.get("view", "both"),
            attempts=int(kv.get("attempts", 1)),
            out=kv.get("out"),
        )
    elif mode == "h2h":
        render_h2h(
            pos[0], pos[1],
            copy_a=kv.get("copy_a", "model"),
            copy_b=kv.get("copy_b", "model"),
            stage=int(kv.get("stage", 1)),
            seed=int(kv.get("seed", 100)),
            out=kv.get("out"),
        )
    else:
        raise SystemExit(f"unknown mode '{mode}'; expected 'single' or 'h2h'")


if __name__ == "__main__":
    main()
