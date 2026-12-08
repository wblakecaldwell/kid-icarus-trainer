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


def _record_h2h_pane(run_dir, copy, stage, seed, max_px, color, pane_path):
    """Record one racer's HUD + game frames sequentially (stable-retro allows one emulator per process)."""
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = PPO.load(run_dir / f"{copy}.zip", device="cpu")
    env, _ = stage_env(dict(saved, judge_stage=stage))
    fps = env.emulator.frame_rate()
    encoder = None
    best_h = 0
    n_frames = 0
    try:
        model.set_random_seed(seed)
        obs, _ = env.reset(seed=seed)
        orig_step = env.emulator.step

        def cap(buttons=(), frames=1):
            nonlocal encoder, best_h, n_frames
            for _ in range(frames):
                orig_step(buttons, 1)
                img = enlarged(enemy_list.with_boxes(env.emulator.screen(), enemy_list.ram(env.emulator)), ENLARGE)
                h_now = int(env.best_altitude - env.first_altitude)
                best_h = max(best_h, h_now)
                bar = _draw_progress_bar(img.shape[1], best_h, max_px, env.reading.health, 7, color)
                frame = np.vstack([bar, img])
                if encoder is None:
                    encoder = _open_ffmpeg(frame.shape[1], frame.shape[0], fps, pane_path)
                encoder.stdin.write(frame.tobytes())
                n_frames += 1

        env.emulator.step = cap
        try:
            while True:
                action, _ = model.predict(obs, deterministic=False)
                obs, _, d1, d2, _ = env.step(action)
                best_h = max(best_h, int(env.best_altitude - env.first_altitude))
                if d1 or d2:
                    break
        finally:
            env.emulator.step = orig_step
    finally:
        env.close()
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait()
    return best_h, n_frames, fps


def render_h2h(run_a, run_b, copy_a="model", copy_b="model", stage=1, seed=100, out=None):
    """Render two models racing side-by-side frame-for-frame on the exact same stage and seed."""
    dir_a, dir_b = find_run(str(run_a)), find_run(str(run_b))
    max_px = 2635 if stage == 1 else 3360
    out_path = Path(out) if out else VIDEOS / f"h2h-{dir_a.name}-vs-{dir_b.name}-stage{stage}-seed{seed}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pane_a = out_path.with_suffix(".pane_a.mp4")
    pane_b = out_path.with_suffix(".pane_b.mp4")

    try:
        h_a, frames_a, fps = _record_h2h_pane(dir_a, copy_a, stage, seed, max_px, (70, 160, 255), pane_a)
        h_b, frames_b, _ = _record_h2h_pane(dir_b, copy_b, stage, seed, max_px, (255, 160, 50), pane_b)
        pad_a = max(0, frames_b - frames_a)
        pad_b = max(0, frames_a - frames_b)
        # Pad the shorter pane with its final frame and place both side-by-side with a dark divider.
        filt = (
            f"[0:v]tpad=stop={pad_a}:stop_mode=clone,pad=iw+{GAP_PIXELS}:ih:0:0:color=0x181818[a];"
            f"[1:v]tpad=stop={pad_b}:stop_mode=clone[b];"
            f"[a][b]hstack=inputs=2[v]"
        )
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(pane_a), "-i", str(pane_b),
            "-filter_complex", filt, "-map", "[v]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-an", str(out_path),
        ], check=True)
        print(f"H2H Stage {stage} (seed {seed}): {dir_a.name}={h_a}px ({frames_a}f) vs {dir_b.name}={h_b}px ({frames_b}f)")
    finally:
        pane_a.unlink(missing_ok=True)
        pane_b.unlink(missing_ok=True)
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
