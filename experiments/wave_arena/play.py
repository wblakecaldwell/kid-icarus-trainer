"""Play, watch an AI model, or record a video in the Wave Arena training gym.

Usage (from repo/):
  Interactive manual play:
    venv/bin/python -m experiments.wave_arena.play [--wave 1]

  Watch a trained obs_v5 model live:
    venv/bin/python -m experiments.wave_arena.play --model 085 --copy best_model [--wave 1]

  Record MP4 video (with NES game sound and Kid Icarus HUD/banners):
    venv/bin/python -m experiments.wave_arena.play --record ../videos/wave-arena-demo.mp4 --model 085 --copy best_model --seconds 30

Controls (manual play):
  Arrows: Move / aim up / crouch-drop through thin floors
  Z: Jump (A)     X: Shoot (B)
  N: Next wave    P: Previous wave    R: Restart wave    Esc: Quit
"""

import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from experiments.wave_arena.arena import WaveArena
from experiments.wave_arena.env import WaveArenaEnv
from experiments.wave_arena.waves import WAVES
from src.constants import constant


def _enlarge(frame: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return frame
    return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def _load_model(run_ref: str, copy: str):
    from stable_baselines3 import PPO
    from stable_baselines3.common.save_util import load_from_zip_file
    from experiments.runs import find_run

    run_dir = find_run(str(run_ref))
    model_path = run_dir / f"{copy}.zip"
    if not model_path.exists():
        raise SystemExit(f"model checkpoint not found: {model_path}")
    try:
        return PPO.load(model_path, device="cpu"), run_dir.name
    except (KeyError, ValueError):
        # Compact weights-only checkpoints (e.g. best_model.zip) omit policy.optimizer.
        data, params, _ = load_from_zip_file(model_path, device="cpu")
        model = PPO(
            policy=data["policy_class"],
            env=None,
            device="cpu",
            _init_setup_model=False,
        )
        model.__dict__.update(data)
        model._setup_model()
        model.set_parameters(params, exact_match=False, device="cpu")
        return model, run_dir.name


def _play_interactive(start_wave: int, model_ref: str | None, copy: str, seed: int) -> None:
    import pyglet
    from pyglet.window import key

    model = None
    env = None
    obs = None
    title_prefix = "Wave Arena"
    if model_ref:
        model, run_name = _load_model(model_ref, copy)
        model.set_random_seed(seed)
        env = WaveArenaEnv(start_wave=start_wave, intro_frames=96, hit_frames=32, clear_frames=48)
        obs, _ = env.reset(seed=seed, options={"wave": start_wave})
        arena = env.arena
        title_prefix = f"Wave Arena ({run_name}/{copy})"
    else:
        arena = WaveArena(start_wave=start_wave, intro_frames=96, hit_frames=32, clear_frames=48)

    buttons_for = {
        "UP": key.UP,
        "DOWN": key.DOWN,
        "LEFT": key.LEFT,
        "RIGHT": key.RIGHT,
        "A": key.Z,
        "B": key.X,
    }

    frame0 = arena.render()
    height, width, _ = frame0.shape
    scale = constant("watch_window_scale")
    window = pyglet.window.Window(width * scale, height * scale, caption=title_prefix)
    keys = key.KeyStateHandler()
    window.push_handlers(keys)
    rate = arena.emulator.frame_rate()
    clock = {"began": time.perf_counter(), "frames": 0, "step_acc": 0, "held": ()}

    @window.event
    def on_key_press(symbol, _modifiers):
        nonlocal obs
        if symbol == key.ESCAPE:
            window.close()
        elif symbol == key.R:
            arena.start_round(arena.round_num, reset_deaths=False, show_intro=True)
            if env is not None:
                env._reset_obs_memory()
                obs = env._observe()
        elif symbol == key.N:
            arena.start_round(arena.round_num + 1, reset_deaths=True, show_intro=True)
            if env is not None:
                env._reset_obs_memory()
                obs = env._observe()
        elif symbol == key.P and arena.round_num > 1:
            arena.start_round(arena.round_num - 1, reset_deaths=True, show_intro=True)
            if env is not None:
                env._reset_obs_memory()
                obs = env._observe()

    def update(_dt):
        nonlocal obs
        due = int((time.perf_counter() - clock["began"]) * rate)
        todo = min(due - clock["frames"], 4)
        for _ in range(max(0, todo)):
            if model is not None and env is not None:
                if arena.phase == "fight":
                    if clock["step_acc"] == 0:
                        action, _ = model.predict(obs, deterministic=False)
                        from experiments.train_screen.env import CLEAN_ACTIONS_V2
                        clock["held"] = CLEAN_ACTIONS_V2[int(action)]
                        env._last_held = clock["held"]
                    arena.step(clock["held"], frames=1)
                    clock["step_acc"] = (clock["step_acc"] + 1) % env.frames_per_step
                    if clock["step_acc"] == 0:
                        obs = env._observe()
                else:
                    arena.step((), frames=1)
                    clock["step_acc"] = 0
                    if arena.phase == "fight":
                        env._reset_obs_memory()
                        obs = env._observe()
            else:
                held = tuple(name for name, code in buttons_for.items() if keys[code])
                arena.step(held, frames=1)
        clock["frames"] = due
        wave = arena.current_wave
        window.set_caption(
            f"{title_prefix} | Round {arena.round_num}: {wave.name} | Deaths: {arena.round_deaths} | {arena.status_hint()}"
        )

    @window.event
    def on_draw():
        window.clear()
        frame = arena.render()
        pyglet.image.ImageData(width, height, "RGB", frame.tobytes(), pitch=-width * 3).blit(
            0, 0, width=window.width, height=window.height
        )

    pyglet.clock.schedule_interval(update, 1 / 120)
    pyglet.app.run()
    if env is not None:
        env.close()
    else:
        arena.close()


def record_video(
    out_path: str | Path,
    *,
    waves: list[int] | None = None,
    model_ref: str | None = None,
    copy: str = "best_model",
    seconds_per_wave: float = 10.0,
    scale: int = 3,
    seed: int = 100,
) -> Path:
    """Record a crisp MP4 video (with NES game audio) of one or more waves in the Wave Arena."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wave_list = waves or [1]

    model = None
    if model_ref:
        model, _ = _load_model(model_ref, copy)
        model.set_random_seed(seed)

    env = WaveArenaEnv(
        start_wave=wave_list[0],
        intro_frames=84,
        hit_frames=28,
        clear_frames=42,
    )
    arena = env.arena
    fps = arena.emulator.frame_rate()
    sound_rate = arena.emulator.audio_rate()
    speakers = arena.emulator.audio().shape[1]
    silent_audio = np.zeros_like(arena.emulator.audio(), dtype="<i2")

    video_only = out_path.with_suffix(".video.mp4")
    sound_raw = out_path.with_suffix(".sound.raw")

    first_img = _enlarge(arena.render(), scale)
    h, w, _ = first_img.shape
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-an", str(video_only),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with open(sound_raw, "wb") as sf:
            from experiments.train_screen.env import CLEAN_ACTIONS_V2

            for wnum in wave_list:
                obs, _ = env.reset(seed=seed + wnum, options={"wave": wnum})
                total_frames = int(round(seconds_per_wave * fps))
                held: tuple[str, ...] = ()
                acc = 0
                for _ in range(total_frames):
                    if arena.phase == "fight":
                        if model is not None:
                            if acc == 0:
                                action, _ = model.predict(obs, deterministic=False)
                                held = CLEAN_ACTIONS_V2[int(action)]
                                env._last_held = held
                            arena.step(held, frames=1)
                            acc = (acc + 1) % env.frames_per_step
                            if acc == 0:
                                obs = env._observe()
                        else:
                            arena.step((), frames=1)
                        audio = arena.emulator.audio().astype("<i2")
                    else:
                        arena.step((), frames=1)
                        acc = 0
                        if arena.phase == "fight":
                            env._reset_obs_memory()
                            obs = env._observe()
                        audio = silent_audio
                    img = _enlarge(arena.render(), scale)
                    encoder.stdin.write(img.tobytes())
                    sf.write(audio.tobytes())
    finally:
        env.close()
        encoder.stdin.close()
        encoder.wait()

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_only),
            "-f", "s16le", "-ar", str(int(sound_rate)), "-ac", str(int(speakers)), "-i", str(sound_raw),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_path),
        ],
        check=True,
    )
    video_only.unlink(missing_ok=True)
    sound_raw.unlink(missing_ok=True)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Play or watch the Kid Icarus Wave Arena training gym.")
    parser.add_argument("--wave", type=int, default=1, help=f"Starting wave (1..{len(WAVES)})")
    parser.add_argument("--waves", type=str, default="", help="Comma-separated wave numbers for --record (e.g. 1,2,6,14)")
    parser.add_argument("--model", type=str, default="", help="Optional run ref (e.g. 085) to let an AI play")
    parser.add_argument("--copy", type=str, default="best_model", help="Checkpoint name inside run folder")
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    parser.add_argument("--record", type=str, default="", help="Record MP4 output path instead of opening window")
    parser.add_argument("--seconds", type=float, default=10.0, help="Seconds per wave when recording")
    parser.add_argument("--scale", type=int, default=3, help="Integer pixel scale for --record")
    parser.add_argument("--list", action="store_true", help="List all waves in the Wave Arena roster and exit")
    args = parser.parse_args()

    if args.list:
        for idx, w in enumerate(WAVES, start=1):
            print(f"Wave {idx:2d}: {w.name:<16s} [{w.world:<8s}] mode={w.mode:<15s} ({w.subtitle})")
        return

    if args.record:
        wave_list = [int(x.strip()) for x in args.waves.split(",") if x.strip()] if args.waves else [args.wave]
        out = record_video(
            args.record,
            waves=wave_list,
            model_ref=args.model or None,
            copy=args.copy,
            seconds_per_wave=args.seconds,
            scale=args.scale,
            seed=args.seed,
        )
        print(f"wrote {out}")
        return

    _play_interactive(args.wave, args.model or None, args.copy, args.seed)


if __name__ == "__main__":
    main()
