"""Run models through the 14-wave Wave Arena gauntlet and render full or smart-clipped MP4 videos.

How smart clipping works:
1. First runs the model fast (no video encoding overhead) across every requested wave, recording exact
   per-attempt controller action traces, kills, special-case progress, and hit/clear outcomes.
2. Selects which attempts to keep for video playback:
   - Full mode (--full): keeps EVERY attempt from start to finish.
   - Smart-clipped mode (default): keeps the wave intro banner, up to --max-fails of the most
     interesting failed attempts (highest kill/progress close-call + quick dramatic fail), inserts
     a crisp Kid Icarus font "SKIPPED N ATTEMPTS..." jump-cut card whenever dull fails are skipped,
     and keeps the winning clear attempt (or best attempt if the wave wasn't cleared) with the
     skull death counter reflecting the exact real failure count!
3. Replays ONLY the kept attempts deterministically on the real NES emulator and encodes crisp
   enlarged H.264 MP4 + AAC game audio.

Usage (from repo/):
    venv/bin/python -m experiments.wave_arena.record_gauntlet \
        --model experiments/wave_arena/models/wave_v1.zip \
        --label "WAVE SPECIALIST" \
        --out ../videos/wave-arena-specialist.mp4
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import subprocess

import numpy as np

from experiments.train_screen.env import CLEAN_ACTIONS_V2
from experiments.wave_arena import font as ki_font
from experiments.wave_arena.arena import WaveArena
from experiments.wave_arena.env import WaveArenaEnv
from experiments.wave_arena.waves import WAVES


@dataclass
class AttemptRecord:
    """Exact deterministic trace of one attempt on one wave."""

    wave_num: int
    death_count_before: int
    actions: list[int] = field(default_factory=list)
    kills: int = 0
    reaper_hits: int = 0
    reapette_kills: int = 0
    hit: bool = False
    cleared: bool = False
    timed_out: bool = False

    @property
    def steps(self) -> int:
        return len(self.actions)

    @property
    def seconds(self) -> float:
        return len(self.actions) * 4 / 60.0

    @property
    def interest_score(self) -> float:
        """Higher score = more entertaining/dramatic failed attempt to keep in clipped video."""
        progress = self.kills * 10.0 + self.reaper_hits * 8.0 + self.reapette_kills * 6.0
        # Reward close calls AND brisk dramatic deaths over long idle timeouts.
        pace_bonus = 3.0 if (self.hit and 1.2 <= self.seconds <= 10.0) else (0.5 if self.hit else -5.0)
        return progress + pace_bonus


@dataclass
class WaveRunSummary:
    wave_num: int
    wave_name: str
    cleared: bool
    deaths: int
    best_kills: int
    target: int
    attempts: list[AttemptRecord]


def load_any_model(model_spec: str, copy: str = "best_model"):
    """Load either a direct .zip checkpoint path or a run reference (e.g. '085', '083')."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.save_util import load_from_zip_file
    from experiments.wave_arena.play import _load_model

    p = Path(model_spec)
    if p.exists() and p.is_file():
        try:
            return PPO.load(p, device="cpu"), p.stem
        except (KeyError, ValueError):
            data, params, _ = load_from_zip_file(p, device="cpu")
            model = PPO(policy=data["policy_class"], env=None, device="cpu", _init_setup_model=False)
            model.__dict__.update(data)
            model._setup_model()
            model.set_parameters(params, exact_match=False, device="cpu")
            return model, p.stem
    return _load_model(model_spec, copy)


def evaluate_gauntlet(
    model_spec: str,
    *,
    copy: str = "best_model",
    waves: list[int] | None = None,
    max_attempts_per_wave: int = 12,
    max_seconds_per_attempt: float = 40.0,
    hard_max_seconds: float = 120.0,
    seed: int = 100,
    deterministic: bool = False,
) -> tuple[str, list[WaveRunSummary]]:
    """Run a model through the specified waves and record deterministic per-attempt traces.

    The per-attempt timeout (`max_seconds_per_attempt`) resets every time Pit shoots/hits an enemy,
    up to an absolute safety cap (`hard_max_seconds`).
    """
    model, model_name = load_any_model(model_spec, copy)
    wave_list = waves or list(range(1, len(WAVES) + 1))
    stall_steps = int(round(max_seconds_per_attempt * 60 / 4))
    hard_steps = max(stall_steps, int(round(hard_max_seconds * 60 / 4)))

    env = WaveArenaEnv(
        start_wave=wave_list[0],
        single_wave=True,
        max_steps=stall_steps,
        hard_max_steps=hard_steps,
        intro_frames=0,
        hit_frames=0,
        clear_frames=0,
        end_on_hit=True,
        in_room_flag=True,
    )
    summaries: list[WaveRunSummary] = []
    try:
        for wnum in wave_list:
            wave = WAVES[wnum - 1]
            attempts: list[AttemptRecord] = []
            deaths = 0
            cleared_wave = False
            best_kills = 0
            target = wave.count

            for att_idx in range(max_attempts_per_wave):
                model.set_random_seed(seed + wnum * 100 + att_idx)
                obs, info = env.reset(seed=seed + wnum * 100 + att_idx, options={"wave": wnum})
                target = info["wave_target"]
                rec = AttemptRecord(wave_num=wnum, death_count_before=deaths)
                for _ in range(hard_steps):
                    action, _ = model.predict(obs, deterministic=deterministic)
                    act_int = int(action)
                    rec.actions.append(act_int)
                    obs, _rew, term, trunc, info = env.step(act_int)
                    ev = info["events"]
                    rec.kills += ev.kills
                    rec.reaper_hits += ev.reaper_hits
                    rec.reapette_kills += ev.reapette_kills
                    if ev.wave_cleared:
                        rec.cleared = True
                        cleared_wave = True
                        break
                    if ev.hit:
                        rec.hit = True
                        deaths += 1
                        break
                    if term or trunc:
                        rec.timed_out = True
                        deaths += 1
                        break
                best_kills = max(best_kills, rec.kills)
                attempts.append(rec)
                if cleared_wave:
                    break

            summaries.append(
                WaveRunSummary(
                    wave_num=wnum,
                    wave_name=wave.name,
                    cleared=cleared_wave,
                    deaths=deaths,
                    best_kills=best_kills,
                    target=target,
                    attempts=attempts,
                )
            )
    finally:
        env.close()

    return model_name, summaries


def select_attempts_for_video(
    summary: WaveRunSummary,
    *,
    full: bool = False,
    max_fails: int = 2,
) -> list[AttemptRecord]:
    """Select which attempts of a wave to include in the rendered video."""
    if full or len(summary.attempts) <= max_fails + 1:
        return list(summary.attempts)

    if summary.cleared:
        winning = summary.attempts[-1]
        fails = summary.attempts[:-1]
        if max_fails <= 0:
            return [winning]
        # Rank failed attempts by interest score (closest calls & brisk dramatic hits first), keep chronological order.
        ranked = sorted(range(len(fails)), key=lambda i: fails[i].interest_score, reverse=True)
        chosen_idx = sorted(ranked[:max_fails])
        return [fails[i] for i in chosen_idx] + [winning]

    # Wave not cleared: keep up to max_fails + 1 most interesting attempts (always including the best-progress attempt).
    ranked = sorted(range(len(summary.attempts)), key=lambda i: summary.attempts[i].interest_score, reverse=True)
    chosen_idx = sorted(ranked[: max(1, max_fails + 1)])
    return [summary.attempts[i] for i in chosen_idx]


def _enlarge(frame: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return frame
    return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def _title_card(
    width: int,
    height: int,
    title: str,
    lines: list[tuple[str, tuple[int, int, int]]],
    rom: str | None = None,
) -> np.ndarray:
    canvas = np.full((height, width, 3), (8, 8, 16), dtype=np.uint8)
    # Classic gold NES frame border
    canvas[12, 12 : width - 12] = ki_font.COLOR_GOLD
    canvas[height - 13, 12 : width - 12] = ki_font.COLOR_GOLD
    canvas[12 : height - 12, 12] = ki_font.COLOR_GOLD
    canvas[12 : height - 12, width - 13] = ki_font.COLOR_GOLD
    ki_font.draw_centered_text(canvas, title, 54, color=ki_font.COLOR_GOLD, rom=rom)
    for idx, (text, color) in enumerate(lines):
        ki_font.draw_centered_text(canvas, text, 90 + idx * 18, color=color, rom=rom)
    return canvas


def render_gauntlet_video(
    runs: list[tuple[str, list[WaveRunSummary]]],
    out_path: str | Path,
    *,
    full: bool = False,
    max_fails: int = 2,
    scale: int = 3,
    intro_frames: int = 84,
    hit_frames: int = 28,
    clear_frames: int = 44,
) -> Path:
    """Render one or more models' Wave Arena gauntlet runs into a single H.264 MP4 with NES audio."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_only = out_path.with_suffix(".video.mp4")
    sound_raw = out_path.with_suffix(".sound.raw")

    arena = WaveArena(start_wave=1, intro_frames=intro_frames, hit_frames=hit_frames, clear_frames=clear_frames)
    fps = arena.emulator.frame_rate()
    sound_rate = arena.emulator.audio_rate()
    speakers = arena.emulator.audio().shape[1]
    silent_audio = np.zeros_like(arena.emulator.audio(), dtype="<i2")

    raw_h, raw_w, _ = arena.render().shape
    out_h, out_w = raw_h * scale, raw_w * scale
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.4f}", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-an", str(video_only),
        ],
        stdin=subprocess.PIPE,
    )

    def write_frame(rgb: np.ndarray, audio: np.ndarray, sf) -> None:
        encoder.stdin.write(_enlarge(rgb, scale).tobytes())
        sf.write(audio.tobytes())

    try:
        with open(sound_raw, "wb") as sf:
            for label, summaries in runs:
                n_cleared = sum(1 for s in summaries if s.cleared)
                tot_deaths = sum(s.deaths for s in summaries)
                mode_tag = "FULL GAUNTLET" if full else "SMART-CLIPPED"
                card = _title_card(
                    raw_w,
                    raw_h,
                    "KID ICARUS WAVE ARENA",
                    [
                        (label[:26], ki_font.COLOR_WHITE),
                        (f"CLEARED {n_cleared}/{len(summaries)} WAVES", ki_font.COLOR_CYAN),
                        (f"TOTAL DEATHS: {tot_deaths}", ki_font.COLOR_RED if tot_deaths else ki_font.COLOR_GREEN),
                        (mode_tag, ki_font.COLOR_GOLD),
                    ],
                )
                for _ in range(90):
                    write_frame(card, silent_audio, sf)

                for summary in summaries:
                    kept = select_attempts_for_video(summary, full=full, max_fails=max_fails)
                    prev_attempt_num = -1

                    for k_idx, rec in enumerate(kept):
                        # Show jump-cut card whenever dull failed attempts were clipped out between kept attempts.
                        skipped = rec.death_count_before - (prev_attempt_num + 1)
                        if not full and skipped > 0:
                            arena.start_round(summary.wave_num, reset_deaths=False, show_intro=False)
                            arena.round_deaths = rec.death_count_before
                            skip_img = ki_font.draw_flash_banner(
                                ki_font.draw_hud(
                                    arena.emulator.screen(),
                                    round_num=summary.wave_num,
                                    round_deaths=rec.death_count_before,
                                    is_fortress=(arena.current_wave.world == "fortress"),
                                ),
                                f"SKIPPED {skipped} FAILS",
                                f"ATTEMPT #{rec.death_count_before + 1}",
                                color=ki_font.COLOR_CYAN,
                            )
                            for _ in range(38):
                                write_frame(skip_img, silent_audio, sf)

                        # Show full "Wave N, <Name>... FIGHT!" intro on first kept attempt (or brief intro on restarts).
                        show_intro = (k_idx == 0)
                        arena.intro_frames = intro_frames if show_intro else 36
                        arena.start_round(summary.wave_num, reset_deaths=False, show_intro=True)
                        arena.round_deaths = rec.death_count_before

                        # Render intro banner frames.
                        while arena.phase == "intro":
                            write_frame(arena.render(), silent_audio, sf)
                            arena.step((), frames=1)

                        # Replay exact deterministic controller actions frame-by-frame with live NES audio.
                        for act_int in rec.actions:
                            held = CLEAN_ACTIONS_V2[act_int]
                            for _ in range(4):
                                if arena.phase != "fight":
                                    break
                                arena.step(held, frames=1)
                                audio = arena.emulator.audio().astype("<i2")
                                write_frame(arena.render(), audio, sf)
                            if arena.phase != "fight":
                                break

                        # Render hit/retry or wave-clear flash cleanly.
                        if arena.phase == "hit":
                            while arena.phase == "hit":
                                write_frame(arena.render(), silent_audio, sf)
                                arena.step((), frames=1)
                        elif arena.phase == "clear":
                            while arena.phase == "clear":
                                write_frame(arena.render(), silent_audio, sf)
                                arena.step((), frames=1)
                        elif rec.timed_out:
                            # Show a clean timeout flash when an attempt hit the time cap.
                            arena.round_deaths = rec.death_count_before + 1
                            to_img = ki_font.draw_flash_banner(
                                ki_font.draw_hud(
                                    arena.emulator.screen(),
                                    round_num=summary.wave_num,
                                    round_deaths=arena.round_deaths,
                                    is_fortress=(arena.current_wave.world == "fortress"),
                                ),
                                "TIME UP! RETRY",
                                f"DEATHS: {arena.round_deaths}",
                                color=ki_font.COLOR_RED,
                            )
                            for _ in range(hit_frames):
                                write_frame(to_img, silent_audio, sf)

                        prev_attempt_num = rec.death_count_before

                # End-of-model summary card.
                end_title = "ALL WAVES CLEARED!" if n_cleared == len(summaries) else f"RUN COMPLETE: {n_cleared}/{len(summaries)}"
                end_card = _title_card(
                    raw_w,
                    raw_h,
                    end_title,
                    [
                        (label[:26], ki_font.COLOR_WHITE),
                        (f"TOTAL DEATHS: {tot_deaths}", ki_font.COLOR_GOLD),
                    ],
                )
                for _ in range(90):
                    write_frame(end_card, silent_audio, sf)
    finally:
        arena.close()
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


def print_summary_table(label: str, summaries: list[WaveRunSummary]) -> None:
    n_clr = sum(1 for s in summaries if s.cleared)
    tot_d = sum(s.deaths for s in summaries)
    print(f"\n=== {label}: {n_clr}/{len(summaries)} waves cleared | {tot_d} total deaths ===")
    for s in summaries:
        status = "CLEAR" if s.cleared else f"FAIL ({s.best_kills}/{s.target})"
        print(f"  Wave {s.wave_num:2d} ({s.wave_name:<15s}): {status:<14s} | deaths={s.deaths:2d} | attempts={len(s.attempts)}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on Wave Arena and render full or smart-clipped MP4s.")
    parser.add_argument("--model", action="append", required=True, help="Model ref or .zip path (repeatable)")
    parser.add_argument("--label", action="append", default=[], help="Display label for each --model")
    parser.add_argument("--copy", type=str, default="best_model", help="Checkpoint name for run refs")
    parser.add_argument("--waves", type=str, default="", help="Comma-separated wave numbers (default: all 1..14)")
    parser.add_argument("--max-attempts", type=int, default=12, help="Max attempts per wave")
    parser.add_argument("--max-seconds", type=float, default=40.0, help="Timeout seconds without shooting an enemy (resets on every hit)")
    parser.add_argument("--hard-max-seconds", type=float, default=120.0, help="Absolute max seconds per attempt")
    parser.add_argument("--full", action="store_true", help="Include every failed attempt without clipping")
    parser.add_argument("--max-fails", type=int, default=2, help="Max interesting failed attempts kept per wave when clipped")
    parser.add_argument("--scale", type=int, default=3, help="Integer video pixel scale")
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy actions")
    parser.add_argument("--out", type=str, default="", help="Output MP4 path (omit for eval table only)")
    args = parser.parse_args()

    wave_list = [int(x.strip()) for x in args.waves.split(",") if x.strip()] if args.waves else list(range(1, len(WAVES) + 1))
    runs: list[tuple[str, list[WaveRunSummary]]] = []
    for idx, mspec in enumerate(args.model):
        mname, sums = evaluate_gauntlet(
            mspec,
            copy=args.copy,
            waves=wave_list,
            max_attempts_per_wave=args.max_attempts,
            max_seconds_per_attempt=args.max_seconds,
            hard_max_seconds=args.hard_max_seconds,
            seed=args.seed,
            deterministic=args.deterministic,
        )
        label = args.label[idx] if idx < len(args.label) else mname.upper()
        print_summary_table(label, sums)
        runs.append((label, sums))

    if args.out:
        out = render_gauntlet_video(runs, args.out, full=args.full, max_fails=args.max_fails, scale=args.scale)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
