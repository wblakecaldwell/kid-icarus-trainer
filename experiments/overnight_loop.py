#!/usr/bin/env python3
"""Run multi-experiment Pure-Gym sweeps using one fresh `agy` session per experiment.

Why:
  Long single-thread `/goal` loops grow to 350K-500K tokens and lose prompt cache
  during 15-45m PPO runs, paying huge uncached re-prefills on every wakeup.
  Starting one fresh `agy` session per experiment keeps every iteration small
  (~18K start, ~60-120K finish) while `repo/STATUS.md` and
  `repo/experiments/ledger.jsonl` carry all experiment state across runs.

Usage (from the project root, the folder containing repo/):
  repo/venv/bin/python repo/experiments/overnight_loop.py --runs 4 --minutes 30 --dry-run
  repo/venv/bin/python repo/experiments/overnight_loop.py --runs 4 --minutes 30
  repo/venv/bin/python repo/experiments/overnight_loop.py --runs 6 --minutes 45 --focus "Push Stage 1-1 blind clears >= 15%"
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = REPO_DIR.parent
DEFAULT_LOG_ROOT = REPO_DIR / "runs" / "overnight"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from experiments.pause_training import default_pause_file, wait_while_paused


def build_prompt(iteration: int, total_runs: int, minutes: int, focus: str) -> str:
    focus_block = f"\nUser focus for this sweep: {focus.strip()}\n" if focus.strip() else ""
    return f"""You are running iteration {iteration}/{total_runs} of an automated Pure-Gym overnight ratchet from the project root (the folder containing `repo/`).

First read:
- `repo/AGENTS.md`
- `repo/STATUS.md`
- The last 5 lines of `repo/experiments/ledger.jsonl`
{focus_block}
Execute EXACTLY ONE Pure-Gym (`real_stage.share == 0.0`) experiment in this session, then stop:
1. Pick the single highest-value next hypothesis from `repo/STATUS.md` (respecting any user focus above and all `AGENTS.md` guardrails — 0% real stages in training, full backwards compatibility, no glitches).
2. Chain training (~{minutes} minutes unless the hypothesis explicitly calls for a shorter/longer budget) and the standardized blind benchmark (`experiments/bench.py`) into ONE shell command that redirects verbose stdout/stderr to a log file in the run directory and prints only the concise summary at the end. Do not poll `manage_task` in a loop.
3. Append one structured JSON line to `repo/experiments/ledger.jsonl` with neutral technical `hypothesis` and `finding` fields, and prune redundant intermediate snapshots if the run is not promoted.
4. Update `repo/STATUS.md` (<= 100 lines) with the latest result, any promotion, updated blockers, and a concrete, ready-to-run `Next Step` for iteration {iteration + 1}.
5. Run `cd repo && venv/bin/python -m unittest discover -s tests` and verify all tests pass.
6. Stop after this single experiment and print a concise 5-line summary (run_id, composite score, Stage 1-1 / 1-2 metrics, promoted or held, and next step). Do NOT start a second training run in this session.
"""


def find_agy(explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in (shutil.which("agy"), str(Path.home() / ".local" / "bin" / "agy")):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit("Could not find `agy` binary. Pass --agy /path/to/agy.")


def run_once(
    agy_bin: str,
    model: str,
    timeout: str,
    mode: str,
    yolo: bool,
    prompt: str,
    log_path: Path,
    use_caffeinate: bool,
) -> int:
    cmd: list[str] = []
    if use_caffeinate and shutil.which("caffeinate"):
        cmd.extend(["caffeinate", "-i"])
    cmd.extend([
        agy_bin,
        "--model", model,
        "--print-timeout", timeout,
        "--output-format", "text",
    ])
    if yolo:
        cmd.append("--dangerously-skip-permissions")
    else:
        cmd.extend(["--mode", mode])
    cmd.append(f"--print={prompt}")

    start = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# Started: {dt.datetime.now().isoformat(timespec='seconds')}\n")
        lf.write(f"# Model: {model} | Mode: {'yolo' if yolo else mode} | Timeout: {timeout}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
        elapsed = time.time() - start
        lf.write(f"\n# Finished: rc={rc} elapsed={elapsed / 60:.1f}m\n")
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run N Kid Icarus Pure-Gym experiments in fresh `agy` sessions."
    )
    parser.add_argument("--runs", type=int, default=4, help="Number of sequential experiments (default: 4)")
    parser.add_argument("--minutes", type=int, default=30, help="Target training minutes per run (default: 30)")
    parser.add_argument("--model", default="gemini-4-neon-medium", help="agy model ID (default: gemini-4-neon-medium)")
    parser.add_argument("--timeout", default="90m", help="Per-session --print-timeout (default: 90m)")
    parser.add_argument("--max-hours", type=float, default=8.0, help="Stop starting new runs after this many hours (default: 8.0)")
    parser.add_argument("--max-failures", type=int, default=2, help="Abort after N consecutive failures (default: 2)")
    parser.add_argument("--mode", default="auto", choices=["auto", "accept-edits", "plan"], help="agy execution mode (default: auto)")
    parser.add_argument("--yolo", action="store_true", help="Pass --dangerously-skip-permissions instead of --mode")
    parser.add_argument("--focus", default="", help="Optional goal/focus note passed into each iteration prompt")
    parser.add_argument("--no-caffeinate", action="store_true", help="Do not wrap each run with macOS caffeinate -i")
    parser.add_argument("--agy", default=None, help="Explicit path to agy binary")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned command and prompt without running")
    args = parser.parse_args()

    agy_bin = find_agy(args.agy)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = DEFAULT_LOG_ROOT / stamp

    print(f"Overnight Fresh-Session Ratchet: runs={args.runs}, minutes={args.minutes}, model={args.model}, max_hours={args.max_hours}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Logs dir:     {log_dir}")

    if args.dry_run:
        sample = build_prompt(1, args.runs, args.minutes, args.focus)
        mode_flag = "--dangerously-skip-permissions" if args.yolo else f"--mode {args.mode}"
        caff = "caffeinate -i " if (not args.no_caffeinate and shutil.which("caffeinate")) else ""
        print("\n--- DRY RUN COMMAND ---")
        print(f"{caff}{agy_bin} --model {args.model} --print-timeout {args.timeout} --output-format text {mode_flag} --print=<PROMPT>")
        print("\n--- DRY RUN PROMPT (iteration 1) ---")
        print(sample)
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    pause_file = default_pause_file()
    sweep_start = time.time()
    consecutive_failures = 0

    try:
        for i in range(1, args.runs + 1):
            paused = wait_while_paused(pause_file, label="overnight")
            if paused > 0.0:
                sweep_start += paused
            elapsed_hours = (time.time() - sweep_start) / 3600.0
            if i > 1 and elapsed_hours >= args.max_hours:
                print(f"\nReached --max-hours ({args.max_hours}h) after {i - 1} runs. Stopping cleanly.")
                break

            print(f"\n{'=' * 72}\nIteration {i}/{args.runs} — {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (elapsed {elapsed_hours:.2f}h)\n{'=' * 72}")
            prompt = build_prompt(i, args.runs, args.minutes, args.focus)
            log_path = log_dir / f"iter_{i:02d}.log"
            rc = run_once(
                agy_bin=agy_bin,
                model=args.model,
                timeout=args.timeout,
                mode=args.mode,
                yolo=args.yolo,
                prompt=prompt,
                log_path=log_path,
                use_caffeinate=not args.no_caffeinate,
            )
            if rc == 0:
                consecutive_failures = 0
                print(f"\nIteration {i}/{args.runs} completed cleanly (log: {log_path}).")
            else:
                consecutive_failures += 1
                print(f"\nIteration {i}/{args.runs} exited with code {rc} (consecutive failures: {consecutive_failures}/{args.max_failures}, log: {log_path}).")
                if consecutive_failures >= args.max_failures:
                    print("Aborting sweep due to repeated failures.")
                    return rc
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl-C). Exiting cleanly.")
        return 130

    total_h = (time.time() - sweep_start) / 3600.0
    print(f"\nSweep complete in {total_h:.2f}h. Logs saved in {log_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
