#!/usr/bin/env python3
"""Pause and resume local Kid Icarus training without burning wall-clock budget.

Usage (from the project root, the folder containing repo/):
  repo/venv/bin/python repo/experiments/pause_training.py pause
  repo/venv/bin/python repo/experiments/pause_training.py resume
  repo/venv/bin/python repo/experiments/pause_training.py status
  repo/venv/bin/python repo/experiments/pause_training.py toggle   # default when no action is given

How it works:
  - Creating the pause sentinel (`repo/runs/.pause`, or `$KID_ICARUS_PAUSE_FILE`)
    tells `experiments/train_gym/train.py` to pause cleanly within ~1s, freeing
    CPU/GPU while shifting its elapsed-time and LR-decay clocks forward so no
    training minutes are lost.
  - `experiments/continuous_train.py` also waits between rounds while paused
    and shifts its `--max-hours` clock accordingly.
  - Removing the sentinel resumes training automatically.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PAUSE_FILE = REPO_DIR / "runs" / ".pause"
PAUSE_ENV_VAR = "KID_ICARUS_PAUSE_FILE"


def default_pause_file() -> Path:
    override = os.environ.get(PAUSE_ENV_VAR, "").strip()
    if override:
        return Path(override)
    return DEFAULT_PAUSE_FILE


def is_paused(pause_file: Path | None = None) -> bool:
    path = pause_file if pause_file is not None else default_pause_file()
    return path.exists()


def wait_while_paused(
    pause_file: Path | None = None,
    *,
    stop_flag: dict | None = None,
    poll_seconds: float = 0.5,
    label: str = "train",
    on_pause: Callable[[], None] | None = None,
) -> float:
    """Block while `pause_file` exists (unless `stop_flag['requested']` is set).

    Returns total seconds spent paused (0.0 if not paused).
    """
    path = pause_file if pause_file is not None else default_pause_file()
    if not path.exists():
        return 0.0
    if stop_flag is not None and stop_flag.get("requested"):
        return 0.0

    pause_start = time.time()
    if on_pause is not None:
        on_pause()
    stamp = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{label}] paused at {stamp} ({path} exists); waiting to resume...", flush=True)

    while path.exists():
        if stop_flag is not None and stop_flag.get("requested"):
            break
        time.sleep(poll_seconds)

    paused_seconds = time.time() - pause_start
    stamp = dt.datetime.now().strftime("%H:%M:%S")
    if stop_flag is not None and stop_flag.get("requested"):
        print(f"[{label}] stop requested while paused ({paused_seconds / 60:.1f}m paused).", flush=True)
    else:
        print(f"[{label}] resumed at {stamp} after {paused_seconds / 60:.1f}m paused.", flush=True)
    return paused_seconds


def _active_training_processes() -> list[str]:
    """Return matching local training / continuous_train processes (best-effort)."""
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,pcpu,etime,command"], text=True)
    except Exception:
        return []
    matches = []
    me = str(os.getpid())
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid, _pcpu, _etime, cmd = parts
        if pid == me or "pause_training.py" in cmd:
            continue
        if (
            "experiments.train_gym.train" in cmd
            or "experiments/continuous_train.py" in cmd
            or "experiments/overnight_loop.py" in cmd
        ):
            matches.append(line.strip())
    return matches


def _set_paused(path: Path, paused: bool) -> None:
    if paused:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(f"paused_at={dt.datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
            print(f"Training PAUSED ({path}). Active runs will idle within ~1s without losing training time.")
        else:
            print(f"Training is already PAUSED ({path}).")
    else:
        if path.exists():
            path.unlink()
            print(f"Training RESUMED (removed {path}).")
        else:
            print(f"Training is already RUNNING (no {path}).")


def _print_status(path: Path) -> None:
    if path.exists():
        age_min = (time.time() - path.stat().st_mtime) / 60.0
        print(f"State: PAUSED ({age_min:.1f}m) — sentinel: {path}")
    else:
        print(f"State: RUNNING — sentinel not set ({path})")
    procs = _active_training_processes()
    if procs:
        print("Active processes:")
        for p in procs:
            print(f"  {p}")
    else:
        print("Active processes: none")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pause, resume, or check Kid Icarus training.")
    parser.add_argument(
        "action",
        nargs="?",
        default="toggle",
        choices=["pause", "on", "resume", "off", "toggle", "status"],
        help="Action to perform (default: toggle)",
    )
    parser.add_argument(
        "--file",
        default=None,
        help=f"Override pause sentinel path (default: ${PAUSE_ENV_VAR} or {DEFAULT_PAUSE_FILE})",
    )
    args = parser.parse_args(argv)
    path = Path(args.file) if args.file else default_pause_file()

    if args.action in ("pause", "on"):
        _set_paused(path, True)
    elif args.action in ("resume", "off"):
        _set_paused(path, False)
    elif args.action == "toggle":
        _set_paused(path, not path.exists())
    elif args.action == "status":
        _print_status(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
