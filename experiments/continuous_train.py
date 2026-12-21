#!/usr/bin/env python3
"""Run continuous, autonomous Pure-Gym training with Gemini Neon High Director reviews.

Architecture:
  - Inner loop (Tactical Worker, default `gemini-4-neon-medium`):
      Runs `--runs` sequential Pure-Gym experiments in fresh `agy` sessions
      (~18K start context each) so prompt caches stay cheap and clean.
  - Outer loop (Strategist / Director, default `gemini-4-neon-high`):
      After each round of `--runs` experiments (default: 1, i.e., after EVERY run),
      runs a fresh Director session with a structured digest of the ledger results +
      `STATUS.md`. The Director diagnoses patterns, updates `STATUS.md`, and writes
      `wave_<W+1>_plan.json` with custom prompts and time budgets for the next round
      (or sets `stop_campaign: true`).
  - Wave Auto-Commit:
      When `--commit` is active (default ON for continuous / multi-wave runs), verifies
      the full unit test suite passes and commits the progression cleanly to `main`
      (and optionally pushes with `--push`).

Usage (from the project root, the folder containing repo/):
  # Preview continuous training (Gemini Neon High Director after every single 30m run):
  repo/venv/bin/python repo/experiments/continuous_train.py --dry-run

  # Run continuous training (default: --continuous --runs 1 --minutes 30):
  repo/venv/bin/python repo/experiments/continuous_train.py

  # Run a bounded 3-wave x 4-run autonomous campaign:
  repo/venv/bin/python repo/experiments/continuous_train.py --waves 3 --runs 4 --minutes 45 --max-hours 16
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = REPO_DIR.parent
DEFAULT_LOG_ROOT = REPO_DIR / "runs" / "overnight"
LEDGER_PATH = REPO_DIR / "experiments" / "ledger.jsonl"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from experiments.pause_training import default_pause_file, wait_while_paused

BLOCKED_COMMIT_EXTS = {".nes", ".fds", ".zip", ".pt", ".pth", ".ckpt", ".mp4", ".mov", ".mkv", ".wav"}
MAX_UNTRACKED_COMMIT_BYTES = 5 * 1024 * 1024


def load_recent_ledger(n: int, ledger_path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    """Return the last `n` parsed JSON entries from ledger.jsonl."""
    if n <= 0 or not ledger_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries[-n:]


def format_wave_digest(entries: list[dict[str, Any]]) -> str:
    """Render a compact, high-signal markdown summary of recent ledger entries."""
    if not entries:
        return "_No new ledger entries found for this wave._"
    lines = [
        "| Run / Copy | Comp | S1-1 b/n clears (med) | S1-2 b/n med (falls) | 1-3 / 3-1 med | Low-HP | Kills | Nose |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    notes: list[str] = []
    for e in entries:
        rid = e.get("run_id", "?")
        cp = e.get("copy", "?")
        m = e.get("metrics", {})
        comp = e.get("composite_score", m.get("composite_score", "-"))
        s1 = m.get("stage1", {})
        s1n = m.get("stage1_noisy", {})
        s2 = m.get("stage2", {})
        s2n = m.get("stage2_noisy", {})
        s13 = m.get("stage1_3", {})
        s31 = m.get("stage3_1", {})
        gl = m.get("gym_low_hp", {})
        ge = m.get("gym_enemies", {})
        nr = m.get("nose_room_random_hp", {})
        s2f = s2.get("endings", {}).get("died_fall", 0)
        s2nf = s2n.get("endings", {}).get("died_fall", 0)
        low_hp_str = f"{gl.get('rate', 0) * 100:.1f}%" if gl else "-"
        kills_str = f"{ge.get('mean_kills', 0):.2f}" if ge else "-"
        nose_str = f"{nr.get('rate', 0) * 100:.0f}%" if nr else "-"
        lines.append(
            f"| `{rid}/{cp}` | {comp} | "
            f"{s1.get('clears', '-')}/{s1n.get('clears', '-')} ({s1.get('median_px', '-')}/{s1n.get('median_px', '-')}) | "
            f"{s2.get('median_px', '-')}/{s2n.get('median_px', '-')} ({s2f}/{s2nf}) | "
            f"{s13.get('median_px', '-')} / {s31.get('median_px', '-')} | "
            f"{low_hp_str} | {kills_str} | {nose_str} |"
        )
        hyp = str(e.get("hypothesis", "")).strip()
        fnd = str(e.get("finding", "")).strip()
        notes.append(f"- **`{rid}/{cp}`**\n  - Hypothesis: {hyp}\n  - Finding: {fnd}")
    return "\n".join(lines) + "\n\n" + "\n".join(notes)


def build_prompt(
    iteration: int,
    total_runs: int,
    minutes: int,
    focus: str,
    wave: int = 1,
    total_waves: int = 1,
    wave_strategy: str = "",
) -> str:
    if total_waves <= 0:
        wave_tag = f" (round {wave}, continuous)"
    elif total_waves > 1:
        wave_tag = f" (wave {wave}/{total_waves})"
    else:
        wave_tag = ""
    strategy_block = f"\nRound {wave} strategic thesis (from Director review): {wave_strategy.strip()}\n" if wave_strategy.strip() else ""
    focus_block = f"\nAssigned focus for this run: {focus.strip()}\n" if focus.strip() else ""
    return f"""You are running iteration {iteration}/{total_runs}{wave_tag} of an automated Pure-Gym continuous ratchet from the project root (the folder containing `repo/`).

First read:
- `repo/AGENTS.md`
- `repo/STATUS.md`
- The last 5 lines of `repo/experiments/ledger.jsonl`
{strategy_block}{focus_block}
Execute EXACTLY ONE Pure-Gym (`real_stage.share == 0.0`) experiment in this session, then stop:
1. Pick the single highest-value next hypothesis aligned with the assigned focus above and `repo/STATUS.md` (respecting all `AGENTS.md` guardrails — 0% real stages in training, full backwards compatibility, no glitches).
2. Chain training (~{minutes} minutes unless the hypothesis explicitly calls for a shorter/longer budget) and the standardized blind benchmark (`experiments/bench.py`) into ONE shell command that redirects verbose stdout/stderr to a log file in the run directory and prints only the concise summary at the end. Do not poll `manage_task` in a loop.
3. Append one structured JSON line to `repo/experiments/ledger.jsonl` with neutral technical `hypothesis` and `finding` fields, and prune redundant intermediate snapshots if the run is not promoted.
4. Update `repo/STATUS.md` (<= 100 lines) with the latest result, any promotion, updated blockers, and a concrete, ready-to-run `Next Step` for iteration {iteration + 1}.
5. Run `cd repo && venv/bin/python -m unittest discover -s tests` and verify all tests pass.
6. Stop after this single experiment and print a concise 5-line summary (run_id, composite score, Stage 1-1 / 1-2 metrics, promoted or held, and next step). Do NOT start a second training run in this session.
"""


def build_director_prompt(
    wave: int,
    total_waves: int,
    runs_per_wave: int,
    default_minutes: int,
    overall_focus: str,
    digest: str,
    plan_path: Path,
    is_final: bool,
) -> str:
    focus_line = f"\nOverall campaign goal from user: {overall_focus.strip()}\n" if overall_focus.strip() else ""
    wave_label = f"Round {wave} (continuous)" if total_waves <= 0 else f"Wave {wave}/{total_waves}"
    next_label = f"Round {wave + 1}" if total_waves <= 0 else f"Wave {wave + 1}/{total_waves}"
    next_wave_instr = (
        f"This was the FINAL wave ({wave_label}). Synthesize the full campaign results and set `\"stop_campaign\": true` and `\"runs\": []`."
        if is_final
        else (
            f"Design {next_label} ({runs_per_wave} sequential experiment{'s' if runs_per_wave != 1 else ''}, default ~{default_minutes}m each). "
            f"Think like a research director, not a blind grid-searcher: if the previous round plateaued on hyperparameter tweaks, "
            f"pivot to a structural lever (weight souping, curriculum/gym mix, reward decomposition, observation/architecture change, or targeted failure-bin fix) "
            f"while staying 100% Pure-Gym (`real_stage.share == 0.0`, no glitches, full backwards compatibility)."
        )
    )
    return f"""You are the Research Director reviewing {wave_label} of an autonomous Pure-Gym training campaign from the project root (the folder containing `repo/`).

First read:
- `repo/AGENTS.md`
- `repo/STATUS.md`
- The last {max(8, runs_per_wave * 2)} lines of `repo/experiments/ledger.jsonl`
{focus_line}
Here is the digest of runs completed in Wave {wave}:

{digest}

Your job in this Director review session (DO NOT launch any training runs yourself):
1. Analyze the full arc of Wave {wave}: what actually improved blind generalization, what traded off against what, and what the real root-cause bottleneck is now.
2. {next_wave_instr}
3. Update `repo/STATUS.md` (<= 100 lines) with the wave synthesis and the concrete plan for the next wave (or final campaign summary if stopping).
4. Write a valid JSON file to `{plan_path}` with this EXACT schema:
```json
{{
  "wave_summary": "2-3 sentences in neutral technical prose summarizing what Wave {wave} achieved and learned.",
  "strategy": "1-2 sentences describing the strategic thesis for Wave {wave + 1} (or final recommendation if stopping).",
  "stop_campaign": false,
  "stop_reason": "",
  "runs": [
    {{
      "minutes": {default_minutes},
      "focus": "Concrete, self-contained experiment direction (parent checkpoint, key lever/config changes, and success criterion) for run 1 of Wave {wave + 1}."
    }}
  ]
}}
```
   - Provide exactly {0 if is_final else runs_per_wave} entries in `"runs"`.
   - Set `"stop_campaign": true` early only if the campaign goal is fully achieved or genuinely blocked on human input.
5. Run `cd repo && venv/bin/python -m unittest discover -s tests` if you touched any code, and stop with a concise 5-line Director summary.
"""


def parse_wave_plan(
    plan_path: Path,
    expected_runs: int,
    default_minutes: int,
    fallback_focus: str,
) -> dict[str, Any]:
    """Load and validate the Director's JSON plan, falling back cleanly on error."""
    fallback = {
        "wave_summary": "Director plan unavailable; continuing with default focus from STATUS.md.",
        "strategy": fallback_focus or "Follow Next Step in repo/STATUS.md.",
        "stop_campaign": False,
        "stop_reason": "",
        "runs": [{"minutes": default_minutes, "focus": fallback_focus} for _ in range(expected_runs)],
        "parsed_ok": False,
    }
    if not plan_path.is_file():
        return fallback
    try:
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return fallback
    except Exception:
        return fallback

    stop_campaign = bool(raw.get("stop_campaign", False))
    raw_runs = raw.get("runs", [])
    cleaned_runs: list[dict[str, Any]] = []
    if isinstance(raw_runs, list):
        for item in raw_runs[:expected_runs]:
            if isinstance(item, dict):
                mins = item.get("minutes", default_minutes)
                try:
                    mins = max(5, min(180, int(mins)))
                except (TypeError, ValueError):
                    mins = default_minutes
                focus = str(item.get("focus", "")).strip() or fallback_focus
                cleaned_runs.append({"minutes": mins, "focus": focus})
            elif isinstance(item, str) and item.strip():
                cleaned_runs.append({"minutes": default_minutes, "focus": item.strip()})

    while not stop_campaign and len(cleaned_runs) < expected_runs:
        cleaned_runs.append({"minutes": default_minutes, "focus": fallback_focus})

    return {
        "wave_summary": str(raw.get("wave_summary", "")).strip() or fallback["wave_summary"],
        "strategy": str(raw.get("strategy", "")).strip() or fallback["strategy"],
        "stop_campaign": stop_campaign,
        "stop_reason": str(raw.get("stop_reason", "")).strip(),
        "runs": cleaned_runs,
        "parsed_ok": True,
    }


def auto_commit_wave(
    wave: int,
    total_waves: int,
    summary: str,
    *,
    push: bool = False,
    repo_dir: Path = REPO_DIR,
    python_bin: str = sys.executable,
    run_tests: bool = True,
) -> tuple[bool, str]:
    """Verify unit tests pass, then safely commit tracked/clean wave progression."""
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        return False, f"git status failed: {status.stderr.strip()}"
    lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    if not lines:
        return False, "nothing to commit"

    # Safety check: refuse to auto-commit large or binary untracked artifacts
    for ln in lines:
        code = ln[:2]
        rel = ln[3:].strip().strip('"')
        if "->" in rel:
            rel = rel.split("->", 1)[1].strip().strip('"')
        candidate = repo_dir / rel
        if code == "??" and candidate.is_file():
            if candidate.suffix.lower() in BLOCKED_COMMIT_EXTS:
                return False, f"refusing to auto-commit blocked file type: {rel}"
            if candidate.stat().st_size > MAX_UNTRACKED_COMMIT_BYTES:
                return False, f"refusing to auto-commit large untracked file (>5MB): {rel}"

    if run_tests:
        test_res = subprocess.run(
            [python_bin, "-m", "unittest", "discover", "-s", "tests"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if test_res.returncode != 0:
            return False, "unit tests failed; skipped auto-commit"

    add_res = subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), capture_output=True, text=True, check=False)
    if add_res.returncode != 0:
        return False, f"git add failed: {add_res.stderr.strip()}"

    short_summary = " ".join(summary.split())
    if len(short_summary) > 72:
        short_summary = short_summary[:69].rstrip() + "..."
    if total_waves <= 0:
        title = f"Continuous round {wave}: {short_summary or 'log round progression'}"
    else:
        title = f"Overnight wave {wave}/{total_waves}: {short_summary or 'log wave progression'}"
    commit_res = subprocess.run(
        ["git", "commit", "-m", title],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if commit_res.returncode != 0:
        return False, f"git commit failed: {(commit_res.stderr or commit_res.stdout).strip()}"

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    if push:
        push_res = subprocess.run(
            ["git", "push", "origin", "main"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if push_res.returncode != 0:
            return True, f"committed {sha} (push failed: {push_res.stderr.strip()})"
        return True, f"committed {sha} and pushed to origin/main"

    return True, f"committed {sha} locally on main"


def append_campaign_summary(
    summary_path: Path,
    wave: int,
    total_waves: int,
    digest: str,
    plan: dict[str, Any] | None,
    commit_note: str,
) -> None:
    """Append a human-readable wave report to `campaign_summary.md`."""
    wave_heading = f"Round {wave}" if total_waves <= 0 else f"Wave {wave}/{total_waves}"
    header = "" if summary_path.exists() else f"# Continuous Training Campaign Summary\n\nStarted: {dt.datetime.now().isoformat(timespec='seconds')}\n"
    parts = [header, f"\n## {wave_heading} ({dt.datetime.now().strftime('%Y-%m-%d %H:%M')})\n\n", digest, "\n"]
    if plan is not None:
        parts.append(f"\n### Director Review\n- **Summary:** {plan['wave_summary']}\n- **Next Strategy:** {plan['strategy']}\n")
        if plan.get("stop_campaign"):
            parts.append(f"- **Campaign Stopped:** {plan.get('stop_reason') or 'final wave / goal reached'}\n")
        elif plan.get("runs"):
            parts.append("- **Next Wave Plan:**\n")
            for idx, r in enumerate(plan["runs"], 1):
                parts.append(f"  {idx}. ({r['minutes']}m) {r['focus']}\n")
    if commit_note:
        parts.append(f"- **Git:** {commit_note}\n")
    with summary_path.open("a", encoding="utf-8") as f:
        f.write("".join(parts))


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
        description="Run continuous Kid Icarus Pure-Gym training with Gemini Neon High Director reviews and wave commits."
    )
    parser.add_argument("--continuous", action="store_true", help="Run continuously until stopped (sets --waves 0 and --max-hours 0)")
    parser.add_argument("--waves", type=int, default=0, help="Number of outer-loop waves (0 = continuous until stopped; default: 0)")
    parser.add_argument("--runs", type=int, default=1, help="Experiments per wave before Director review (default: 1)")
    parser.add_argument("--minutes", type=int, default=30, help="Target training minutes per run (default: 30)")
    parser.add_argument("--model", default="gemini-4-neon-medium", help="Worker agy model ID (default: gemini-4-neon-medium)")
    parser.add_argument("--director-model", default="gemini-4-neon-high", help="End-of-wave Strategist model ID (default: gemini-4-neon-high)")
    parser.add_argument("--timeout", default="90m", help="Per-worker --print-timeout (default: 90m)")
    parser.add_argument("--director-timeout", default="20m", help="Per-Director-review --print-timeout (default: 20m)")
    parser.add_argument("--max-hours", type=float, default=0.0, help="Stop starting new runs after this many active hours (0 = unlimited; default: 0)")
    parser.add_argument("--max-failures", type=int, default=2, help="Abort after N consecutive failures (default: 2)")
    parser.add_argument("--mode", default="auto", choices=["auto", "accept-edits", "plan"], help="agy execution mode (default: auto)")
    parser.add_argument("--yolo", action="store_true", help="Pass --dangerously-skip-permissions instead of --mode")
    parser.add_argument("--focus", default="", help="Optional overall goal/focus note for the sweep/campaign")
    parser.add_argument("--review-last", action="store_true", help="Also run a Director review after the final wave (auto-enabled when continuous or --waves > 1)")
    parser.add_argument("--commit", dest="commit", action="store_true", default=None, help="Auto-commit test-passing progression after each wave (default ON when continuous or --waves > 1)")
    parser.add_argument("--no-commit", dest="commit", action="store_false", help="Disable auto-commit after each wave")
    parser.add_argument("--push", action="store_true", help="Push to origin/main after each wave commit (requires commit enabled)")
    parser.add_argument("--no-caffeinate", action="store_true", help="Do not wrap each run with macOS caffeinate -i")
    parser.add_argument("--agy", default=None, help="Explicit path to agy binary")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned commands and prompts without running")
    args = parser.parse_args()

    if args.continuous:
        args.waves = 0
        args.max_hours = 0.0

    is_continuous = args.waves <= 0
    has_time_limit = args.max_hours > 0.0
    do_commit = (is_continuous or args.waves > 1) if args.commit is None else bool(args.commit)
    do_review_last = bool(args.review_last or is_continuous or args.waves > 1)
    agy_bin = find_agy(args.agy)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = DEFAULT_LOG_ROOT / stamp

    waves_desc = "continuous" if is_continuous else str(args.waves)
    hours_desc = f"{args.max_hours}h" if has_time_limit else "unlimited"
    print(
        f"Continuous Fresh-Session Ratchet: waves={waves_desc}, runs/wave={args.runs}, "
        f"minutes={args.minutes}, worker={args.model}, director={args.director_model}, "
        f"max_hours={hours_desc}, commit={do_commit}, push={args.push}"
    )
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Logs dir:     {log_dir}")

    if args.dry_run:
        sample_worker = build_prompt(1, args.runs, args.minutes, args.focus, wave=1, total_waves=args.waves)
        sample_director = build_director_prompt(
            wave=1,
            total_waves=args.waves,
            runs_per_wave=args.runs,
            default_minutes=args.minutes,
            overall_focus=args.focus,
            digest=format_wave_digest(load_recent_ledger(min(args.runs, 4))),
            plan_path=log_dir / "wave_02_plan.json",
            is_final=(not is_continuous and args.waves == 1),
        )
        mode_flag = "--dangerously-skip-permissions" if args.yolo else f"--mode {args.mode}"
        caff = "caffeinate -i " if (not args.no_caffeinate and shutil.which("caffeinate")) else ""
        print("\n--- DRY RUN WORKER COMMAND ---")
        print(f"{caff}{agy_bin} --model {args.model} --print-timeout {args.timeout} --output-format text {mode_flag} --print=<WORKER_PROMPT>")
        if is_continuous or args.waves > 1 or do_review_last:
            print("\n--- DRY RUN DIRECTOR COMMAND ---")
            print(f"{caff}{agy_bin} --model {args.director_model} --print-timeout {args.director_timeout} --output-format text {mode_flag} --print=<DIRECTOR_PROMPT>")
        print("\n--- DRY RUN WORKER PROMPT (wave 1, iter 1) ---")
        print(sample_worker)
        if is_continuous or args.waves > 1 or do_review_last:
            print("\n--- DRY RUN DIRECTOR PROMPT (after wave 1) ---")
            print(sample_director)
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    summary_path = log_dir / "campaign_summary.md"
    pause_file = default_pause_file()
    sweep_start = time.time()
    consecutive_failures = 0

    wave_strategy = ""
    current_wave_runs = [{"minutes": args.minutes, "focus": args.focus} for _ in range(args.runs)]

    try:
        w = 0
        while is_continuous or w < args.waves:
            w += 1
            paused = wait_while_paused(pause_file, label="continuous")
            if paused > 0.0:
                sweep_start += paused

            elapsed_hours = (time.time() - sweep_start) / 3600.0
            if has_time_limit and w > 1 and elapsed_hours >= args.max_hours:
                print(f"\nReached --max-hours ({args.max_hours}h) before Wave {w}. Stopping cleanly.")
                break

            ledger_before = len(load_recent_ledger(10_000))
            wave_completed_runs = 0
            hit_time_limit = False

            for i in range(1, len(current_wave_runs) + 1):
                paused = wait_while_paused(pause_file, label="continuous")
                if paused > 0.0:
                    sweep_start += paused
                elapsed_hours = (time.time() - sweep_start) / 3600.0
                if has_time_limit and (w > 1 or i > 1) and elapsed_hours >= args.max_hours:
                    print(f"\nReached --max-hours ({args.max_hours}h) during Wave {w} after {i - 1} runs. Stopping cleanly.")
                    hit_time_limit = True
                    break

                run_spec = current_wave_runs[i - 1]
                run_minutes = int(run_spec["minutes"])
                run_focus = str(run_spec["focus"])

                if is_continuous:
                    wave_prefix = f"Round {w} — "
                elif args.waves > 1:
                    wave_prefix = f"Wave {w}/{args.waves} — "
                else:
                    wave_prefix = ""
                print(
                    f"\n{'=' * 72}\n{wave_prefix}Iteration {i}/{len(current_wave_runs)} ({run_minutes}m) "
                    f"— {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (active {elapsed_hours:.2f}h)\n{'=' * 72}"
                )
                prompt = build_prompt(
                    i,
                    len(current_wave_runs),
                    run_minutes,
                    run_focus,
                    wave=w,
                    total_waves=args.waves,
                    wave_strategy=wave_strategy,
                )
                log_name = f"wave_{w:02d}_iter_{i:02d}.log" if (is_continuous or args.waves > 1) else f"iter_{i:02d}.log"
                log_path = log_dir / log_name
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
                    wave_completed_runs += 1
                    print(f"\n{wave_prefix}Iteration {i}/{len(current_wave_runs)} completed cleanly (log: {log_path}).")
                else:
                    consecutive_failures += 1
                    print(
                        f"\n{wave_prefix}Iteration {i}/{len(current_wave_runs)} exited with code {rc} "
                        f"(consecutive failures: {consecutive_failures}/{args.max_failures}, log: {log_path})."
                    )
                    if consecutive_failures >= args.max_failures:
                        print("Aborting sweep due to repeated failures.")
                        return rc

            # Collect wave ledger entries for Director review + campaign summary
            all_after = load_recent_ledger(10_000)
            new_count = max(0, len(all_after) - ledger_before)
            wave_entries = all_after[-new_count:] if new_count > 0 else all_after[-max(1, wave_completed_runs):]
            digest = format_wave_digest(wave_entries)

            is_final_wave = ((not is_continuous) and w == args.waves) or hit_time_limit
            should_review = (not is_final_wave) or do_review_last
            next_plan: dict[str, Any] | None = None

            if should_review and wave_completed_runs > 0:
                paused = wait_while_paused(pause_file, label="continuous")
                if paused > 0.0:
                    sweep_start += paused

                plan_path = log_dir / f"wave_{w + 1:02d}_plan.json"
                director_log = log_dir / f"wave_{w:02d}_director.log"
                director_wave_desc = f"Round {w}" if is_continuous else f"Wave {w}/{args.waves}"
                print(
                    f"\n{'=' * 72}\n{director_wave_desc} Director Review ({args.director_model}) "
                    f"— {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'=' * 72}"
                )
                d_prompt = build_director_prompt(
                    wave=w,
                    total_waves=args.waves,
                    runs_per_wave=args.runs,
                    default_minutes=args.minutes,
                    overall_focus=args.focus,
                    digest=digest,
                    plan_path=plan_path,
                    is_final=is_final_wave,
                )
                d_rc = run_once(
                    agy_bin=agy_bin,
                    model=args.director_model,
                    timeout=args.director_timeout,
                    mode=args.mode,
                    yolo=args.yolo,
                    prompt=d_prompt,
                    log_path=director_log,
                    use_caffeinate=not args.no_caffeinate,
                )
                next_plan = parse_wave_plan(
                    plan_path=plan_path,
                    expected_runs=args.runs,
                    default_minutes=args.minutes,
                    fallback_focus=args.focus,
                )
                print(
                    f"\nDirector review finished (rc={d_rc}, plan_ok={next_plan['parsed_ok']}, log: {director_log}).\n"
                    f"  Summary:  {next_plan['wave_summary']}\n"
                    f"  Strategy: {next_plan['strategy']}"
                )

            commit_note = ""
            if do_commit and wave_completed_runs > 0:
                commit_summary = next_plan["wave_summary"] if next_plan else f"completed {wave_completed_runs} runs"
                ok, msg = auto_commit_wave(w, args.waves, commit_summary, push=args.push)
                commit_note = msg
                print(f"[continuous] round {w} git: {msg} (committed={ok})")

            if is_continuous or args.waves > 1 or do_review_last:
                append_campaign_summary(summary_path, w, args.waves, digest, next_plan, commit_note)

            if hit_time_limit:
                break
            if next_plan is not None:
                if next_plan.get("stop_campaign"):
                    print(f"\nDirector ended campaign after Round {w}: {next_plan.get('stop_reason') or 'complete'}")
                    break
                wave_strategy = next_plan["strategy"]
                current_wave_runs = next_plan["runs"]
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl-C). Exiting cleanly.")
        return 130

    total_h = (time.time() - sweep_start) / 3600.0
    print(f"\nSweep complete in {total_h:.2f}h. Logs saved in {log_dir}")
    if summary_path.exists():
        print(f"Campaign summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
