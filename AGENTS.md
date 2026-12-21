# AGENTS.md: Operating Contract for the Kid Icarus Solver

Minimal Effective Ratchet operating contract. See `STATUS.md` for current champion/blockers and `docs/history.md` for prior experiment lessons (`001`–`042`).

## 1. Mission & Non-Negotiable Boundaries

Train a neural network to play NES *Kid Icarus* with **genuine, reactive skill — never memorization or brute-force scripts**.

- **Pure Gym (0% real stages in training):** Real Stage 1, Stage 2, and later stages are strictly held out as blind zero-shot evaluation exams (`tests/test_real_stage.py`).
- **No glitches or cheats:** Winning runs must not exploit wall-clips or game-breaking bugs.
- **100% local Mac compute:** All training and evaluation run locally on the user's Macs (M5 Pro workbench/overnight, M1 MacBook Pro remote worker). No cloud GPUs.
- **ROM stays outside git:** `../Kid Icarus.nes` sits beside `repo/` and is never committed.
- **Training freedoms allowed:** Reading RAM for structured world/entity views, procedural gym levels, behavior cloning (BC) warm-starts from the gym's own proven search routes, recurrent/custom PyTorch policies, and free reward/hyperparameter experimentation.

## 2. Two Lanes

- **Foundation (`src/` + `tests/`):** Strictly tested. Never weaken a failing test to make a run go green; fix the code or ask the user. `src/` must never import from `experiments/` (`tests/test_env_parity.py`).
- **Experiments (`experiments/`):** Fast, hypothesis-driven iteration. No prose ceremony, no per-ablation videos, no hyperparameter locks.

## 3. Mandatory Safeguards (Timeline, Reproducibility, Style & Backwards Compatibility)

1. **Structured experiment ledger (`experiments/ledger.jsonl`):** Every benchmarked run appends one JSON line containing `run_id`, `copy`, `timestamp`, `git_commit`, `machine`, `seed`, `parent`, `obs_version`, `arch`, standardized eval metrics, failure diagnostics, and **two plain-English fields**:
   - `hypothesis` (1–2 sentences: what changed and why)
   - `finding` (1–2 sentences: what happened and what we learned)
2. **Neutral technical prose only:** Never quote user chat messages or casual remarks verbatim in code, comments, commit messages, `ledger.jsonl`, or docs. Record technical rationale and decisions cleanly in neutral engineering language.
3. **Retroactive replay & video guarantee:** Never break loading or stepping older saved models (`tests/test_env_parity.py`). Version observation/action/architecture changes cleanly so any historical model (e.g., `034@30`) can be run head-to-head against any newer model on the same seed and rendered to video on demand (`experiments/render_video.py`).
4. **Compact checkpoint retention:** Keep `config.yaml` + one compact weights-only `best_model.zip` (~2–4 MB) per experiment permanently. Prune only redundant intermediate snapshots of non-promoted runs. Never delete historical runs `001`–`042`.
5. **Living status (`STATUS.md`):** Overwritten (not append-only), kept <= 100 lines: current champion, top-5 leaderboard, active hypothesis, known blockers, and next step.
6. **Champion ratchet:** Only promote a checkpoint to champion when it improves on the standardized blind benchmark (`experiments/bench.py`).

## 4. Environment & Git Rules

- **Virtual environment:** Always use `repo/venv/bin/python`. Never install into system Python.
- **Single branch (`main`):** Do not create or switch branches unless asked. Commit and push only when asked.
- **Links in conversation:** Display file paths relative to the project root (the folder containing `repo/`), e.g., `repo/STATUS.md`.
- **Full test suite:** Run `cd repo && venv/bin/python -m unittest discover -s tests` before calling work complete.

## 5. Token Hygiene & Multi-Experiment Sweeps

- **Keep threads short (1–2 experiments per thread):** `repo/STATUS.md` and `repo/experiments/ledger.jsonl` carry all experiment state across sessions. Do not keep a single conversation open across 4+ PPO runs — long waits expire the prompt cache and cause 350K–500K uncached re-prefills on wakeup.
- **Model selection:** Default routine PPO/reward sweeps to `Gemini 4 Neon (Medium)` (`gemini-4-neon-medium`); reserve `High` for major observation/architecture upgrades or hard diagnostics. Use `flash` for read-only research/log-inspection subagents.
- **Chain `train && bench` into one command:** Redirect verbose training/benchmark stdout to a log file inside the run folder and print only the final summary (`tail -n 50`). Never poll `manage_task` in a loop.
- **Compact or rotate before long waits:** If an active thread is past ~100K–150K context, run `/compact` before launching a long training run — or wrap up `STATUS.md` and start a fresh thread.
- **Guiding the user to run continuous / multi-experiment sweeps:** Whenever the user asks to run an overnight, continuous, or multi-experiment training sweep, do **not** run 4+ sequential experiments inside one `/goal` thread. Instead, give them a ready-to-run terminal command (run from the project root, the folder containing `repo/`) for `repo/experiments/continuous_train.py`, which launches one fresh `agy` session per experiment (starting clean at ~18K context with `caffeinate -i`, Gemini Neon High Director reviews between rounds, and per-run logs in `repo/runs/overnight/<timestamp>/`):
  - Preview command: `repo/venv/bin/python repo/experiments/continuous_train.py --dry-run`
  - Continuous training (default: Gemini Neon High Director after every 30m run): `repo/venv/bin/python repo/experiments/continuous_train.py`
  - Bounded/focused sweep (customize `--waves`, `--runs`, `--minutes`, `--max-hours`, `--focus`, or `--model`): `repo/venv/bin/python repo/experiments/continuous_train.py --waves 3 --runs 4 --minutes 45 --focus "<goal>"`
  - Add `--yolo` only if the user explicitly wants unattended auto-approval without permission prompts (default `--mode auto` uses saved workspace grants).
