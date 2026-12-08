# Kid Icarus Solver

Training a local PyTorch reinforcement learning policy to play NES *Kid Icarus* with genuine, reactive skill — **zero memorization, zero glitches, 0% real stages in training**.

## Core Principle: Pure Gym + Blind Evaluation

- **Training (`0%` real stages):** The agent trains exclusively on procedurally generated, provably beatable NES levels written directly into emulator RAM (`experiments/fake_levels/`, `experiments/train_gym/`). `tests/test_real_stage.py` enforces `real_stage.share == 0.0`.
- **Evaluation (`100%` blind zero-shot):** Real Stage 1 and Stage 2 are strictly held out and never seen during training. Models are benchmarked on held-out procedural levels (`test-1`), random-HP nose rooms, and real Stage 1 / Stage 2 under both standard play and anti-memorization noise (random start delay + 5% controller bumps).
- **100% local Apple Silicon compute:** Runs Stable-Retro (FCEUmm) in parallel on CPU feeding PyTorch (`mps`) on Mac. No cloud GPUs.
- **ROM excluded:** Supply your own legally obtained NES ROM and place it as `Kid Icarus.nes` in the parent directory beside `repo/`. No ROMs, savestates, or game assets are committed.

## Repository Layout

- `src/` — Tested foundation: deterministic Stable-Retro wrapper (`emulator.py`), byte-identical replay verifier (`replay.py`), RAM state reader (`state.py`), audio/video watch window (`watch.py`), and hardware constants loader (`constants.py`).
- `rules/constants.yaml` — Verified NES memory addresses, ROM/core hashes, and replay/watch constants read by `src/`.
- `tests/` — Foundation correctness, Pure Gym anti-leakage, replay fingerprint pins, `src/` isolation, ledger schema validation, and backwards-compatibility tests for historical checkpoints.
- `experiments/` — Procedural level maker (`fake_levels/`), map & enemy encoders (`train_screen/`), PPO gym trainer (`train_gym/`), unified benchmark & failure diagnostics (`bench.py`), on-demand / head-to-head video renderer (`render_video.py`), and append-only experiment ledger (`ledger.jsonl`).
- `wiki/` & `docs/` — NES hardware/ROM reverse-engineering references (`01-EM`, `08-KI`, `10-EW`, `enemy-tables-guide.md`) and experiment history (`docs/history.md`).
- `STATUS.md` — Living dashboard (current champion, leaderboard, active blockers, next step).

## Quick Commands (run from `repo/`)

```bash
# Run full test suite
venv/bin/python -m unittest discover -s tests

# Benchmark any checkpoint (held-out gym + nose rooms + blind Stage 1 & Stage 2 + failure diagnostics)
venv/bin/python -m experiments.bench 34 copy=model_at_30_minutes seed=100 --no-ledger

# Render a single model or head-to-head race on Stage 1 or Stage 2
venv/bin/python -m experiments.render_video single 34 copy=model_at_30_minutes stage=1 seed=100 view=both
venv/bin/python -m experiments.render_video h2h 34 41 copy_a=model_at_30_minutes copy_b=model_at_210_minutes stage=1 seed=100
```
