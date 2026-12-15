# Kid Icarus Solver

Training a local PyTorch reinforcement learning policy to play NES *Kid Icarus* with genuine, reactive skill — **zero memorization, zero glitches, 0% real stages in training**.

![Blind Stage 1 gameplay alongside the agent's live structured world view](docs/images/readme-hero-stage1-vision.png)

*A Pure-Gym policy (`034@30`, trained with 0% real-stage exposure) climbing blind Stage 1 alongside its centered 18×16 structured world map and scalar telemetry.*

## Current Status

- **Latest milestone:** [M04 — `obs_version: 3`, Procedural Pickups & 8/100 Blind Stage 1 Clears](MILESTONES.md#m04--obs_version-3-procedural-pickups--8100-blind-stage-1-clears-2026-12-10) (2026-12-10)
- **Current Pure-Gym leaders (blind zero-shot, `seed=100`, 0% real stages):**
  - **Overall Balanced Champion (`057-v2_swarm_steps`):** Stage 1 `2,004 px` med (`4/100` clears), Stage 2 `1,339 px` med, Held-out Gym **90.9% / 93.2%**, Nose **84%**
  - **Stage 1 Clears & Distance (`obs_v3`):** `071@60` **8/100 combined blind Stage 1 clears** (`4/50` blind + `4/50` noisy); `069@75` record **2,102 px** blind / **2,052 px** noisy median (**2,682 px** p90, **100%** side-room survival)
  - **Stage 2 p90 Leader (`obs_v3`):** `072@45` **1,376 px** blind median / record **2,004 px** p90 (`1/50` start stall, `4/100` S1 clears)
- **Latest YouTube video:** [Episode 2 — Eight Blind Clears](https://www.youtube.com/watch?v=zCD6lDqpIhg) ([episode notes & screenshots](docs/video/episodes/ep02-eight-blind-clears/README.md)) • Previous: [Episode 1 — Pure Gym Blind Exam](https://www.youtube.com/watch?v=Jcop0l_52lc) ([all releases](docs/video/README.md) • [MILESTONES.md](MILESTONES.md)).

## Core Principle: Pure Gym + Blind Evaluation

- **Training (`0%` real stages):** The agent trains exclusively on procedurally generated, provably beatable NES levels written directly into emulator RAM (`experiments/fake_levels/`, `experiments/train_gym/`). `tests/test_real_stage.py` enforces `real_stage.share == 0.0`.
- **Evaluation (`100%` blind zero-shot):** Real Stage 1 and Stage 2 are strictly held out and never seen during training. Models are benchmarked on held-out procedural levels (`test-1`), random-HP nose rooms, and real Stage 1 / Stage 2 under both standard play and anti-memorization noise (random start delay + 5% controller bumps).
- **100% local Apple Silicon compute:** Runs Stable-Retro (FCEUmm) in parallel on CPU feeding PyTorch (`mps`) on Mac. No cloud GPUs.
- **ROM excluded:** Supply your own legally obtained NES ROM and place it as `Kid Icarus.nes` in the parent directory beside `repo/`. No ROMs, savestates, or game assets are committed.

![Six procedurally generated Pure Gym training level kinds](docs/images/readme-pure-gym-levels.png)

*Six procedural gym level templates (`long-jumps`, `thin-floors`, `cave`, `low-cave`, `chute`, `up-through`) generated directly in NES RAM. Every training level is verified beatable without taking damage before entering a pool.*

## What the Model Sees (`obs_version: 2` & `MapExtractorV2`)

Instead of learning directly from raw NES pixels, the policy reads a compact, stage-agnostic representation directly from emulator memory:

- **10-channel centered 18×16 world grid** (horizontally wrapped like the NES stage): solid blocks, thin crouch-drop floors, doors, visited trail, off-screen mask, hostile enemy presence/velocity (`vx`, `vy`), hearts, and Pit's active arrows — with zero Stage-1 sprite ID hardcoding so unseen Stage 2+ enemies generalize automatically.
- **10 live hardware body scalars:** sub-tile offset (`x`, `y`), exact velocity (`vx`, `vy`), screen-bottom clearance, health, facing direction, grounded/airborne flag, post-hit invincibility frames, and side-room indicator.
- **Permutation-invariant entity set (`12 × 7`):** processed by a shared per-entity DeepSets MLP with masked max/mean pooling alongside a compact residual wrap-conv backbone (**525K total parameters**, ~2.2 MB checkpoints) and a clean 19-action discrete control space.

![Structured obs_version 2 world grid and live body telemetry](docs/images/readme-model-vision-v2.png)

*Live `obs_version: 2` observation during a blind Stage 1 climb: Pit's centered 18×16 world grid, visited trail, enemy markers, and 10 hardware body telemetry bars.*

## Repository Layout

- `src/` — Tested foundation: deterministic Stable-Retro wrapper (`emulator.py`), byte-identical replay verifier (`replay.py`), RAM state reader (`state.py`), audio/video watch window (`watch.py`), and hardware constants loader (`constants.py`).
- `rules/constants.yaml` — Verified NES memory addresses, ROM/core hashes, and replay/watch constants read by `src/`.
- `tests/` — Foundation correctness, Pure Gym anti-leakage, replay fingerprint pins, `src/` isolation, observation parity, ledger schema validation, and backwards-compatibility tests for historical checkpoints.
- `experiments/` — Procedural level maker (`fake_levels/`), map & enemy encoders (`train_screen/`), PPO gym trainer & BC warm-start (`train_gym/`), unified benchmark & failure diagnostics (`bench.py`), on-demand / head-to-head video renderer (`render_video.py`), and append-only experiment ledger (`ledger.jsonl`).
- `wiki/` & `docs/` — NES hardware/ROM reverse-engineering references (`01-EM`, `08-KI`, `10-EW`), experiment history (`docs/history.md`), README diagrams (`docs/images/`), and YouTube video specs & episode archives (`docs/video/`).
- `tools/video/` — Standalone local Kokoro-82M narration, 4-layer verification, `-14.0 LUFS` audio mastering, and 1080p60 HUD video production pipeline (run via `uv`; rendered media stays outside git).
- `MILESTONES.md` & `STATUS.md` — Public milestone log (with YouTube links) and live training dashboard.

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

## Disclaimer

This is an independent, non-commercial reinforcement learning research project and is not affiliated with, endorsed by, or sponsored by Nintendo Co., Ltd. *Kid Icarus*, *NES*, and related names and characters are trademarks and copyrights of Nintendo. This repository does not include or distribute any game ROMs, savestates, or copyrighted game assets; users must supply their own legally obtained ROM.
