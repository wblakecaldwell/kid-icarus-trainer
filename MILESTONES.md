# Milestones

Running log of major project milestones, technical changes, blind benchmark results (`seed=100`, `experiments/bench.py`), and YouTube progress videos.

## Summary Table

| Milestone | Date | Pure-Gym Checkpoint | Gym (`test-1` no-en / en) | Blind Stage 1 (med / max) | Blind Stage 2 (med / max) | Clears (S1 / S2) | YouTube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **M01** | 2026-12-07 | `043-v2_bc_init/model` *(BC only)* | 37/308 / 36/308 | 26 px / 30 px | 25 px / 35 px | 0 / 0 | Pending |
| **M00** | 2026-12-07 | `034@30` (S1) / `041@210` (S2) | 261/308 / 234/308 | 1,115 px / 2,433 px | 858 px / 1,062 px | 0 / 0 *(7/hr hist.)* | Pending |

---

## M01 — Architecture v2, Side-Room Parity & BC Warm-Start (2026-12-07)

- **Checkpoint:** `043-v2_bc_init/model` (2.18 MB weights-only; Pure Gym, 0% real stages)
- **Git commit:** `d67985a`
- **YouTube:** Pending
- **Key changes:**
  - Fixed real side-room observation blindness by decoding active room layouts from RAM pointer `0x0049..0x004A` whenever room ID `0x003B != 0` and keeping enemy radar active (`TestSideRoomObservationParity`).
  - Added versioned `obs_version: 2`: 10-channel stage-agnostic spatial grid (terrain + hostile presence/vx/vy, hearts, Pit arrows), 10 hardware body scalars (facing, grounded, vx/vy, i-frames, side-room), and permutation-invariant `(12, 7)` entity set.
  - Replaced the 4.8M-parameter flat FC network with a compact **525K-parameter** residual wrap-conv + DeepSets encoder (`MapExtractorV2`), reducing checkpoint size from 58.6 MB to 2.18 MB.
  - Added clean 19-action discrete control (`buttons: clean`, removing invalid `DOWN+A` combinations), wall-clock LR annealing, sticky-action training noise, and supervised behavior cloning (`bc_pretrain.py`) from 682,341 proven Pure-Gym route steps.
- **Benchmark results (`seed=100`):**
  - Held-out gym (`test-1`): `37/308` without enemies, `36/308` with enemies (zero RL steps; 92.4% BC validation accuracy).
  - Blind Stage 1 / Stage 2: stalls at `26 px` / `25 px` prior to PPO fine-tuning (baseline warm-start ready for `044-v2_ppo`).

## M00 — Pure Gym Baseline & Unified Benchmark Suite (2026-12-07)

- **Checkpoints:** `034-slow_hit_cost_2/model_at_30_minutes` (best Stage 1) and `041-low_health/model_at_210_minutes` (best Stage 2 & gym); both trained with 0% real stages.
- **Git commit:** `c83cee3`
- **YouTube:** Pending
- **Key changes:**
  - Established the Pure Gym invariant (`real_stage.share == 0.0`, enforced by `tests/test_real_stage.py`) after benchmarking `042` confirmed that 10% real Stage-1 training overfit Stage 1 (+900 px) with zero transfer to blind Stage 2.
  - Built the unified parallel benchmark and failure-diagnostic suite (`experiments/bench.py`), structured timeline ledger (`experiments/ledger.jsonl`), and on-demand single/head-to-head video renderer (`experiments/render_video.py`).
- **Benchmark results (`seed=100`):**
  - `034@30`: Gym `247/308` (no enemies) / `206/308` (enemies), Nose rooms `1/50`, Blind Stage 1 median **1,115 px** (noisy **900 px**, max **2,433 px**), Blind Stage 2 median `698 px` (noisy `589 px`).
  - `041@210`: Gym **261/308** (no enemies) / **234/308** (enemies), Nose rooms **32/50**, Blind Stage 1 median `898 px` (noisy `778 px`), Blind Stage 2 median **858 px** (noisy **685–763 px**, max `1,062 px`).
