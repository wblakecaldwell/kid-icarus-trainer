# STATUS.md — Kid Icarus Solver

Updated: 2026-12-07 | Mode: **Pure Gym (0% real stages)** | Compute: M5 Pro (local)

## Current Pure-Gym Champion

- **Stage 1 (blind zero-shot):** `034-slow_hit_cost_2/model_at_30_minutes` — median **1,115 px** (900 px D-007 noisy, max 2,433 px), 0/50 clears (7 clears/hr historically)
- **Stage 2 (blind zero-shot):** `041-low_health/model_at_210_minutes` — median **858 px** (763 px D-007 noisy, max 1,062 px), 0/50 clears; Gym `261/308` no-enemies, `234/308` w/ enemies, `32/50` nose rooms

## Baseline Leaderboard (seed=100, `experiments/bench.py`)

| Run / Copy | Real% | Gym (no-en / en) | Nose (rand HP) | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 / S2 |
| --- | ---: | --- | --- | --- | --- | --- |
| `034@30` (pure) | 0% | 247/308 / 206/308 | 1/50 | **1,115** / **900** (max 2,433) | 698 / 589 (max 1,541) | 0 / 0 |
| `041@210` (pure) | 0% | **261/308** / **234/308** | **32/50** | 898 / 754 (max 2,004) | **858** / **763** (max 1,062) | 0 / 0 |
| `042@30` *(D-040 ref)* | 10% | 228/308 / 210/308 | 20/50 | 1,718 / 1,540 (max 1,798) | 859 / 662 (max 1,062) | 0 / 0 |
| `042@60` *(D-040 ref)* | 10% | 262/308 / 236/308 | 25/50 | 1,798 / 1,754 (max 2,438) | 859 / 709 (max 1,814) | 0 / 0 |

*Note: `042` is kept as a historical reference only (trained with 10% Stage 1). Confirming our hypothesis, 10% Stage-1 training jumped Stage 1 by +900 px with +0 px transfer on blind Stage 2 (and -54 px on noisy Stage 2).*

## Top Diagnosed Blockers (from Automated Failure Telemetry)

1. **Real side-room blindness bug (`experiments/train_screen/env.py` `_map()`):** Setting `away_from != None` zeros out **both** block map and enemy radar inside real side rooms. `041@210` clears 64% of gym nose rooms yet dies **19/22 times (86%)** inside real Stage 1/2 side rooms.
2. **Missing Pit body state (`block_map.py`):** No facing direction, no grounded/airborne flag, no invincibility frames (`0x0728`), no active-arrow indicator.
3. **Overfitting / stage-1-hardcoded architecture (`map_network.py`, `enemy_list.py`):** 4.7M-param flat `Linear(18432, 256)` layer; non-permutation-invariant distance-sorted enemy MLP; hardcoded Stage-1 enemy IDs (`enemy_9`, `enemy_10`, `enemy_41` on Stage 1/2 collapse to `"other"`).
4. **Stage 2 geometry wall (`y=600-859 px`) & Stage 1 red fliers (`enemy_65/66` at `y=600-1199 px`):** `041` hits a hard fall wall at `y=858 px` on Stage 2 (`34/50` deaths in `600-799`, `42/50` falls); `034` dies mostly to fliers + side rooms.
5. **Action & RL inefficiencies:** `DOWN+A` cancels jump in `MultiDiscrete`; constant LR with no KL anti-forgetting; no BC warm-start from proven gym routes (`D-006`); isolated single-skill gym templates instead of composite procedural stages.

## Active Hypothesis & Next Step

- **Next:** Fix Blocker #1 (side-room blindness in `_map()` + add parity test in `tests/test_env_parity.py`), then build versioned `obs_version: 2` (facing, grounded, i-frames, arrow state, stage-agnostic spatial/set enemy representation) + compact conv/residual backbone (`arch: map_v2`) + clean action space, keeping `v1` 100% loadable.
- **Then:** Smoke-test on M5 Pro (15–30 min Pure Gym with BC warm-start + PPO + LR annealing), benchmark via `experiments/bench.py`, and offload multi-hour training to M1 / overnight M5 Pro.
