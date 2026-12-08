# STATUS.md — Kid Icarus Solver

Updated: 2026-12-07 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (local)

## Current Pure-Gym Champion

- **Stage 1 (blind zero-shot):** `034-slow_hit_cost_2/model_at_30_minutes` — median **1,115 px** (900 px noisy, max 2,433 px), 0/50 clears (7 clears/hr historically)
- **Stage 2 (blind zero-shot):** `041-low_health/model_at_210_minutes` — median **858 px** (685–763 px noisy, max 1,062 px), 0/50 clears; Gym `261/308` no-enemies, `234/308` w/ enemies, `32/50` nose rooms

## Leaderboard (seed=100, `experiments/bench.py`)

| Run / Copy | Arch / Real% | Gym (no-en / en) | Nose (rand HP) | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 / S2 |
| --- | --- | --- | --- | --- | --- | --- |
| `034@30` | `map` v1 / 0% | 247/308 / 206/308 | 1/50 | **1,115** / **900** (max 2,433) | 698 / 589 (max 1,541) | 0 / 0 |
| `041@210` | `map` v1 / 0% | **261/308** / **234/308** | **32/50** | 898 / 778 (max 2,004) | **858** / **685** (max 1,062) | 0 / 0 |
| `043` *(BC only)* | `map_v2` / 0% | 37/308 / 36/308 | 0/50 | 26 / 26 (max 30) | 25 / 26 (max 35) | 0 / 0 |
| `042@60` *(ref)* | `map` v1 / 10% | 262/308 / 236/308 | 25/50 | 1,798 / 1,754 (max 2,438) | 859 / 709 (max 1,814) | 0 / 0 |

## Completed in Phase 4 (82/82 Tests Passing)

1. **Real side-room blindness fixed (`experiments/train_screen/env.py`, `block_map.py`):** Live side-room layouts now decode from RAM pointer `0x0049..0x004A` whenever room ID `0x003B != 0`, with enemy radar active and room-relative coordinates. Enforced by `TestSideRoomObservationParity`.
2. **Versioned `obs_version: 2` + compact `MapExtractorV2` + clean actions:**
   - 10-channel stage-agnostic spatial grid (5 terrain + hostile presence/vx/vy, hearts, Pit arrows).
   - 10 hardware body scalars (sub-tile offset, exact `0x001C`/`0x001D` vx/vy, bottom clearance, health, facing, `0x001E` grounded, `0x0728` i-frames, side-room flag).
   - Permutation-invariant `(12, 7)` entity set via shared DeepSets MLP + masked max/mean pooling.
   - Compact residual wrap-conv backbone: **525K parameters** (~2 MB weights-only vs ~58 MB in v1).
   - Clean 19-action discrete space (`buttons: clean`, removing invalid `DOWN+A` combos).
   - Legacy `v1` checkpoints (`034@30`, `041@210`) remain 100% loadable (`TestHistoricalModelCompatibility`).
3. **Training upgrades (`train.py`, `bc_pretrain.py`):** Wall-clock LR annealing (`ppo.lr_end`), sticky-action training noise (`sticky_action_prob`), 15-min checkpoints, and BC warm-start from proven gym routes (`043-v2_bc_init`: 92.4% val accuracy on 682K transitions).

## Next Step

- Launch **`044-v2_ppo`** (Pure-Gym PPO initialized from `043-v2_bc_init`, with `enemies.share=0.5`, `nose_room.share=0.2`, `nose_room.lowest_health=1`, `sticky_action_prob=0.05`, `gamma=0.997`, `n_steps=512`, linear LR annealing `1.5e-4 -> 3e-5`), either as a short M5 Pro smoke test, an overnight AFK M5 Pro run, or on the M1 remote worker.
- Next gym upgrade after `044`: composite multi-mechanic procedural levels (blending open thin-floor chains like Stage 2 `y=560..880`, walls, caves, and enemy waves inside single climbs).
