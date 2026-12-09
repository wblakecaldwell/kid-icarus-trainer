# Milestones

Running log of major project milestones, technical changes, blind benchmark results (`seed=100`, `experiments/bench.py`), and YouTube progress videos.

## Summary Table

| Milestone | Date | Pure-Gym Checkpoint | Gym (`test-1` no-en / en) | Blind Stage 1 (med / max) | Blind Stage 2 (med / max) | Clears (S1 / S2) | YouTube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **M03** | 2026-12-08 | `052-v2_push/model` *(+ `049`/`050`/`051`)* | 273/308 / 268/308 *(277 in `051`)* | **1,768 px** / 2,565 px *(2,678 clr)* | 1,262 px / 2,146 px *(1,281 in `050`)* | **1*** / 0 | [Episode 1](https://www.youtube.com/watch?v=Jcop0l_52lc) |
| **M02** | 2026-12-08 | `048-v2_final/model` | **275/308** / 263/308 | 1,636 px / 2,518 px | 928 px / 1,828 px | 0 / 0 | Pending |
| **M01** | 2026-12-07 | `043-v2_bc_init/model` *(BC only)* | 37/308 / 36/308 | 26 px / 30 px | 25 px / 35 px | 0 / 0 | Pending |
| **M00** | 2026-12-07 | `034@30` (S1) / `041@210` (S2) | 261/308 / 234/308 | 1,115 px / 2,433 px | 858 px / 1,062 px | 0 / 0 *(7/hr hist.)* | Pending |

*\*Blind zero-shot D-007 noisy Stage 1 clears achieved in `049-v2_safe` (2,678 px) and `051-v2_combat_upper` (2,658 px) with 0% real stages in training.*

---

## M03 — First Pure-Gym Blind Stage 1 Clears, Side-Room Exit Fix & 3-Screen Upper Pool (2026-12-08)

- **Checkpoints:** `052-v2_push/model` (overall Pure-Gym champion, 2.3 MB weights-only), alongside `049-v2_safe`, `050-v2_upper`, and `051-v2_combat_upper` (all 0% real stages, ~5 hrs total PPO on M5 Pro)
- **Git commits:** `97661ed` -> `672700d`
- **YouTube:** [Episode 1 — Pure Gym Blind Exam](https://www.youtube.com/watch?v=Jcop0l_52lc) ([episode archive](docs/video/episodes/ep01-pure-gym/README.md))
- **Key changes:**
  - Added randomized low-HP enemy climbs (`enemies.lowest_health`), high-density enemy wave sampling (`enemies.heavy_share`), and procedural mid-stage decoy doors (`decoy_doors`) in `experiments/train_gym/env.py`.
  - Fixed a side-room exit observation bug in `experiments/train_screen/env.py`: NES RAM `0x3B` retains the last-visited room ID permanently after exiting Room 34, which kept `in_room=True` and blinded Pit upon returning to Stage 1. Switched detection to active layout pointer `0x49..0x4A` (`0x77C5 <= ptr < 0x7FF0`), raising Stage 1 side-room survival to **93–100%** (`TestSideRoomObservationParity`).
  - Added 3-screen `upper` procedural levels (`composite-2`, 104 proven levels with narrow 1–2 block ledges, forced screen-wrap jumps, and vertical thin-floor chains) and standardized `test-1` gym evaluation in `experiments/bench.py`.
- **Benchmark results (`seed=100`):**
  - `049-v2_safe`: First-ever Pure-Gym blind zero-shot Stage 1 clear (`1/50` D-007 noisy, **2,678 px**), Stage 1 falls cut 5x (25 -> 5/50), Stage 2 blind median jumped +240 px (`1,168 px`).
  - `050-v2_upper`: New Stage 2 records (**1,281 px** blind / **1,180 px** noisy, p90 **1,958 / 1,829 px**, max **2,150 px**), Nose rooms **40/50 (80%)**, Stage 1 **1,682 / 1,695 px**.
  - `051-v2_combat_upper`: New Gym w/ enemies (**277/308 = 89.9%**), Nose rooms (**41/50 = 82.0%**), and Stage 1 noisy (**1,755 px** median, **2,385 px** p90, **1/50** blind clear at **2,658 px**).
  - `052-v2_push`: Eliminated early blind stalls (11 -> 2/50) and set a new Stage 1 blind median record (**1,768 px**, p90 **2,297 px**, max **2,565 px**) with Stage 2 blind **1,262 px** (7/50 falls), Gym **273/308** no-enemies / **268/308** enemies, and **36/50 (72%)** nose rooms.

## M02 — Pure-Gym v2 Sweep via Critic Warmup & Composite Multi-Mechanic Pool (2026-12-08)

- **Checkpoint:** `048-v2_final/model` (2.3 MB weights-only; 5-round Pure-Gym progression `044` -> `048`, ~6.25 hrs PPO on M5 Pro, 0% real stages)
- **Git commits:** `ea9418c` -> `e7ab2f7`
- **YouTube:** Pending
- **Key changes:**
  - Added `ppo.critic_warmup_rollouts` (freezes actor + features extractor while calibrating the value head on BC-initialized runs) and automatic PPO rebuild on hyperparameter changes.
  - Added 111 proven 2-screen `composite` procedural levels (`composite-1`) blending open thin-floor chains, wrap jumps, low-roof caves, and mini walled shafts.
  - Staged combat and nose-room hardening (`enemies.share=0.6`, `per_health_point_lost=2.0`, `nose_room.lowest_health=1`, `ent_coef=0.005`, `lr=1e-4 -> 3e-5`).
- **Benchmark results (`seed=100`):**
  - Swept every historical Pure-Gym record (`034@30`, `041@210`) and surpassed the 10%-real-stage `042@60` reference on gym, nose rooms, and Stage 2: Gym **275/308 (89.3%)** no-enemies / **263/308 (85.4%)** enemies, Nose rooms **34/50 (68.0%)**, Blind Stage 1 median **1,636 px** (noisy **1,487 px**, max **2,518 px**), Blind Stage 2 median **928 px** (noisy **936 px**, max **1,828 px**).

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
