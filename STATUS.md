# STATUS.md — Kid Icarus Solver

Updated: 2026-12-08 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Pure-Gym Champion

- **Overall Champion (Stage 1 Blind & Balanced):** `052-v2_push/model` (`best_model.zip`, 525K params / 2.3 MB, `obs_version=2`, `arch=map_v2`, `buttons=clean`, 0% real stages)
  - **Stage 1 (blind zero-shot):** median **1,768 px** (1,647 px noisy, p90 **2,297 px**, max **2,565 px**), 93–100% side-room survival (+132 px blind / +160 px noisy over `048-v2_final`)
  - **Stage 2 (blind zero-shot):** median **1,262 px** (1,025 px noisy, p90 **1,829 px**, max **2,146 px**), 7/50 blind falls (+334 px blind / +89 px noisy over `048-v2_final`)
  - **Held-out Gym (`test-1`):** **273/308 (88.6%)** no-enemies, **268/308 (87.0%)** w/ enemies (`hp_lost=0.66`), **36/50 (72.0%)** random-HP nose rooms
- **Category Specialists (same 049–052 Pure-Gym lineage):**
  - **First Blind Zero-Shot Stage 1 Clears:** `049-v2_safe` (**1/50** D-007 noisy clear, **2,678 px**) and `051-v2_combat_upper` (**1/50** D-007 noisy clear, **2,658 px**, noisy median **1,755 px**, blind p90 **2,390 px**, Gym w/ enemies **277/308 = 89.9%**, Nose rooms **41/50 = 82.0%**)
  - **Stage 2 Distance Leader:** `050-v2_upper` (blind median **1,281 px** / noisy **1,180 px**, p90 **1,958 / 1,829 px**, max **2,150 px**)

## Leaderboard (seed=100, `experiments/bench.py`)

| Run / Copy | Arch / Real% | Gym (no-en / en) | Nose (rand HP) | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 / S2 |
| --- | --- | --- | --- | --- | --- | --- |
| **`052-v2_push`** | `map_v2` / 0% | 273/308 / 268/308 | 36/50 (72%) | **1,768** / 1,647 (max 2,565) | 1,262 / 1,025 (max 2,146) | 0 / 0 |
| `051-v2_combat_upper` | `map_v2` / 0% | 272/308 / **277/308** | **41/50 (82%)** | 1,517 / **1,755** (p90 2,390, max **2,658**) | 1,262 / 994 (max 1,995) | **1*** / 0 |
| `050-v2_upper` | `map_v2` / 0% | 257/308 / 267/308 | 40/50 (80%) | 1,682 / 1,695 (p90 2,246) | **1,281** / **1,180** (max **2,150**) | 0 / 0 |
| `049-v2_safe` | `map_v2` / 0% | 273/308 / 272/308 | 28/50 (56%) | 1,480 / 1,482 (max **2,678**) | 1,168 / 1,001 (max 2,002) | **1*** / 0 |
| `048-v2_final` *(prev)* | `map_v2` / 0% | **275/308** / 263/308 | 34/50 (68%) | 1,636 / 1,487 (max 2,518) | 928 / 936 (max 1,828) | 0 / 0 |
| `042@60` *(ref)* | `map` v1 / 10% | 262/308 / 236/308 | 25/50 (50%) | 1,798 / 1,754 (max 2,438) | 859 / 709 (max 1,814) | 0 / 0 |

*\*Blind zero-shot D-007 noisy Stage 1 clear (0% real stages in training).*

## Completed Session (2026-12-08, Pure Gym 049–052)

1. **Safety & anti-detour gym upgrades (`env.py`, `config.yaml`, `bench.py`):** Added `enemies.lowest_health` (randomized starting HP on enemy climbs), `enemies.heavy_share` (high-density wave sampling from `battle.sources`), procedural `decoy_doors` (non-exit mid-stage doors), and standardized `test-1` gym evaluation in `bench.py`.
2. **Side-room exit observation bug fix (`experiments/train_screen/env.py`):** Diagnosed that NES RAM `0x3B` retains the last-visited room ID permanently after exiting Room 34, causing `ScreenEnv` to keep `in_room=True` and blind Pit back on Stage 1. Switched side-room detection to active layout pointer `0x49..0x4A` (`0x77C5 <= ptr < 0x7FF0`), raising Stage 1 side-room survival from ~0–15% to **93–100%** (covered by unit test in `tests/test_env_parity.py`).
3. **3-screen upper-stage procedural pool (`gym_maker.py`, pool `composite-2`):** Added 104 proven 3-screen `upper` climbs with narrow 1–2 block ledges, forced screen-wrap jumps, and vertical thin-floor chains.
4. **4-round Pure-Gym progression (`049` -> `052`, ~5 hrs PPO on M5 Pro):**
   - `049-v2_safe` (60m): First-ever Pure-Gym blind Stage 1 clear (1/50 noisy, 2,678 px), Stage 1 falls cut 5x (25 -> 5/50), Stage 2 blind +240 px (1,168 px).
   - `050-v2_upper` (75m): Added `composite-2` + `heavy_share=0.35` + `nose_room.share=0.28`; nose rooms hit 80%, Stage 2 hit 1,281 px blind / 1,180 px noisy (max 2,150 px).
   - `051-v2_combat_upper` (85m): High-intensity low-HP combat (`enemies.share=0.90`, `heavy_share=0.55`, `lowest_health=1`, `per_health_point_lost=2.5`, `ent_coef=0.004`); hit 89.9% gym w/ enemies, 82% nose rooms, Stage 1 noisy 1,755 px + 1/50 clear (2,658 px), and Stage 2 falls down to 5/50, but low entropy caused 11/50 early `0-199 px` blind stalls.
   - `052-v2_push` (75m): Restored `ent_coef=0.006`, `per_health_point_lost=2.0`, `enemies.lowest_health=2`, `per_kill=0.45`; eliminated early blind stalls (11 -> 2/50) and set a new Stage 1 blind median record (**1,768 px**, p90 **2,297 px**, max **2,565 px**) with Stage 2 at **1,262 px** blind.

## Known Blockers (for Multi-Clear Stage 1 & Stage 2 Consistency)

- **Stage 1 upper-screen attrition (`1600-2565 px`):** Side-room deaths are solved (93–100% survival) and Pit reaches the top screens regularly (p90 `2,297–2,390 px`, two blind clears in `049`/`051`), but late narrow-ledge falls (`18/50` in `052`) and cumulative flier damage (`enemy_105`, `enemy_65`, `enemy_66`, `enemy_9`) cut off most runs 1–2 screens below the exit.
- **Stage 2 sustained enemy waves (`1200-2150 px`):** Falls are now rare (`5–7/50` blind), leaving enemy attrition (`enemy_9`, `enemy_105`, `enemy_17`, `enemy_10` — ~40/50 deaths) as the dominant blocker to reaching Stage 2's exit (~3,100 px).

## Next Step

- Focus Pure-Gym training on **sustained 4-screen endurance & anti-flier combat**: add 4-screen `upper` climbs with continuous heavy flier/reaper waves (`heavy_share=0.65`) and moderate `ent_coef=0.005` to convert 2,300–2,565 px Stage 1 runs into consistent multi-clear blind Stage 1 runs and push Stage 2 past 2,500 px.
