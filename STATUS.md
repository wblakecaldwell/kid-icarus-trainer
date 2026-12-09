# STATUS.md — Kid Icarus Solver

Updated: 2026-12-09 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Pure-Gym Champion

- **Overall Champion:** `057-v2_swarm_steps/model` (`best_model.zip`, 525K params / 2.3 MB, `obs_version=2`, `arch=map_v2`, `buttons=clean`, 0% real stages)
  - **Stage 1 (blind zero-shot):** **2/50 clears (4.0%)**, median **2,004 px** (first >2,000 px! +236 px vs `052`, +206 px vs 10%-real `042@60`), p90 **2,500 px**, max **2,666 px**, **0/50 stalls**, **0/19 side-room deaths (100% survival)**
  - **Stage 1 (D-007 noisy):** **2/50 clears (4.0%, 4/100 total Stage 1 clears)**, median **1,704 px**, p90 **2,389 px**, max **2,667 px**, **0/50 stalls**
  - **Stage 2 (blind / D-007 noisy):** median **1,339 px** (all-time low **4/50 falls**, max 2,096 px) / **1,289 px** (max 2,155 px), **0 start stalls**, **0/2 side-room deaths**
  - **Held-out Gym (`test-1`):** **280/308 (90.9%)** no-enemies, **287/308 (93.2%)** w/ enemies (`hp_lost=0.59`, `kills=0.31`), **42/50 (84.0%)** random-HP nose rooms
- **Stage 2 Distance Leader:** `053-v2_reaper_endurance/model` (**1,403 px** blind / **1,348 px** noisy, max **2,197 px**, 1/1 S1 clears, 0/64 side-room deaths)

## Leaderboard (seed=100, `experiments/bench.py`)

| Run / Copy | Arch / Real% | Gym (no-en / en) | Nose (rand HP) | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 (b/n) / S2 |
| --- | --- | --- | --- | --- | --- | --- |
| **`057-v2_swarm_steps`** | `map_v2` / 0% | **280/308** / **287/308** | 42/50 (84%) | **2,004** / 1,704 (p90 **2,500**) | 1,339 / 1,289 (4 falls) | **2 / 2** / 0 |
| `053-v2_reaper_endurance` | `map_v2` / 0% | 278/308 / 271/308 | 38/50 (76%) | 1,734 / 1,746 (p90 2,454) | **1,403** / **1,348** (max **2,197**) | 1 / 1 / 0 |
| `055-v2_steps_balanced@60` | `map_v2` / 0% | 266/308 / 277/308 | 42/50 (84%) | 1,796 / **1,747** (9 falls) | 1,259 / 841 (6 falls) | 0 / 0 / 0 |
| `054-v2_gauntlet_balanced` | `map_v2` / 0% | 276/308 / 274/308 | 33/50 (66%) | 1,604 / 1,676 (p90 **2,504**, max **2,681**) | 1,121 / 1,295 (p90 **1,830**) | 1 / **2** / 0 |
| `052-v2_push` *(prev)* | `map_v2` / 0% | 273/308 / 268/308 | 36/50 (72%) | 1,768 / 1,647 (max 2,565) | 1,262 / 1,025 (max 2,146) | 0 / 0 / 0 |
| `042@60` *(ref)* | `map` v1 / 10% | 262/308 / 236/308 | 25/50 (50%) | 1,798 / 1,754 (max 2,438) | 859 / 709 (max 1,814) | 0 / 0 / 0 |

## Completed Overnight Session (2026-12-09, Pure Gym `053`–`057`)

1. **Graceful stop + atomic checkpoints (`train.py`):** Added `SIGINT`/`SIGTERM` handler and atomic `.tmp.zip -> .zip` saves (~2–5s clean exit, zero lost progress).
2. **Combat wave coverage + 2x dual-slot swarm synthesis (`env.py`, `config.yaml`):**
   - Fixed `battle.sources` blind spot (0 Reaper/Reapette screens) via `enemies.heavy_sources` covering Reapers (`9/10/104/105`), Blue/Red Fliers (`65/66/81`), Snakes (`17`), and Nettlers (`24`).
   - Added `enemies.swarm_share` pairing active Slot-A + Slot-B NES spawners simultaneously (~2x density, up to 6–7 hostiles on screen while climbing).
3. **4 new procedural gym pools (`gym_maker.py`, `composite-3`..`composite-6`):** `endurance` (84 4-screen climbs), `gauntlet` (72 4-screen overhang+narrow climbs), `steps` (36 adjacent 1-block solid step-up climbs), and `alcove` (35 dead-end pocket + walled thin-floor climbs).
4. **5-round Pure-Gym ratchet (`053` -> `057`, ~6.5 hrs PPO on M5 Pro):**
   - `053-v2_reaper_endurance`: First dual blind+noisy S1 clears (1/1), S2 jumped to 1,403/1,348 px, 0/64 side-room deaths, Gym >90%.
   - `054-v2_gauntlet_balanced`: First multi-clear (3/100 S1 clears, noisy p90 2,504 px, max 2,681 px).
   - `055-v2_steps_balanced`: Eliminated 1000–1199 px blind stalls (8 -> 0/50); `@85` hit 1,908 px S1 blind & 88% nose rooms, `@60` hit 9 S1 / 6 S2 falls.
   - `056-v2_combat_alcove` *(reverted)*: Proved `per_health_point_lost=2.8` + `battle.share=0.08` causes start-camping (41/50 S2 stalls); keep `per_health_point_lost` in `2.0–2.2` and `battle.share=0.0`.
   - `057-v2_swarm_steps`: Reverted to `053` + added `swarm_share=0.25` + `steps` + `endurance`/`gauntlet`/`alcove` -> **4/100 S1 clears (2/50 blind + 2/50 noisy)**, **2,004 px S1 blind median** (0 stalls), **93.2% Gym w/ enemies**, and **4/50 Stage 2 blind falls**.

## Known Blockers (Next Session)

- **Stage 1 upper-screen attrition (`1600–2599 px`):** `057` reaches 2,004 px median / 2,500 px p90 with 0 stalls, leaving late falls (15/50) and Reapette/Blue-Flier attrition (`enemy_9: 11`, `enemy_65/66: 11`) as the final gap from 4% -> 20%+ blind Stage 1 clear rate.
- **Stage 2 sustained enemy waves (`1200–1799 px`):** Falls are down to **4/50** blind (8%!), leaving cumulative Snake/Reaper damage (`enemy_17: 11` blind / `18` noisy, `enemy_105: 11`, `enemy_9: 8`) as ~90% of Stage 2 blind deaths.

## Next Step

- Continue from `057-v2_swarm_steps/model` with higher **dual-slot swarm climbing share** (`swarm_share=0.35–0.40`, weighted toward Snake+Reaper and Flier+Reaper slot pairs, `lowest_health=2`, `per_health_point_lost=2.1`, `per_kill=0.65`, `battle.share=0.0`) and 5-screen endurance climbs to push Stage 1 blind clears into double digits and Stage 2 past 2,000 px median.
