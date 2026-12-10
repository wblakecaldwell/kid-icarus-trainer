# STATUS.md — Kid Icarus Solver

Updated: 2026-12-10 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Champions & Leaders (`seed=100`, `experiments/bench.py`)

- **Overall Balanced Champion:** `057-v2_swarm_steps/model` (`best_model.zip`, `obs_version=2`, `arch=map_v2`, `buttons=clean`, 0% real)
  - **Stage 1:** `2/50` blind + `2/50` noisy clears (`4/100`), `2,004` / `1,704 px` med, `2,500` / `2,389 px` p90, `0/50` stalls, `0/19` blind SR deaths
  - **Stage 2:** `1,339` / `1,289 px` med (`1,704` / `1,494 px` p90, `4/50` falls), `4/50` start stalls
  - **Held-out Gym / Nose:** `280/308 (90.9%)` no-en, `287/308 (93.2%)` w/ enemies, `42/50 (84.0%)` Nose
- **Stage 1 Clear & Distance Leader (`obs_v3`):**
  - `071-v3_balanced_decoy_thin@60`: **8/100 combined S1 clears (`4/50 = 8.0%` blind + `4/50 = 8.0%` noisy)**, `0/50` stalls, `0/25` blind SR deaths, `7/9` falls, `2,564 / 2,681 px` p90 (`071@75` hit record `5/50 = 10.0%` noisy clears).
  - `069-v3_fast_lowhp_swarm@75`: **7/100 combined S1 clears (`4/50` blind + `3/50` noisy)**, all-time record medians **2,102 px blind / 2,052 px noisy**, **2,682 / 2,681 px p90**, `0/50` stalls, **0/27 combined SR deaths (`100%`)**, `90%` Nose.
- **Best Balanced `obs_v3` & Stage 2 p90 Leader:**
  - `072-v3_clean_decoy_s2push@45`: **1,376 px S2 blind med** (beats `057`), all-time record **2,004 px S2 blind p90 / 1,875 px noisy p90** (`1,261 px` noisy med, `1/50` start stall), **4/100 S1 clears** (`1/50` blind + `3/50` noisy, `1,867 / 1,879 px` med, `0/50` stalls, `95.9%` SR survival), `90.3% / 88.0%` Gym, `80%` Nose.
- **Stage 2 Distance Leader:** `053-v2_reaper_endurance/model` (`1,403 px` blind / `1,348 px` noisy, `1/1` S1 clears); `064@75` holds `obs_v3` Stage 2 max (`2,234 px`, `1,349 px` med).

## Leaderboard (`seed=100`, `experiments/bench.py`)

| Run / Copy | Obs / Real% | Gym (no-en / en) | Nose | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 (b/n) / S2 |
| --- | --- | --- | --- | --- | --- | --- |
| **`057-v2_swarm_steps`** *(Champ)* | v2 / 0% | 90.9% / **93.2%** | 84% | 2,004 / 1,704 (p90 2,500) | 1,339 / **1,289** (4f, 4st) | 2 / 2 / 0 |
| **`072-v3_clean_decoy_s2push@45`** | v3 / 0% | 90.3% / 88.0% | 80% | 1,867 / 1,879 (0st, 96% SR) | **1,376** / 1,261 (p90 **2,004**, 1st) | 1 / 3 / 0 |
| **`069-v3_fast_lowhp_swarm@75`** | v3 / 0% | 91.6% / 89.3% | **90%** | **2,102** / **2,052** (p90 **2,682**, 0/27 SR) | 859 / 847 (6f, 22st) | **4 / 3** / 0 |
| **`071-v3_balanced_decoy_thin@60`** | v3 / 0% | **91.9%** / 89.9% | 82% | 1,754 / 1,795 (p90 2,564/2,681) | 657 / 522 (30st) | **4 / 4** / 0 |
| `066-v3_steps_pickups@75` | v3 / 0% | 92.5% / **93.5%** | **94%** | 1,898 / 1,682 (0st) | 1,262 / 943 (p90 1,931, 5f, 4st) | 1 / 1 / 0 |
| `053-v2_reaper_endurance` | v2 / 0% | 90.3% / 88.0% | 76% | 1,734 / 1,746 | **1,403** / **1,348** (p90 1,828) | 1 / 1 / 0 |

## Overnight Pure-Gym `obs_v3` Ratchet Summary (`064`–`072`, 9 x 80m rounds)

- **New individual records set (`obs_v3`, 0% real stages):**
  - Stage 1 clears: `4/50 (8.0%)` blind (`069@75`, `069/model`, `070@75`, `071@60`), `5/50 (10.0%)` noisy (`071@75`), **`8/100` combined (`071@60`)** — 2x `057`.
  - Stage 1 distance & survival: **`2,102 px` blind / `2,052 px` noisy med**, **`2,682 / 2,681 px` p90** (`069@75`), **`0/48` SR deaths across all `070` checkpoints** (`0/27` at `069@75`, `0/40` at `069/model`), `3/50` blind falls (`065@45`).
  - Stage 2: **`2,004 px` blind / `1,875 px` noisy p90** (`072@45`, `1,376 px` med, `1` start stall), **`2,234 px` blind max** (`064@75`), **`2,240 px` noisy max** (`066@60`).
  - Gym & Nose: **`291/308 (94.5%)` Gym no-en** (`070@75`), **`289/308 (93.8%)` Gym w/ enemies** (`065@75`), **`48/50 (96.0%)` Nose** (`069@45`).
- **Verified diagnostic lessons (`064`–`072`):**
  1. **Side-room deaths solved:** Raising `decoy_doors.penalty` from `0.30-0.40` -> `1.50` (`share=0.55, max=3`) eliminated Stage 1 Enemy Lair deaths (`0/32` in `068/model`, `0/27` in `069@75`, `0/48` across all `070` snapshots).
  2. **Stage 1 Screen-0 (`x=130`) stall fix:** Heavy flat `cave/low-cave=3.0` with diluted `steps` caused Pit to push into the 1-block solid step under the `r=10` ceiling; raising `steps=4.5-5.5` + capping `kills_paid_per_floor=2` (`per_kill=0.85, per_heart=0.25`) eliminated Stage 1 stalls and Snake floor-farming.
  3. **Stage 2 thin-floor (`600-912px`) fall fix:** Diluting `thin-floors`/`up-through` caused `26/50` Stage 2 falls in `067@45`; restoring `thin-floors=4.0-4.5` + `up-through=2.6-3.0` cut falls back to `5-9/50`.
  4. **Stage 2 Screen-0 (`col 12`) stall root cause:** Setting `enemies.lowest_health=1` on climbing levels (`067`) drove `43-48%` `hurt` endings on `cave`/`low-cave` and baked overhang hesitation into `067`–`071` (`16-50/50` S2 stalls). Branching cleanly from pre-`067` `066@75` with `lowest_health=2` + `kills_paid_per_floor=2` (`072@45`) immediately restored `1/50` S2 stalls and set the `2,004 px` S2 p90 record.
  5. **Late-run PPO oscillation:** Runs `064`–`072` repeatedly peaked at `@45-@60` before drifting into start stalls at `@75-@80` under `clip_range=0.20, n_epochs=4, lr=2.5-3.0e-5`.

## Known Blockers & Next Step

- **Blocker:** No single checkpoint yet combines `069@75`/`071@60`'s Stage 1 clear rate (`7-8/100`, `2,102 px` med) with `072@45`'s Stage 2 zero-stall climbing (`1,376 px` med, `2,004 px` p90, `1` stall) and `>= 92%` Gym w/ enemies; Stage 2 `2,144 px` wrap-around ledge also stalls late runs.
- **Next Step:** Resume tight-trust-region PPO (`clip_range=0.15`, `n_epochs=3`, `ent_coef=0.0072`, `lr=2.0e-5 -> 6.0e-6`) from `072-v3_clean_decoy_s2push/model_at_45_minutes` with `lowest_health=2`, `kills_paid_per_floor=2`, `per_health_point_lost=1.95`, `per_platform=1.15`, `door=7.0`, `decoy_doors.penalty=1.20`, `nose_room.share=0.16`, `marathon=5.5`, `pillars=5.5`, `thin-floors=4.5`, `steps=4.5`, `long-jumps=3.5`.
