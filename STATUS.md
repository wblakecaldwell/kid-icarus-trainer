# STATUS.md — Kid Icarus Solver

Updated: 2026-12-14 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Champions & Leaders (`seed=100`, `experiments/bench.py`)

- **Overall Champion & Blind Stage 1 Clear Record (`obs_v4`):** `077-v4_ent_balanced/model` (`best_model.zip`, `obs_version=4`, `arch=map_v2`, `buttons=clean`, 0% real)
  - **Stage 1:** **All-time blind record `5/50 (10.0%)` clears** + `2/50` noisy (**`7/100` combined**, `9/50 = 18%` reached exit-door screen), `1,989` / `1,850 px` med, **`2,682` / `2,389 px` p90** (ties blind p90 record), **`0/100` stalls**, **`0/21` blind SR deaths**, `6/50` blind falls
  - **Stage 2:** `1,113` / `858 px` med (`1,630` / `1,538 px` p90, **`3/50` blind falls**, `0/8` SR deaths, `7` blind / `9` noisy Screen-0 stalls)
  - **Held-out Gym / Nose:** `281/308 (91.2%)` no-en, `284/308 (92.2%)` w/ enemies, **`45/50 (90.0%)` Nose**
- **Best Balanced `obs_v4` Stage 2 + Stage 1 Peak:** `077-v4_ent_balanced@45`
  - **Stage 2:** **`1,356 px` blind med** (beats `057`), **`1,830 / 1,581 px` p90**, `<= 3/50` blind falls, `7` blind / **`2` noisy** Screen-0 stalls
  - **Stage 1:** `5/100` clears (`3` blind + `2` noisy), `1,788 / 1,872 px` med, `2,339 / 2,666 px` p90, **`0/100` stalls**, **`0/34` blind SR deaths**
  - **Gym / Nose:** `91.9% / 89.6%` Gym, **`46/50 (92.0%)` Nose**
- **Held-Out Gym w/ Enemies Record (`obs_v4`):** `075-v4_cool_unify@45` — **`290/308 (94.2%)` Gym w/ enemies**, `92.9%` no-en, `5/100` S1 clears (`12/100` reached final screen), `0/100` stalls, `0/52` SR deaths, `<= 3` blind S1 falls.
- **Historical Specialist Leaders (0% real):**
  - Combined S1 clears: `071@60` (`8/100 = 4+4`, `obs_v3`); S1 blind/noisy med: `069@75` (`2,102 / 2,052 px`, `7/100` clears, `obs_v3`).
  - Stage 2 p90: `072@45` (`2,004 / 1,875 px` p90, `1,376 px` blind med, `1` stall, `obs_v3`); Stage 2 med: `053` (`1,403 / 1,348 px`, `obs_v2`) and `057` (`1,339 / 1,289 px`, `obs_v2`).

## Leaderboard (`seed=100`, `experiments/bench.py`)

| Run / Copy | Obs / Real% | Gym (no-en / en) | Nose | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 (b/n) / S2 |
| --- | --- | --- | --- | --- | --- | --- |
| **`077-v4_ent_balanced/model`** *(Champ)* | v4 / 0% | 91.2% / 92.2% | **90%** | 1,989 / 1,850 (p90 **2,682**, 0st, 0/21 SR) | 1,113 / 858 (p90 1,630/1,538, **3f**) | **5 / 2** / 0 |
| **`077-v4_ent_balanced@45`** | v4 / 0% | 91.9% / 89.6% | **92%** | 1,788 / 1,872 (p90 2,339/2,666, 0/34 SR) | **1,356** / 995 (p90 1,830/1,581, **<=3f**) | 3 / 2 / 0 |
| **`075-v4_cool_unify@45`** | v4 / 0% | 92.9% / **94.2%** | 84% | 1,910 / 1,956 (p90 2,614/2,658, 0/52 SR) | 859 / 840 (p90 1,534, 4f, 16st) | 2 / 3 / 0 |
| `057-v2_swarm_steps` | v2 / 0% | 90.9% / 93.2% | 84% | 2,004 / 1,704 (p90 2,500) | 1,339 / **1,289** (4f, 4st) | 2 / 2 / 0 |
| `072-v3_clean_decoy_s2push@45` | v3 / 0% | 90.3% / 88.0% | 80% | 1,867 / 1,879 (0st, 96% SR) | **1,376** / 1,261 (p90 **2,004**, 1st) | 1 / 3 / 0 |
| `071-v3_balanced_decoy_thin@60` | v3 / 0% | 91.9% / 89.9% | 82% | 1,754 / 1,795 (p90 2,564/2,681) | 657 / 522 (30st) | 4 / **4** / 0 |
| `069-v3_fast_lowhp_swarm@75` | v3 / 0% | 91.6% / 89.3% | 90% | **2,102** / **2,052** (p90 **2,682**, 0/27 SR) | 859 / 847 (6f, 22st) | 4 / 3 / 0 |

## `obs_v4` Temporal Memory & Drift-Control Ratchet (`073`–`077`, 5 x 60m)

- **Architecture & infrastructure added (100% Pure Gym, lossless `v3 -> v4` widening):**
  - **`obs_version: 4`:** 13-channel map (+fading `recent_dwell` trail ch 12), 18 body/memory scalars (+1s `dy/dx`, `stall_pressure`, decaying `recent_hit`, and 4-channel action EMAs), and `(12, 11)` entities (+per-entity `ax/ay` acceleration). Verified `< 1e-5` policy/value equivalence on widening (`TestObsV4TemporalMemory`).
  - **`ppo.target_kl` + full hyperparam PPO rebuild** in `experiments/train_gym/train.py`, curing late-run `@60` PPO collapse.
  - **Procedural `breakout` kind (`composite-9`, 36 proven levels):** symmetric left/right enclosed thick-ceiling corner chimneys, floating solid roof blockers, and upper screen-wrap ledges.
- **Verified findings (`073`–`077`):**
  1. **Temporal memory ramp:** New `v4` input norms grew steadily (`dwell 0.11 -> 0.31`, `recent_hit 0.085 -> 0.227`, `ax/ay 0.04 -> 0.082`) while pushing Gym w/ enemies to `94.2%` (`075@45`) and Gym no-en to `94.5%` (`076@30`).
  2. **HP-conserving clear bonus (`door_hp_bonus=2.0`) + `decoy_doors.penalty=1.60`:** Cut Stage 1 blind falls to `<= 3–6/50`, locked side-room survival at `100%` (`0/52` in `075@45`, `0/21` in `077/model`), and lifted blind Stage 1 clears to **`5/50 (10.0%)`**.
  3. **Policy entropy lock-in vs Stage 2 Screen-0 stalls:** `075@45` climbed Screen-0 2x faster than `057` when it broke out, but had over-sharpened to `mean_entropy=1.353` (vs `1.428` in `057`, `1.466` in `072@45`). Raising `ent_coef 0.0070 -> 0.0088` with right-sized `breakout=2.5` (`077`) restored `entropy=1.480`, cut S2 Screen-0 stalls (`16 -> 7` blind, `10 -> 2` noisy at `@45`), and produced the `10.0%` blind Stage 1 record at `@60`.
  4. **Pool diversity matters:** Over-weighting the 36-level `composite-9` pool at `6.5` (`076`) diluted `marathon` (`53% -> 44%`) and overfit; right-sizing to `2.5` (`077`) avoided dilution.

## Known Blockers & Next Step

- **Blockers:** (1) `obs_v4` temporal weights are still ~10–15% of `v3` scale (especially `stall_pressure` at `0.05` because gym timeouts are `0%`). (2) Stage 2 still has `7` blind Screen-0 stalls and dies in `1200–1599 px` (`enemy_17`, `enemy_9`, `enemy_105`) before reaching the `2,144+ px` exit zone (`max=2,155 px`). (3) Stage 1 still loses ~25/50 runs to `1600–1999 px` Flier (`65/66`) + Reaper (`9/105`) attrition.
- **Next Step:** Expand `breakout` to ~120+ proven levels (`composite-10`), then continue `obs_v4` PPO from `077-v4_ent_balanced/model` (and/or test a parallel branch from `077@45`) with `ent_coef=0.0085`, `lr=1.8e-5 -> 5.0e-6`, `clip_range=0.14`, `target_kl=0.016`, `door=7.0`, `door_hp_bonus=2.5`, `marathon=6.5`, `breakout=3.5`, and heavier `enemy_9`/`enemy_17`/`enemy_105` upper-screen swarm waves to push blind Stage 1 clears past `15%` and hunt for the first blind Stage 2 clear.
