# STATUS.md — Kid Icarus Solver

Updated: 2026-12-08 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Pure-Gym Champion

- **Overall Champion (Stage 1, Stage 2, Gym, Nose Rooms):** `048-v2_final/model` (`best_model.zip`, 525K params / 2.3 MB, `obs_version=2`, `arch=map_v2`, `buttons=clean`, 0% real stages)
  - **Stage 1 (blind zero-shot):** median **1,636 px** (1,487 px noisy, p90 **2,102 px**, noisy max **2,518 px**), 0/50 clears (+521 px blind / +587 px noisy over `034@30`)
  - **Stage 2 (blind zero-shot):** median **928 px** (936 px noisy, p90 **1,542–1,588 px**, max **1,814–1,828 px**), 0/50 clears (+70 px blind / +173–251 px noisy over `041@210`)
  - **Held-out Gym (`test-1`):** **275/308 (89.3%)** no-enemies, **263/308 (85.4%)** w/ enemies (`hp_lost=0.78`), **34/50 (68.0%)** random-HP nose rooms

## Leaderboard (seed=100, `experiments/bench.py`)

| Run / Copy | Arch / Real% | Gym (no-en / en) | Nose (rand HP) | Stage 1 blind / noisy (med px) | Stage 2 blind / noisy (med px) | Clears S1 / S2 |
| --- | --- | --- | --- | --- | --- | --- |
| **`048-v2_final`** | `map_v2` / 0% | **275/308** / **263/308** | **34/50** | **1,636** / **1,487** (max 2,518) | **928** / **936** (max 1,828) | 0 / 0 |
| `047-v2_scale_combat` | `map_v2` / 0% | 251/308 / 233/308 | 25/50 | 1,492 / 1,445 (max 2,102) | 858 / 704 (max 2,006) | 0 / 0 |
| `046-v2_combat` | `map_v2` / 0% | 229/308 / 203/308 | 5/50 | 1,436 / 1,436 (max 1,910) | 660 / 660 (max 998) | 0 / 0 |
| `045-v2_composite` | `map_v2` / 0% | 135/308 / 148/308 | 5/50 | 1,338 / 1,091 (max 1,441) | 509 / 557 (max 1,062) | 0 / 0 |
| `034@30` *(hist S1)* | `map` v1 / 0% | 247/308 / 206/308 | 1/50 | 1,115 / 900 (max 2,433) | 698 / 589 (max 1,541) | 0 / 0 |
| `041@210` *(hist S2)* | `map` v1 / 0% | 261/308 / 234/308 | 32/50 | 898 / 778 (max 2,004) | 858 / 685 (max 1,062) | 0 / 0 |
| `042@60` *(ref)* | `map` v1 / 10% | 262/308 / 236/308 | 25/50 | 1,798 / 1,754 (max 2,438) | 859 / 709 (max 1,814) | 0 / 0 |

## Completed Overnight (2026-12-08, Pure Gym 044–048)

1. **Critic-only warmup (`train.py`, `config.yaml`):** Added `ppo.critic_warmup_rollouts` (freezes actor + features_extractor while calibrating value head on BC-initialized runs) and automatic PPO rebuild on hyperparameter changes when resuming via `from=`.
2. **Composite multi-mechanic procedural gym (`gym_maker.py`, pool `composite-1`):** Added 111 proven 2-screen `composite` levels blending open thin-floor vertical chains, open-air wrap jumps, low-roof cave passages, and mini walled shafts.
3. **5-round Pure-Gym progression (`044` -> `048`, ~6.25 hrs total PPO on M5 Pro):**
   - `044-v2_ppo` (50m): BC -> PPO with 8-rollout critic warmup; 90–92% side-room survival, 371 px S1 / 219 px S2.
   - `045-v2_composite` (65m): Added `composite-1` + `n_steps=256`; broke `034@30` Stage 1 record (1,338 px blind / 1,091 px noisy).
   - `046-v2_combat` (75m): Raised `enemies.share=0.6`, `per_health_point_lost=1.5`, `per_kill=0.25`; Stage 1 hit 1,436 px blind/noisy, gym jumped to 74.4%, fall deaths dropped to 1/50 S1 and 8/50 S2.
   - `047-v2_scale_combat` (90m): Staged nose-room mastery (`lowest_health=4`, `share=0.30`) + `per_health_point_lost=2.0`; nose rooms jumped 5x (50%), Stage 1 hit 1,492 px (p90 2,006 px), Stage 2 hit 858 px med / 2,006 px max.
   - `048-v2_final` (95m): Low-HP nose-room hardening (`lowest_health=1`), `ent_coef=0.005`, `lr=1e-4 -> 3e-5`; swept every Pure-Gym benchmark record and beat `042@60` on gym, nose rooms, and blind Stage 2.

## Known Blockers (for Blind Stage 1 & Stage 2 Clears)

- **Stage 1 late falls & side rooms (`1800-2199 px` + `1200-1399 px`):** `048` reaches `2,102 px` (p90) and `2,518 px` (noisy max), with remaining deaths split between late narrow-ledge falls (`25/50`) and voluntary entry into mid-stage side rooms (`12/14` blind, `18/19` noisy) treated like exit doors.
- **Stage 2 upper climbs (`1200-1828 px`):** Falls at `600-799 px` dropped sharply (`11/50` vs `34/50` in `041@210`), shifting remaining deaths up to `1200-1699 px` falls + late-stage enemies (`enemy_9`, `enemy_10`, `enemy_105`) and occasional `800-999 px` stalls (`7/50`).

## Next Step

- Push `048-v2_final` over the finish line for blind zero-shot Stage 1/2 clears: add non-exit decoy/side doors (or tougher 3-screen `composite` + high-altitude narrow-ledge/flier-wave pools) so Pit stops mistaking mid-stage doors for exits and sharpens upper-stage fall recovery.
