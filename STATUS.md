# STATUS.md — Kid Icarus Solver

Updated: 2026-12-20 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Champions & Leaders (`seed=100`, `experiments/bench.py`)

- **Overall Champion (`obs_v5`, `PROMOTE` over `077/model`):** `085-v5_soup_sky_reaper/model_at_15_minutes` (`best_model.zip`, `obs_version=5`, `arch=map_v2`, `buttons=clean_v2`, 0% real)
  - **Multi-Stage Composite:** **`43.77/100`** (`+3.97` over `077/model`'s `39.80`, zero stage collapse across `1-1..3-1`)
  - **Stage 1-1:** `5/50 (10.0%)` blind + `3/50 (6.0%)` noisy (**`8/100` combined**), `1,920` / `2,001 px` med, `2,682` / `2,554 px` p90, **`0/100` stalls**, `5` blind falls
  - **Stage 1-2:** `1,358` / `1,184 px` med (`1,829` / `1,765 px` p90, **`0/100` Screen-0 stalls**, **`2,246 px` noisy max** — first run past the `r136->r140` overhang!)
  - **Multi-Stage Blind (`1-3` / `1-4` / `2-1` / `3-1`):** `1-3` **`1,090 px`** med (`1,957 px` p90), `1-4` `1.00` rooms, `2-1` `192 px` med, `3-1` **`1,184 px`** med (`44.11/100`)
  - **Held-out Gym / Nose:** `90.9%` no-en, `92.2%` en, `65.3%` low-HP (`2–3` HP), **`47/50 (94.0%)` Nose** (all-time record)
- **Specialist `obs_v5` Leaders (0% real):**
  - **Combined Stage 1-1 Clear & Low-HP Record:** `093-v5_soup_wave_maint/model` (`best_model.zip`, `40.36` comp) — **`10/100` combined S1 clears** (`5/50` blind + `5/50` noisy, `2,052` / `2,053 px` med, `55.60` / `55.62` scores), **`84.4%` low-HP gym** (`@15`, `83.1%` @90, all-time record), `1.96` `gym_en` kills, `82%` Nose.
  - **Blind Stage 1 Clear Record:** `083-v5_sharpshooter_combat@30` (`best_model.zip`) — **`6/50 (12.0%)` blind clears** + `3/50` noisy (`9/100`), `2,100` / `2,098 px` med, **`0/16` SR deaths**, `0/100` S2 S0 stalls, `40.48` comp.
  - **Blind Stage 1 Median & #3 Composite:** `091-v5_soup_wave_reaper@30` (`best_model.zip`, **`42.06/100` comp**) — `9/100` combined S1 clears (`3` blind + `6/50` noisy, `3` blind falls), **`1,361` / `1,189 px` S2 med** (`1,875 px` blind p90, `4` blind falls, `0/100` S0 stalls), `1,044 px` S1-3; `@15` hit all-time **`2,239 px` blind Stage 1-1 median** (`4/50` clears).
  - **Noisy Stage 1 Clear Record:** `090-v5_wave_dialed_climbs/model` (`best_model.zip`, `38.46` comp; `@30` `38.48` comp with `4/50` blind + `4/50` noisy S1) — **`7/50 (14.0%)` noisy Stage 1-1 clears** (`57.15` score, all-time record), `80.5%` low-HP gym, `1.96` `gym_en` kills, `84%` Nose, `993 px` S1-3.
  - **Runner-up Composite:** `082-v5_pillars_lowhp_push@30` (`best_model.zip`) — **`43.45/100` comp**, `3` blind + `6/50 (12.0%)` noisy clears (`9/100`), **`1,395` / `1,308 px` S2 med**, `3/100` S2 S0 stalls.
  - **Stage 2 p90 Record:** `080-v5_bimodal_hp@30` (`best_model.zip`) — **`2,063 px` blind S2 p90**, `0/50` blind / `1/50` noisy S2 S0 stalls, `41.74` comp, `92%` Nose.
  - **Wave Combat Record:** `089-v5_wave_combat_climbs` (`best_model.zip` @90, `38.04` comp) — `83.4%` low-HP gym (`@15`, `81.2%` @90), **`2.02` `gym_en` mean_kills**, **`2,342 px` blind S2 max** (`@15`).

## Multi-Stage Leaderboard (`seed=100`, `experiments/bench.py`)

| Run / Copy | Obs | Comp | Gym (no-en / en / lowHP) | Nose | Stage 1-1 b/n (clears, med) | Stage 1-2 b/n (med, S0st) | 1-3 / 3-1 med |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`085-v5_soup_sky_reaper@15`** *(Champ)* | v5 | **43.77** | 90.9 / 92.2 / 65.3% | **94%** | 5/3 (1,920 / 2,001) | 1,358 / 1,184 (**0/0**st, max **2,246**) | **1,090** / 1,184 |
| `082-v5_pillars_lowhp_push@30` | v5 | 43.45 | 90.6 / 91.2 / 66.2% | 88% | 3/6 (1,901 / 1,869) | **1,395** / **1,308** (3/0st) | 937 / 895 |
| `091-v5_soup_wave_reaper@30` | v5 | 42.06 | 93.5 / 89.3 / 65.9% | 84% | 3/6 (1,867 / 1,790; @15 **2,239**) | 1,361 / 1,189 (**0/0**st, 4 falls) | 1,044 / 890 |
| `080-v5_bimodal_hp@30` | v5 | 41.74 | **93.5** / **93.8** / 66.6% | 92% | 3/4 (2,004 / 1,846) | 1,325 / 1,099 (**0/1**st, p90 **2,063**) | 1,041 / 961 |
| `086-v5_nohit_fullhp_dodge@15` | v5 | 40.50 | **94.2** / 90.6 / 64.3% | 88% | 1/4 (1,840 / 1,795) | 1,308 / 1,070 (8/0st) | 994 / **1,286** |
| `083-v5_sharpshooter_combat@30` | v5 | 40.48 | 93.2 / 90.3 / 64.6% | 90% | **6**/3 (2,100 / **2,098**, 0/16 SR) | 1,274 / 1,069 (**0/0**st) | 939 / 901 |
| `093-v5_soup_wave_maint/model` | v5 | 40.36 | 90.9 / 88.3 / **83.1%** | 82% | **5/5** (**10/100**, 2,052 / 2,053) | 859 / 859 (1/0st, 23/23 falls) | 808 / 814 |
| `077-v4_ent_balanced/model` *(Prior v4)* | v4 | 39.80 | 91.2 / 92.2 / 66.6% | 90% | 5/1 (1,989 / 1,755) | 1,113 / 985 (7/7st) | 383 / **1,380** |
| `090-v5_wave_dialed_climbs/model` | v5 | 38.46 | 89.3 / 89.0 / 80.5% | 84% | 1/**7** (1,909 / 1,782, kills 1.96) | 859 / 859 (1/2st, 27/29 falls) | 993 / 856 |

## Whole-Game Upgrade & Pure-Gym Ratchet (`078`–`093`)

- **Phase 1 — Full-Game ROM Index (`docs/full_game_rom_index.md`):** Indexed Worlds 1–3, Fortresses (`1-4..3-4`), and Sky Palace RAM layout, universal metatile physics, per-world HP/damage tables, and 16-family universal enemy behavior traits.
- **Phase 2 — `obs_v5`, `clean_v2`, Low-HP Gym, Slice A W3 Gym, Multi-Stage Bench:**
  - **`obs_version=5` + `buttons=clean_v2`:** `(16, 18, 16)` map, `(22,)` scalars, `(12, 17)` entities (+5 traits + family ID), standalone `("UP",)` action 19, per-sample circular vs zero horizontal conv padding. Lossless `< 1e-5` widening verified in `tests/test_env_parity.py`.
  - **Gym & Benchmark Upgrades:** Capped low-HP ranges (`[2, 3]` / `[2, 4]`), bimodal `full_hp_share`, `all_underworld_sources` (all 46 screens of `1-1..1-3`), Slice A World 3 Skyworld gym (`world3.share`), expanded `composite-10` pool (144 `breakout` levels), 14-wave combat arena (`wave.share`), and 2-tier multi-stage `experiments/bench.py` (`0..100` composite + No-Collapse guardrail).
- **Key Verified Findings (`078`–`093`):**
  1. **HP=7 OOD Stall Fix (`080`–`085`):** Bimodal `full_hp_share=0.25–0.30` eliminated Stage 1-2 Screen-0 stalls (`7/7 -> 0/0`).
  2. **D-039 & First-Hit Cliff Guardrail (`084`, `086`):** Keep `fall=0.0`, `door_no_hit_bonus=0.0`, and moderate `per_health_point_lost ~ 2.15–2.25`.
  3. **Same-Basin Souping + Surgical World 3 Share (`085@15`):** 50/50 soup of `082@30` + `083@30` + 15m KL-braked polish (`world3.share=0.09`) promoted `43.77/100` (`94%` Nose, `44.11` W3-1).
  4. **Wave Arena Tradeoff (`089`–`091`):** `wave-arena` boosted `gym_en` kills (`0.17 -> 2.02`), `gym_low_hp` (`65.3% -> 83.4%`), and noisy S1 clears (`7/50`), but `wave.share=0.0` in `091` caused `gym_en` kills (`1.75 -> 0.20`) and `gym_low_hp` (`82.1% -> 67.2%`) to collapse within 15m.
  5. **Root Cause of S1-2 Chasm Falls (`093`):** Even when `wave-arena` was capped to `2.4%` of PPO steps (`wave.share=0.05`, `in_room_flag=true`, `end_on_hit=true`, `max_steps=180`), `093` preserved `1.96` `gym_en` kills, hit all-time records in `gym_low_hp` (`84.4%` @15, `83.1%` @90) and **combined Stage 1-1 clears (`10/100`: `5/50` blind + `5/50` noisy, `2,052/2,053 px` med)**, **yet still suffered `23/50` blind + `23/50` noisy S1-2 chasm falls at `600-799 px` (`859 px` med)**. Thus, aggressive strafe-and-shoot habits on narrow ledges (not wave step share) drive S1-2 chasm falls.

## Known Blockers & Next Step

- **Blockers:** (1) Blind Stage 1-1 clears are `6/50 (12.0%)` (`083@30`) / `5/50 (10.0%)` (`085@15`, `093/model`), short of `>= 20%`, due to Reaper/Flier attrition at `1600–2565 px`. (2) High-kill combat policies (`1.96` kills) strafe off narrow ledges over chasms (`23/50` S1-2 falls at `600-799 px`), whereas `wave.share=0.0` erases shooting (`0.20` kills). (3) Fortress `1-4` and Overworld `2-1` await Slice B/C procedural gym generators.
- **Next Step (Iteration 5):** Train 90m directly from **`from=085-v5_soup_sky_reaper/model_at_15_minutes`** (`real_stage.share=0.0`, `seed=14`) with a **chasm-aware selective-combat regime** that teaches Pit to shoot without stepping off narrow ledges: **`wave.share=0.02`, `wave.end_on_hit=true`, `wave.in_room_flag=true`, `wave.max_steps=150`, `wave.reward_scale=0.35`** paired with moderate **`reward.per_kill=1.0`** (down from `1.40` so Pit does not abandon chasm footing to chase kills), heavily upweighted narrow-ledge/chasm enemy climbs (**`kinds.pillars=11.0`, `kinds.long-jumps=6.5`, `kinds.breakout=7.0`, `kinds.thin-floors=7.0`**), `world3.share=0.09`, `nose_room.share=0.19`, `door_hp_bonus=3.5`, `full_hp_share=0.25`, `per_health_point_lost=2.25`, `fall=0.0`, `ppo.learning_rate=1.0e-5`, `ppo.lr_end=2.5e-6`, `ppo.target_kl=0.013`. Benchmark `@15`, `@30`, `@60`, and `@90` (target: `gym_en` kills `0.6–1.2`, S1-2 falls `<= 8`, S1-2 med `>= 1,350 px`, S1 clears `>= 12/100`, composite `> 44.5`).
