# STATUS.md — Kid Icarus Solver

Updated: 2026-12-15 | Mode: **Pure Gym (0% real stages)** | Compute: Apple Silicon (M5 Pro local)

## Current Champions & Leaders (`seed=100`, `experiments/bench.py`)

- **Overall Champion (`obs_v5`, `PROMOTE` over `077/model`):** `085-v5_soup_sky_reaper/model_at_15_minutes` (`best_model.zip`, `obs_version=5`, `arch=map_v2`, `buttons=clean_v2`, 0% real)
  - **Multi-Stage Composite:** **`43.77/100`** (`+3.97` over `077/model`'s `39.80`, zero stage collapse across `1-1..3-1`)
  - **Stage 1-1:** `5/50 (10.0%)` blind + `3/50 (6.0%)` noisy (**`8/100` combined**), `1,920` / `2,001 px` med, `2,682` / `2,554 px` p90, **`0/100` stalls**, `5` blind falls
  - **Stage 1-2:** `1,358` / `1,184 px` med (`1,829` / `1,765 px` p90, **`0/100` Screen-0 stalls**, **`2,246 px` noisy max** — first run past the `r136->r140` overhang!)
  - **Multi-Stage Blind (`1-3` / `1-4` / `2-1` / `3-1`):** `1-3` **`1,090 px`** med (`1,957 px` p90), `1-4` `1.00` rooms, `2-1` `192 px` med, `3-1` **`1,184 px`** med (`44.11/100`)
  - **Held-out Gym / Nose:** `90.9%` no-en, `92.2%` en, `65.3%` low-HP (`2–3` HP), **`47/50 (94.0%)` Nose** (all-time record)
- **Specialist `obs_v5` Leaders (0% real):**
  - **Blind Stage 1 Clear Record:** `083-v5_sharpshooter_combat@30` (`best_model.zip`) — **`6/50 (12.0%)` blind clears** + `3/50` noisy (`9/100`), **`2,100` / `2,098 px` med**, **`0/16` SR deaths**, `0/100` S2 S0 stalls, `40.48` comp (held on W3-1 `36.4`).
  - **Noisy Stage 1 Clear Record & Runner-up Composite:** `082-v5_pillars_lowhp_push@30` (`best_model.zip`) — **`43.45/100` comp**, `3` blind + **`6/50 (12.0%)` noisy clears** (`9/100`), **`1,395` / `1,308 px` S2 med**, `3/100` S2 S0 stalls (held on W3-1 `36.3`).
  - **Stage 2 p90 Record:** `080-v5_bimodal_hp@30` (`best_model.zip`) — **`2,063 px` blind S2 p90**, `0/50` blind / `1/50` noisy S2 S0 stalls, `41.74` comp, `92%` Nose.
  - **Stage 2 Blind Median Record:** `085-v5_soup_sky_reaper@45` — **`1,464 px` blind S2 med** (`1,901 px` p90, `2,155 px` max).

## Multi-Stage Leaderboard (`seed=100`, `experiments/bench.py`)

| Run / Copy | Obs | Comp | Gym (no-en / en / lowHP) | Nose | Stage 1-1 b/n (clears, med) | Stage 1-2 b/n (med, S0st) | 1-3 / 3-1 med |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`085-v5_soup_sky_reaper@15`** *(Champ)* | v5 | **43.77** | 90.9 / 92.2 / 65.3% | **94%** | **5/3** (1,920 / 2,001) | 1,358 / 1,184 (**0/0**st, max **2,246**) | **1,090** / 1,184 |
| `082-v5_pillars_lowhp_push@30` | v5 | 43.45 | 90.6 / 91.2 / 66.2% | 88% | 3/**6** (1,901 / 1,869) | **1,395** / **1,308** (3/0st) | 937 / 895 |
| `080-v5_bimodal_hp@30` | v5 | 41.74 | **93.5** / **93.8** / 66.6% | 92% | 3/4 (2,004 / 1,846) | 1,325 / 1,099 (**0/1**st, p90 **2,063**) | 1,041 / 961 |
| `086-v5_nohit_fullhp_dodge@15` | v5 | 40.50 | **94.2** / 90.6 / 64.3% | 88% | 1/4 (1,840 / 1,795) | 1,308 / 1,070 (8/0st) | 994 / **1,286** |
| `083-v5_sharpshooter_combat@30` | v5 | 40.48 | 93.2 / 90.3 / 64.6% | 90% | **6**/3 (**2,100** / **2,098**, 0/16 SR) | 1,274 / 1,069 (**0/0**st) | 939 / 901 |
| `077-v4_ent_balanced/model` *(Prior v4)* | v4 | 39.80 | 91.2 / 92.2 / 66.6% | 90% | 5/1 (1,989 / 1,755) | 1,113 / 985 (7/7st) | 383 / **1,380** |
| `087-v5_sharpshooter_sky_battle@15` | v5 | 39.21 | 90.9 / 87.3 / 62.0% | 86% | 3/3 (2,004 / 1,843, 0/39 SR) | 994 / 995 (1/0st) | 996 / 1,093 |

## Whole-Game Upgrade & Pure-Gym Ratchet (`078`–`087`)

- **Phase 1 — Full-Game ROM Index (`docs/full_game_rom_index.md`):** Indexed Worlds 1–3, Fortresses (`1-4..3-4`), and Sky Palace RAM layout (`0x00A0`, `0x006F` eggplant curse, live tile buffers `0x0500`/`0x0600`, scroll bytes), universal metatile physics (hazards, hot springs, ice, ceiling doors, hatches), per-world HP/damage tables, and 16-family universal enemy behavior traits.
- **Phase 2 — `obs_v5`, `clean_v2`, Low-HP Gym, Slice A W3 Gym, Multi-Stage Bench:**
  - **`obs_version=5` + `buttons=clean_v2`:** `(16, 18, 16)` map (+ladder/portal, hazard, special/ice channels), `(22,)` scalars (+`goal_dx/dy`, `wraps_horizontally`, `eggplant_cursed`), `(12, 17)` entities (+5 universal traits + family ID), standalone `("UP",)` action 19, and per-sample circular vs zero horizontal conv padding. Lossless `< 1e-5` widening from `077/model` verified in `tests/test_env_parity.py`.
  - **Gym & Benchmark Upgrades:** Capped low-HP ranges (`[2, 3]` / `[2, 4]`), bimodal `full_hp_share`, `all_underworld_sources` (all 46 screens of `1-1..1-3`), Slice A World 3 Skyworld procedural gym (`world3.share`), expanded `composite-10` pool (**144 proven `breakout` levels**), optional `door_no_hit_bonus`, and 2-tier multi-stage `experiments/bench.py` with weakest-link composite (`0..100`) and No-Collapse promotion guardrail (`<= 15%` drop).
- **Key Verified Findings (`078`–`087`):**
  1. **HP=7 OOD Stall Fix:** Capping 100% of enemy episodes at `2–4` HP (`078`/`079`) starved `HP=7` and caused Screen-0 stalls; adding bimodal `full_hp_share=0.25–0.30` (`080`–`085`) eliminated Stage 1-2 Screen-0 stalls (`7/7 -> 0/0`).
  2. **D-039 & First-Hit Cliff Guardrail:** Both nonzero `reward.fall=0.55` (`084`) and a large `-9.24` first-hit cliff (`086`: `door_no_hit_bonus=5.5`, `per_health_point_lost=3.1`) induce overhead-enemy hesitation and stalls; keep `fall=0.0` and moderate `per_health_point_lost ~ 2.15–2.25`.
  3. **Same-Basin Souping + Surgical World 3 Share:** 50/50 weight soup of `082@30` (footing) + `083@30` (combat) followed by 15m KL-braked fine-tuning with `world3.share=0.09` (`085@15`) preserved `5` falls, `0/100` S2 S0 stalls, `94%` Nose, and lifted World 3-1 back above the guardrail (`44.11`), promoting composite `43.77/100`.
  4. **HP-Dependent Attrition Diagnostic:** On `085@15`, Pit took ~2x more hits per 100 steps at `HP=5..7` (`0.68–0.85`) than at `HP=1..3` (`0.37–0.44`), bleeding >50% of HP in `0..799 px` on Stage 1-1 (`0..399 px` on Stage 1-2) before reaching the Reaper/Flier gauntlets.

## Known Blockers & Next Step

- **Blockers:** (1) Blind Stage 1-1 clears reached `6/50 (12.0%)` (`083@30`) and `5/50 (10.0%)` (`085@15`), just short of the `>= 15% (8+/50)` target, due to early-screen HP bleed (`0..799 px`) followed by Reaper/Reapette (`enemy_9`/`enemy_105`) + Flier (`65/66`) attrition at `1600–2565 px`. (2) Stage 1-2 reached `2,246 px` noisy max (`085@15`) and `1,464 px` blind med (`085@45`) with `0/100` S0 stalls, but still needs ~2–3 more HP preserved past `1200–1799 px` (`enemy_9`/`enemy_17`) to reach the `3,115 px` exit. (3) Fortress `1-4` and Overworld `2-1` await Slice B/C procedural gym generators (currently 0% trained).
- **Next Step:** Run a full 45–60m `obs_v5` PPO refinement from `085@15` (and test a 60/40 soup of `085@15` + `083@30`) combining `083`'s active combat (`per_kill=1.40`, `battle.share=0.04` on Reaper/Flier/Snake screens) with mild `door_hp_bonus=3.5` and `world3.share=0.06–0.08` to push blind Stage 1 clears `>= 15% (8+/50)` and clear Stage 1-2, then implement Slice B (World 2 horizontal procedural gym) and Slice C (Fortress room-grid gym).
