# Experiment History (001–042) & Technical Lessons

Neutral engineering summary of the initial 42 PPO experiments (October 2026) prior to the Minimal Effective Ratchet refactor. Local checkpoints for runs `001`–`042` remain on disk under `experiments/*/runs/` and stay loadable via `tests/test_env_parity.py`.

## Summary of Experiments 001–042

| Run | Focus / Change | Outcome | Takeaway |
| --- | --- | --- | --- |
| `001`–`003` | Raw 2 KB RAM input, height reward, snapshot starts | Stalled at 54 px ledge | Unstructured RAM did not generalize |
| `004`–`005` | Pixel screen input (8 h); fixed scroll-vs-altitude reward bug | 0 px from start | Stage start requires stepping down 1 block first |
| `006` | Centered near+far views, been-here map, block exploration bonus | Median 1,656 px, best 1,964 px | First real climber; been-here layer unlocked climbing |
| `007` | Added +5 reward for touching the harp | Median 1,429 px | Never touched harp; worse overall |
| `008` | Expanded action space to full 36 button combinations | Median 1,345 px | Holding `DOWN` suppresses jump in Kid Icarus |
| `009` | 40% starts below fall zones | Median 710 px | Exploited +5 harp vs -3 death reward |
| `010` | Increased death penalty to -10 | Median 12 px | Learned to stand still to avoid dying |
| `011`–`012` | Penalty (-0.5) for crouch-dropping through thin floors (8 h) | Median 1,960 px | Best Stage-1-trained climber; stalled at rock-pillar wall (~1,900 px) |
| `013` | Wall practice run | Cut short | Switched all training launches to detached `nohup caffeinate` |
| `014` | +1.0 per new platform | Median 1,183 px | Farmed platforms into dead ends |
| `015`–`016` | Pure procedural gym (7 provably-beatable level kinds, 9 h) | 53% on 308 held-out `test-1` levels | Proved gym generalizes to unseen levels; best Stage 1 at 4–4.5 h (1,346 px), degraded later |
| `017`–`018` | Wider near window (half-res, then full-res 11.6M weights) | 33.5% / 25% gym | Half-res blurred 2 px landing margins; full-res too slow/large |
| `019` | Added walled `no-fall` and `switchback` gym kinds | Worse on Stage 1 | Open-edge levels wrapped horizontally while walled levels forbade wrapping |
| `020` | Structured `map` view (18x16 centered block grid + 6 scalars) | 106/308 gym, 1.6x faster | Matched pixel view per step at much higher throughput; adopted for all later runs |
| `021`–`022` | Added `cave` and `low-cave` kinds (8 h fresh run) | 237/308 gym; Stage 1 med 806 px | Overhead geometry transferred to Stage 1; high variance between 30-min copies |
| `023`–`024` | Fine-tuned on `chute`, then `up-through` kinds | 48/48 chutes, 59/61 up-throughs; Stage 1 med 694 px | Fine-tuning learned new kinds rapidly but caused catastrophic forgetting of old kinds |
| `025` | Added 12-nearest enemy radar + Stage-1 enemies in 50% of gym runs | First Stage-1 clears: **3 in 1 h** (3,130 attempts) | Pure-gym policy cleared real Stage 1 zero-shot |
| `026`–`028` | `end_at_first_hit`, fall penalty (-3), timeout penalty (-3) | Gym collapsed (90–103/308) | Free fall + hit-ends-run caused pit-jumping; -3 fall penalty caused jumping paralysis |
| `029`–`031` | Control (no change), hit cost -2, kill bonus +0.2 at LR `2.5e-4` | Control collapsed after 50 min (126/308) | Revealed fine-tuning instability at LR `2.5e-4` confounded `026`–`031` |
| `032`–`034` | Reduced fine-tune LR to `1e-4` (control, paid kills, hit cost -2) | `032`: 240/308; **`034@30`: 7 Stage-1 clears/hr**, med 1,115 px | Lower LR solved fine-tune collapse; `034@30` remains best pure-gym Stage-1 player |
| `035`–`036` | Continued `032` twice at LR `1e-4` | 265/308 gym, **0 Stage-1 clears** | Gym score and real-stage transfer diverged |
| `037`–`038` | Battle rooms (exited early); nose room v1 (div-by-zero crash) | Stopped / crashed | Led to locked-door procedural nose rooms |
| `039`–`040` | Procedural nose rooms + distinct heart class (+0.1 reward) | 45/50 nose rooms, 266/308 gym; 0 Stage-1 clears | Cleared gym nose rooms reliably but still died in real Stage-1 nose room |
| `041` | Nose rooms at random starting HP (1–7) | 34/50 random-HP rooms, 264/308 gym w/ enemies; Stage 2 med **858 px** | Best pure-gym Stage-2 climber and gym score; still 0 Stage-1 clears |
| `042` | 10% real Stage 1 mixed into training (stopped at 81 min) | Stage 1 med 1,798 px (0 clears); Stage 2 flat at 859 px (709 px noisy) | Confirmed mixing Stage 1 overfits Stage 1 without improving blind Stage 2 |

## Key Technical Lessons Carried Forward

1. **Gym score does not guarantee real-stage transfer:** Always evaluate every candidate checkpoint directly on held-out real Stage 1 and Stage 2 (`experiments/bench.py`).
2. **Real-stage training overfits rather than generalizes:** Experiment `042` jumped +900 px on Stage 1 with +0 px gain on blind Stage 2 (-54 px under D-007 noise). Pure Gym (0% real stages) keeps both Stage 1 and Stage 2 honest blind tests.
3. **Fine-tuning requires low LR (`<= 1e-4`) and anti-forgetting:** Constant `2.5e-4` caused even the unchanged control (`029`) to lose previously mastered level kinds within 50 minutes.
4. **Discounting (`gamma = 0.995` at 15 Hz, ~9 s half-life) distorts sparse penalties:** Immediate fall penalties (-3) dominate far-future timeout penalties (~0.002 discounted), causing the policy to freeze instead of jumping.
5. **Observation parity between gym and real stages is mandatory:** Entering real side rooms set `away_from != None`, which silently zeroed out both the block map and enemy radar in `_map()`, causing `041` (64% gym nose-room clear rate) to die in 19/22 real side-room entries.
6. **Avoid flat high-parameter FC bottlenecks and stage-specific IDs:** `MapExtractor`'s `Linear(18432, 256)` (4.7M weights) and hardcoded Stage-1 enemy IDs (`enemy_9`, `enemy_10`, `enemy_41` map to `"other"`) hurt generalization to Stage 2.
