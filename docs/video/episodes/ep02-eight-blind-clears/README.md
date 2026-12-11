# Episode 2 — Eight Blind Clears

**Watch on YouTube:** [My AI Cleared Kid Icarus Stage 1 Without Ever Seeing It — 8 Blind Clears (Ep. 2)](https://www.youtube.com/watch?v=zCD6lDqpIhg)  
**Previous Episode:** [Episode 1 — Pure Gym Blind Exam](https://www.youtube.com/watch?v=Jcop0l_52lc) ([episode archive](../ep01-pure-gym/README.md))

[![Watch Episode 2 on YouTube](screenshots/01_hero_death_swarm.png)](https://www.youtube.com/watch?v=zCD6lDqpIhg)

*Click the frame above to watch Episode 2 on YouTube (`1920x1080`, `60.1 fps`, `1:49`).*

---

## What This Video Shows

Episode 2 continues the **Pure Gym** ground rule introduced in [Episode 1](../ep01-pure-gym/README.md): compact PyTorch reinforcement learning policies trained 100% locally on a MacBook Pro inside procedural fake levels only, with **0% real stages in training**. Every run shown here is a completely blind zero-shot attempt on real NES *Kid Icarus* Stage 1 — no scripts, no memorization, and no edited inputs.

Where Episode 1 stopped just short at the top of the tower, Episode 2 celebrates breaking through Stage 1 while staying honest about what it still takes to get there:

1. **The Pure-Gym Rule & Callback (`0:00`):** Solo blind Stage 1 opening climb recapping the ground rule and Episode 1's cliffhanger.
2. **Eight Blind Stage 1 Clears (`0:20`):** The screen zooms out to a `4x2` grid of eight genuine blind Stage 1 clears from Pure-Gym checkpoints, synchronized in the edit so all eight walk through the top-corridor exit door on the exact same frame (`0:41`, `FINISHED!`).
3. **The Pivot (`0:44`):** *"Congratulations, Pit! He almost... made that look easy. Of course, getting here took a lot of brutal attempts. Here is what the other 95 percent looks like."*
4. **The Other 95 Percent — 24 Blind Deaths (`0:54`):** An escalating `6x4` death wall of 24 real blind Stage 1 failures (pit falls, Reaper ambushes, upper-tower attrition, and Specknose swarms), ending on a four-Specknose dogpile at `1:21`.
5. **All 864 Failed Blind Runs & What's Next (`1:22`):** The camera pulls all the way back to reveal every failed blind run (`864` total: `647` HP deaths, `189` falls, `28` stalls) from the same `906`-run footage pool (`42` clears = `4.6%`), before closing on the road to blind Stage 2.

---

## Recent Progress Captured in Episode 2

Episode 2 draws its `906`-run blind Stage 1 footage pool (`seeds 100–250` across six Pure-Gym checkpoints: `067@45`, `068@75`, `069@75`, `070@75`, `071@60`, and `072@45`) from the **`obs_version: 3`** Pure-Gym progression (`064`–`072`), marking a major jump over Episode 1 (`050-v2_upper`):

- **`obs_version: 3` vision & procedural pickups:** Added live enemy HP, stage-agnostic contact damage, horizontal screen-wrap velocity fixes, and friendly pickup vision (`0x0750`) so Health Chalices and Harps register as pickups instead of Pit's arrows, paired with procedural Chalice/Harp gym drills.
- **5–6 screen marathon & pillars/overhang pools (`composite-7`, `composite-8`):** Expanded Pure-Gym training to longer multi-screen climbs and walled overhang breakouts while capping per-floor kill farming (`kills_paid_per_floor=2`).
- **Side-room survival solved (`100%`):** Raising procedural decoy-door penalties eliminated Stage 1 Enemy Lair deaths (`0/27` in `069@75`, `0/48` across all `070` checkpoints).
- **2x Stage 1 clear rate & new distance records (`seed=100`, `experiments/bench.py`):**
  - `071@60`: **8/100 combined blind Stage 1 clears** (`4/50 = 8.0%` blind + `4/50 = 8.0%` noisy-start), `0/50` stalls, `0/25` side-room deaths (`071@75` hit `5/50 = 10.0%` noisy clears).
  - `069@75`: **7/100 combined clears** (`4/50` blind + `3/50` noisy), record **2,102 px blind / 2,052 px noisy median**, **2,682 px p90**, `0/27` side-room deaths, `90%` Nose rooms.
  - `072@45`: Record **2,004 px blind Stage 2 p90** (`1,376 px` median, `1/50` start stall) alongside `4/100` Stage 1 clears.

---

## Audio & Production Notes

- **Clean isolated NES SFX over one music bed:** Because the NES mixes music and sound effects into a single stream, `tools/video/render_ep2.py` reconstructs each clip's sound effects from the game's per-frame SFX hardware flags (`$0388/$0389/$038B/$038C`) using clean isolated SFX samples layered over a continuous Stage 1 music bed (cutting cleanly to the real stage-clear fanfare at the exit door).
- **Expressive local voice track:** All 7 cues were synthesized locally with **Qwen3-TTS-12Hz-1.7B-Base** zero-shot cloning Episode 1's `am_fenrir` narrator for natural prosody on *"Congratulations, Pit!"* and *"Good luck, Pit!"*, verified via Whisper + IPA + fluency checks and mastered to `-14.0 LUFS`.

---

## Episode Screenshots

| Eight Blind Clears Climbing the Upper Tower (`0:30`) | Synchronized `FINISHED!` Corridor Exit (`0:41`) |
| --- | --- |
| ![Eight Blind Clears Climbing the Upper Tower](screenshots/02_eight_clears_climb.png) | ![All Eight Clears Exiting Together](screenshots/03_eight_clears_finished.png) |

| All 864 Failed Blind Runs Mosaic (`1:26`) | Closing Card (`1:36`) |
| --- | --- |
| ![864 Failed Blind Runs Wall](screenshots/04_wall_864_failed.png) | ![Episode 2 Closing Card](screenshots/05_closing_card.png) |

### Companion YouTube Short (`1080x1920`)

| Short Thumbnail — Last Death Swarm (`0:12.9`) | Vertical 864 Failed Runs Wall (`0:15.8`) | Closing CTA & Related Video Pointer (`0:35.5`) |
| --- | --- | --- |
| ![Short Thumbnail — Last Death Swarm](screenshots/06_short_death_swarm.png) | ![Vertical 864 Failed Runs Wall](screenshots/07_short_wall_864.png) | ![Short Closing CTA](screenshots/08_short_cta.png) |

---

## Files in This Directory

| File | Purpose |
| --- | --- |
| `README.md` | This episode summary, screenshots, benchmark progress context, production notes, and directory guide. |
| `script.yaml` | Complete 7-cue narration script (`display_text`, `tagged_text`, and checkpoint list) used for voice generation and `tools/video/render_ep2.py`. |
| `captions.srt` | Word-aligned SubRip closed-caption track (`15` captions, embedded in the MP4 and ready for YouTube Subtitles). |
| `youtube-metadata.md` | Episode title, copy-paste plain-text YouTube description with rebuilt chapter timestamps, verified stats, and pinned comment. |
| `short_script.yaml` | 5-cue vertical YouTube Short (`1080x1920`) narration script used with Qwen3-TTS (`qwen_am_fenrir`) and `tools/video/render_ep2_short.py`. |
| `short_captions.srt` | Word-aligned SubRip closed-caption track for the Episode 2 companion YouTube Short. |
| `short-metadata.md` | Companion YouTube Short title, plain-text description linking to Episode 2, Related Video notes, and pinned comment. |
| `screenshots/` | Clean `1920x1080` Episode 2 stills (`01`–`05`) and `1080x1920` Short stills (`06`–`08`, including the `0:12.9` Short thumbnail frame). |
