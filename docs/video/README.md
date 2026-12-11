# Kid Icarus AI — YouTube Video Series

Documentation, visual specifications, reference frames, and per-episode production archives for the *Can an AI Beat Kid Icarus Without Ever Playing It?* YouTube series.

## Episodes

| Episode | Milestone / Checkpoint | YouTube | Episode Archive |
| --- | --- | --- | --- |
| **Episode 1** — Pure Gym Blind Exam | [M03](../../MILESTONES.md#m03--first-pure-gym-blind-stage-1-clears-side-room-exit-fix--3-screen-upper-pool-2026-12-08) (`050-v2_upper`) | [Watch on YouTube](https://www.youtube.com/watch?v=Jcop0l_52lc) | [episodes/ep01-pure-gym/](episodes/ep01-pure-gym/README.md) |
| **Episode 2** — Eight Blind Clears | [M04](../../MILESTONES.md#m04--obs_version-3-procedural-pickups--8100-blind-stage-1-clears-2026-12-10) (`067`–`072`) | [Watch on YouTube](https://www.youtube.com/watch?v=zCD6lDqpIhg) | [episodes/ep02-eight-blind-clears/](episodes/ep02-eight-blind-clears/README.md) |

## Specifications & Tooling

- **[PRODUCTION_SPEC.md](PRODUCTION_SPEC.md):** Complete `1920x1080` long-form and `1080x1920` YouTube Shorts visual layouts, color palette, `Avenir Next.ttc` typography, pixel coordinates, `KEEP` vs. `DITCH` overlay policy, kinetic captions standard, locked Qwen3-TTS (`am_fenrir` zero-shot clone) voice & pacing preferences, and repository publishing checklist.
- **[NARRATION_SPEC.md](NARRATION_SPEC.md):** RFC 2119 / RFC 8174 + STE-style specification for text normalization, heteronym IPA checks, Qwen3-TTS (`am_fenrir` clone) synthesis, 4-layer verification gate, `pedalboard` audio mastering, and video-to-voice synchronization.
- **[references/](references/):** Verified `1920x1080` episode screenshots, the annotated pixel-coordinate layout wireframe (`07_layout_wireframe.png`), and `1080x1920` YouTube Shorts reference frames (`08_short_stage1_sideroom.png`, `09_short_stage2_cta.png`).
- **[tools/video/](../../tools/video/):** Local Kokoro-82M & Qwen3-TTS (`am_fenrir` clone) narration synthesis, verification, mastering, HUD/Shorts/Episode 2 multi-grid rendering, and `-14.0 LUFS` muxing pipeline.
