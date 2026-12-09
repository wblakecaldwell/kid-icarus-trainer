# Kid Icarus AI — YouTube Video Series

Documentation, visual specifications, reference frames, and per-episode production archives for the *Can an AI Beat Kid Icarus Without Ever Playing It?* YouTube series.

## Episodes

| Episode | Milestone / Checkpoint | YouTube | Episode Archive |
| --- | --- | --- | --- |
| **Episode 1** — Pure Gym Blind Exam | [M03](../../MILESTONES.md#m03--first-pure-gym-blind-stage-1-clears-side-room-exit-fix--3-screen-upper-pool-2026-12-08) (`050-v2_upper`) | [Watch on YouTube](https://www.youtube.com/watch?v=Jcop0l_52lc) | [episodes/ep01-pure-gym/](episodes/ep01-pure-gym/README.md) |

## Specifications & Tooling

- **[PRODUCTION_SPEC.md](PRODUCTION_SPEC.md):** Complete `1920x1080` long-form and `1080x1920` YouTube Shorts visual layouts, color palette, `Avenir Next.ttc` typography, pixel coordinates, `KEEP` vs. `DITCH` overlay policy, kinetic captions standard, locked Kokoro (`am_fenrir`) voice & pacing preferences, and repository publishing checklist.
- **[NARRATION_SPEC.md](NARRATION_SPEC.md):** ASD-STE100 specification for text normalization, heteronym IPA checks, 4-layer verification gate, `pedalboard` audio mastering, and video-to-voice synchronization.
- **[references/](references/):** Verified `1920x1080` episode screenshots, the annotated pixel-coordinate layout wireframe (`07_layout_wireframe.png`), and `1080x1920` YouTube Shorts reference frames (`08_short_stage1_sideroom.png`, `09_short_stage2_cta.png`).
- **[tools/video/](../../tools/video/):** Local Kokoro synthesis, verification, mastering, HUD/Shorts rendering, and `-14.0 LUFS` muxing pipeline.
