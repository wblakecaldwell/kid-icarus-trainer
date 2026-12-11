# Kid Icarus AI — YouTube Video Production Specification

This document lives in `docs/video/` alongside `NARRATION_SPEC.md` and the reference images in `docs/video/references/`. It is the complete, pixel-exact blueprint for the visual aesthetic, layout geometry, color palette, typography, overlay rules, locked narration voice, pacing, freeze-hold editing, and YouTube packaging for all episodes of the *Kid Icarus AI* YouTube series.

> **Guiding Principle:** Every visual and spoken choice is designed strictly for **YouTube viewers**—never as an internal developer dashboard. Internal experiment identifiers, model names, emulator names, and debug badges must never appear in a rendered episode.

---

## 1. Visual Reference Gallery

All reference frames are captured directly from the verified Episode 1 master (`1920x1080`, `60.1 fps`) and stored permanently in `docs/video/references/`.

### 1.1 Annotated 1920x1080 Layout Wireframe
![Annotated 1920x1080 Layout Wireframe](references/07_layout_wireframe.png)

### 1.2 Mode States & End Screen

| Mode / Scene | Reference Frame |
| --- | --- |
| **Procedural Gym Training** (`#38BDF8` Sky Blue pill) | ![Procedural Gym Training](references/01_gym_climb.png) |
| **Procedural Gym • Ambush Room Drill** (`#F59E0B` Amber pill) | ![Ambush Room Drill](references/02_gym_ambush.png) |
| **Blind Exam #1 • Real Stage 1 Opening** (`#34D399` Emerald pill, motionless starting-door hold) | ![Stage 1 Opening](references/03_stage1_opening.png) |
| **Blind Exam #1 • Real Stage 1 Side Room** (Active `#FB923C` Side-Room Mode bar, zero freeze-hold badge) | ![Stage 1 Side Room](references/04_stage1_side_room.png) |
| **Blind Exam #2 • Real Stage 2** (`#C084FC` Violet pill, unseen terrain & enemies) | ![Stage 2 Blind](references/05_stage2_blind.png) |
| **Episode End-Screen Summary** (Clean baseline stats & next-episode goals) | ![End Screen](references/06_end_screen.png) |

---

## 2. Container, Frame Rate & Encoding Standards

| Parameter | Required Value | Notes |
| --- | --- | --- |
| **Resolution** | `1920 x 1080` (`16:9`) | Full HD progressive (`yuv420p`) |
| **Frame Rate** | Native NES `60.0998 fps` (`937978/15607`) | Active gameplay is strictly `1.0x` real emulator speed |
| **Video Codec** | `H.264` (`libx264`, `-preset fast`, `-crf 17`) | Integer `3x` nearest-neighbor NES scaling (zero blur) |
| **Audio Codec** | `AAC-LC`, `48,000 Hz`, Stereo, `192 kbps` | Muxed from `48 kHz` float PCM mastering pipeline |
| **Integrated Loudness** | `-14.0 LUFS` (`+/- 0.2 LU`) | Two-pass `ffmpeg loudnorm` |
| **True Peak Ceiling** | `<= -1.3 dBTP` (target `-1.5 dBTP`) | Limiter + loudnorm true-peak control |
| **Subtitles / Captions** | Embedded `mov_text` soft stream + standalone `captions.srt` | **Never** burn verbatim transcript captions onto video frames |
| **Streaming Flag** | `-movflags +faststart` | Required for immediate web playback |

---

## 3. Complete Color Palette

### 3.1 Canvas, Surfaces & Chrome

| Role | RGB | Hex | Usage |
| --- | --- | --- | --- |
| **Master Background** | `(15, 18, 25)` | `#0F1219` | Full 1920x1080 canvas & safe footer margin |
| **Header & Panel Fill** | `(22, 26, 36)` | `#161A24` | Top bar (`y=0..84`), left & right rounded panel cards |
| **End-Screen Card Fill** | `(22, 27, 39)` | `#161B27` | Main rounded summary card on outro |
| **Mode Pill / Stat Row Fill** | `(30, 36, 50)` | `#1E2432` | Top-center mode pill (`#1E2536` on outro stat rows) |
| **Telemetry Track Fill** | `(35, 41, 56)` | `#232938` | Empty horizontal bar tracks (`#262C3C` on height bar) |
| **Header Hairline Rule** | `(42, 49, 66)` | `#2A3142` | 2px horizontal rule at `y=82..84` |
| **Panel Outline** | `(45, 53, 72)` | `#2D3548` | 2px outline on left & right panel cards |
| **Slot Outline** | `(55, 65, 85)` | `#374155` | 1px outline on telemetry tracks & legend swatches |
| **Empty Health Pip** | `(65, 30, 38)` | `#411E26` | Unfilled HP blocks in top-right Health gauge |

### 3.2 Typography Colors

| Role | RGB | Hex | Usage |
| --- | --- | --- | --- |
| **Primary Title** | `(245, 247, 250)` | `#F5F7FA` | Top-left episode title & outro headline (`#F8FAFC`) |
| **Panel Header** | `(226, 232, 240)` | `#E2E8F0` | `NES GAMEPLAY`, `WHAT THE AI ACTUALLY SEES (...)` |
| **Legend Labels** | `(215, 222, 234)` | `#D7DEEA` | 7 items under `WORLD GRID KEY` |
| **Telemetry Labels** | `(203, 213, 225)` | `#CBD5E1` | 10 body input labels & outro stat keys |
| **Secondary / Muted** | `(148, 163, 184)` | `#94A3B8` | Header subtitle, gauge titles, section kickers, outro footer |

### 3.3 Mode & Accent Colors

| Mode / Semantic Role | RGB | Hex | Applied To |
| --- | --- | --- | --- |
| **Procedural Gym Climb** | `(56, 189, 248)` | `#38BDF8` | Mode pill outline/text, Height gauge fill, outro border |
| **Procedural Gym Ambush Drill** | `(245, 158, 11)` | `#F59E0B` | Mode pill outline/text, Height/kill gauge fill |
| **Blind Exam #1 (Real Stage 1)** | `(52, 211, 153)` | `#34D399` | Mode pill outline/text, Height gauge fill, HP pips, outro values |
| **Blind Exam #2 (Real Stage 2)** | `(192, 132, 252)` | `#C084FC` | Mode pill outline/text, Height gauge fill |
| **Episode Goals / Warning** | `(251, 146, 60)` | `#FB923C` | Outro `"WHAT PIT IS WORKING ON..."` header, active `Side-Room Mode` bar |

### 3.4 AI World Grid (`18x16`) & Telemetry Colors

| Element | RGB | Hex | Notes |
| --- | --- | --- | --- |
| **Grid Canvas Background** | `(18, 18, 18)` | `#121212` | Empty air tiles |
| **Grid Cell Hairlines** | `(42, 48, 62)` | `#2A303E` | 1px grid lines every `36px` |
| **Pit (Always Centered)** | `(255, 255, 255)` | `#FFFFFF` | Drawn inside `PIT_ROW, PIT_COLUMN` tile |
| **Solid Block / Wall** | `(200, 90, 40)` | `#C85A28` | Layer 0 map tiles |
| **Thin Drop-Through Ledge** | `(240, 170, 200)` | `#F0AAC8` | Layer 1 map tiles |
| **Door / Room Portal** | `(70, 110, 230)` | `#466EE6` | Layer 2 map tiles |
| **Visited Breadcrumb Trail** | `(60, 200, 90)` | `#3CC85A` | Layer 3 map tiles |
| **Out-of-Bounds / Void** | `(55, 58, 70)` | `#373A46` | Layer 4 map tiles |
| **Goal / Target Marker** | `(250, 220, 60)` | `#FADC3C` | Layer 9 small center marker (when present) |
| **Hostile Enemy Radar Box** | `(245, 55, 55)` | `#F53737` | 2px hollow rectangle on grid (`#E62828` legend swatch) |
| **Heart Pickup Box** | `(40, 230, 80)` | `#28E650` | 2px hollow rectangle on grid (`#28DC28` legend swatch) |
| **Telemetry Positive Bar** | `(56, 189, 248)` | `#38BDF8` | Values `>= 0` extending right of `x=1736` |
| **Telemetry Negative Bar** | `(244, 114, 182)` | `#F472B6` | Values `< 0` extending left of `x=1736` |
| **Telemetry Center Zero Tick** | `(140, 150, 175)` | `#8C96AF` | 2px vertical tick at `x=1735..1737` |

---

## 4. Typography System

All on-screen text is rendered via Pillow using the macOS system typeface **`Avenir Next.ttc`** (`/System/Library/Fonts/Avenir Next.ttc`).

| Role | Size | TTC Face Index | Weight | Color | Example |
| --- | --- | --- | --- | --- | --- |
| **Episode Title** | `26 px` | `0` | Bold | `#F5F7FA` | `KID ICARUS AI  //  EPISODE 1` |
| **Episode Subtitle** | `15 px` | `2` | Demi Bold | `#94A3B8` | `0% REAL STAGES IN TRAINING  •  2.4 MB MODEL  •  MACBOOK PRO` |
| **Mode Pill / Section Kicker** | `17 px` | `0` | Bold | Mode Accent / `#94A3B8` | `BLIND EXAM #1  •  REAL STAGE 1 (0% EXPOSURE)` |
| **Panel Header** | `17 px` | `0` | Bold | `#E2E8F0` | `NES GAMEPLAY`, `WHAT THE AI ACTUALLY SEES  (18x16 GRID + ENEMY RADAR)` |
| **Grid Legend Item** | `15 px` | `2` | Demi Bold | `#D7DEEA` | `Pit (Always Centered)` |
| **Gauge & Telemetry Label** | `14 px` | `2` | Demi Bold | `#94A3B8` / `#CBD5E1` | `HEIGHT CLIMBED`, `HEALTH`, `Sub-Tile X` |
| **Outro Headline** | `44 px` | `0` | Bold | `#F8FAFC` | `Zero Real-Stage Practice. 100% Blind NES Evaluation.` |
| **Outro Row Key / Goal Line** | `24 px` | `2` | Demi Bold | `#CBD5E1` / `#F1F5F9` | `Blind Real Stage 1 (50-run exam)` |
| **Outro Stat Value** | `22 px` | `0` | Bold | `#34D399` | `1,682 px median  •  2,128 px p90  •  2,387 px max` |
| **Outro Footer** | `17 px` | `7` | Medium | `#94A3B8` | `Trained locally on a MacBook Pro  •  2.4 MB neural network  •  0% real stages in training` |

---

## 5. Exact Screen Geometry & Pixel Coordinates (`1920x1080`)

All gameplay layouts share a single vertical panel offset `PANEL_DY = 80` so the main viewports sit balanced in the center of the frame while reserving the bottom `170 px` cleanly for YouTube's built-in closed captions and playback scrubber.

### 5.1 Gameplay HUD Layout

| Element | Coordinates `(x0, y0) -> (x1, y1)` | Dimensions `(w x h)` | Styling & Dynamic Behavior |
| --- | --- | --- | --- |
| **Top Header Bar** | `(0, 0) -> (1920, 84)` | `1920 x 84` | Fill `#161A24`; 2px bottom divider `y=82..84` `#2A3142` |
| **Top-Left Title** | `(56, 16)` baseline | — | `26 px` Bold `#F5F7FA` |
| **Top-Left Subtitle** | `(56, 50)` baseline | — | `15 px` Demi `#94A3B8` |
| **Top-Center Mode Pill** | `(832, 22) -> (1415, 62)` | `583 x 40` | Radius `8 px`, 2px Mode Accent outline, text at `(848, 31)` |
| **Height Climbed Label** | `(1445, 16)` | — | `14 px` Demi `#94A3B8` |
| **Height Climbed Bar** | `(1445, 42) -> (1715, 58)` | `270 x 16` | Track `#262C3C`; dynamic fill in Mode Accent from left |
| **Health Label** | `(1745, 16)` | — | `14 px` Demi `#94A3B8` |
| **Health Gauge (7 pips)** | `x = 1745 + hp*18`, `y = 42..58` | `13 x 16` each (`5 px` gap) | Active `#34D399`, depleted `#411E26` (`hp in 0..6`) |
| **Left Panel Card** | `(48, 182) -> (784, 910)` | `736 x 728` | Radius `10 px`, fill `#161A24`, 2px outline `#2D3548` |
| **Left Panel Header** | `(62, 193)` | — | `NES GAMEPLAY` (`17 px` Bold `#E2E8F0`) |
| **NES Gameplay Viewport** | `(56, 228) -> (776, 900)` | `720 x 672` | Exact integer `3x` scale of `240x224` NES screen + red/white hitbox overlays |
| **Right Panel Card** | `(820, 182) -> (1872, 910)` | `1052 x 728` | Radius `10 px`, fill `#161A24`, 2px outline `#2D3548` |
| **Right Panel Header** | `(836, 193)` | — | `WHAT THE AI ACTUALLY SEES  (18x16 GRID + ENEMY RADAR)` |
| **18x16 AI World Grid** | `(836, 236) -> (1412, 884)` | `576 x 648` | `16` columns x `18` rows at `36 x 36 px` per tile (`TILE = 36`) |
| **World Grid Key Header** | `(1436, 228)` | — | `WORLD GRID KEY` (`17 px` Bold `#94A3B8`) |
| **World Grid Key Rows** | `y = 258 + i*29` (`i = 0..6`) | Swatch `18 x 18` at `x=1436..1454` | Radius `3 px`, label at `(1466, y - 1)` |
| **Telemetry Header** | `(1436, 480)` | — | `10 BODY TELEMETRY INPUTS` (`17 px` Bold `#94A3B8`) |
| **Telemetry Rows (`0..9`)** | `by = 512 + i*36` | Track `(1620, by+2) -> (1852, by+18)` (`232 x 16`) | Center zero at `mid_x = 1736`; bar spans `+/- 112 px` (`clip(val, -1, 1)`) |
| **YouTube Safe Footer** | `(0, 910) -> (1920, 1080)` | `1920 x 170` | Strictly empty `#0F1219` background for YouTube CC & scrubber |

### 5.2 Mode Pill Copy Standard

| Mode Key | Approved YouTube Copy | Accent Hex |
| --- | --- | --- |
| `gym_climb` | `PROCEDURAL GYM TRAINING` | `#38BDF8` |
| `gym_nose` | `PROCEDURAL GYM  •  AMBUSH ROOM DRILL` | `#F59E0B` |
| `stage1` | `BLIND EXAM #1  •  REAL STAGE 1 (0% EXPOSURE)` | `#34D399` |
| `stage2` | `BLIND EXAM #2  •  REAL STAGE 2 (0% EXPOSURE)` | `#C084FC` |

### 5.3 End-Screen Summary Card Layout (`outro_epN.npy`)

| Element | Coordinates | Styling |
| --- | --- | --- |
| **Outer Card** | `(120, 110) -> (1800, 970)` | Radius `18 px`, fill `#161B27`, 3px `#38BDF8` border |
| **Kicker** | `(180, 165)` | `17 px` Bold `#38BDF8` — e.g. `EPISODE 1 BASELINE  •  PURE GYM AI` |
| **Headline** | `(180, 205)` | `44 px` Bold `#F8FAFC` |
| **Stat Rows (`i = 0..3`)** | `(180, 315 + i*86) -> (1740, 383 + i*86)` | Radius `10 px`, fill `#1E2536`, outline `#374158`; key at `x=210`, value at `x=980` |
| **Next-Episode Header** | `(180, 700)` | `17 px` Bold `#FB923C` — `WHAT PIT IS WORKING ON FOR EPISODE N+1:` |
| **Goal Bullets (`1..2`)** | `(180, 738)` and `(180, 782)` | `24 px` Demi `#F1F5F9` |
| **Footer Line** | `(180, 880)` | `17 px` Medium `#94A3B8` — `Trained locally on a MacBook Pro  •  2.4 MB neural network  •  0% real stages in training` |

---

## 6. Strict Overlay & Copy Policy (`KEEP` vs. `DITCH`)

### KEEP (Required on Screen)
- Clean episode title & hardware/size subtitle (`KID ICARUS AI // EPISODE 1`, `0% REAL STAGES IN TRAINING • 2.4 MB MODEL • MACBOOK PRO`).
- Top-center mode pill distinguishing training levels from blind real-stage exams.
- Top-right live `HEIGHT CLIMBED` and `HEALTH` gauges.
- Clean panel headers: `NES GAMEPLAY` and `WHAT THE AI ACTUALLY SEES (18x16 GRID + ENEMY RADAR)`.
- **Red enemy hitbox boxes and white Pit hitbox box overlaid on the NES gameplay viewport** — viewers find these compelling because they visibly bridge the game screen and the AI radar. Introduce them briefly in narration (`"mirrored as boxes over the game so you can follow along"`).
- `WORLD GRID KEY` and live `10 BODY TELEMETRY INPUTS` bars.
- Clean end-screen summary card with viewer-friendly metrics and next-episode goals.

### DITCH (Strictly Forbidden on Screen)
- **No voice/prototype tags in titles:** Never show voice model names or `PROTOTYPE` labels.
- **No freeze-hold badges or warning borders:** Never draw `FREEZE HOLD • AI PLAY ANALYSIS` banners or glowing amber borders around viewports during timed pauses.
- **No burned-in narrator quotes or rotating bottom callout boxes:** Never render spoken narration text as graphic cards on screen. Rely on voice narration plus optional soft captions (`captions.srt` / `mov_text`).
- **No internal developer or emulator jargon:** Never display `FCEUMM`, `RAM`, checkpoint names (`050-v2_upper`), dataset split names (`test-1`), parameter counts (`525K params`), or generic `"Apple Silicon"` / `"on this Mac"` phrasing.

---

## 7. Official Voice, Script & Pacing Standards

See `docs/video/NARRATION_SPEC.md` for full ASD-STE100 DSP and verification-gate engineering specifications. The locked creative decisions for the series are:

### 7.1 Locked Series Voice & Anti-Artifact Rules
- **Primary Engine:** Local Apple Silicon MLX `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` via `mlx-audio` (`HF_HUB_OFFLINE=1` once cached; 100% local, zero API cost).
- **Voice Identity (`qwen_am_fenrir`):** Zero-shot clone of Kokoro's **`am_fenrir`** (warm, natural US English male) anchored to a clean `24 kHz` mono `am_fenrir` reference WAV + exact `ref_text`. This preserves Episode 1's narrator timbre across the entire series while replacing Kokoro's flat terminal intonation with expressive, context-aware prosody (especially proper names and exclamations like *"Congratulations, Pit!"* and *"Good luck, Pit!"*).
- **Whole-Episode Engine Consistency:** Voice **every** cue in an episode (or Short) through `qwen_am_fenrir` so there are zero timbre seams between cues. Never mix Kokoro and Qwen3 cues inside the same video.
- **Reference-Clip Isolation:** Always use a reference clip whose `ref_text` does not overlap the target cue (keep a second clean `am_fenrir` reference clip on hand for any cue that would overlap the primary reference).
- **Sampling & Take Selection:** Default to `temperature=0.75`. For hero lines or exclamations, audition `[0.60, 0.75, 0.85]` in `audition.html` and lock in the best natural take; retry up to 6 takes automatically if the 4-layer verification gate flags a stutter, pause, or transcription drift.
- **No PSOLA Pitch-Bend Rescue:** Never apply post-hoc PSOLA pitch shifting (`tools/video/prosody_edit.py`) to fix flat or vocal-fry takes; regenerate the line natively in Qwen3-TTS instead.
- **Zero AI-Giveaway Artifacts:** Never use lossy MP3 intermediates, never clip breaths with aggressive silence removal, never time-stretch speech (`atempo`) to fit gameplay, never leave raw harsh sibilance (`5.5–9.5 kHz`), and never drop to dead digital silence between cues.
- **Heteronym Control:** Qwen3-TTS takes clean normalized plain English (`spoken_text`, with numbers/acronyms spelled out such as `N E S` and `ninety-five percent` — do **not** pass Misaki `[word](/ipa/)` brackets to Qwen3). Enforce every heteronym acoustically via the `Wav2Vec2-Phoneme` (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`) IPA gate, regenerating any take that misses the target phoneme.
- **Legacy Engine (Reference Anchor Only):** `mlx-community/Kokoro-82M-bf16` (`am_fenrir`, `lang_code="a"`) remains supported only for legacy Episode 1 reproduction and generating clean `am_fenrir` reference clips. Re-voicing Episode 1 writes a drop-in `runs/qwen_am_fenrir/cues_verified.json` that feeds directly into `timeline_sync.py`, `render_episode.py`, and `finalize_speaker.py`.
- **Audio Mastering:** Process every cue through `tools/video/mastering.py` (`48 kHz` PCM, `-58 dBFS` breath-preserving trim `90/135/50 ms`, split-band dynamic de-esser `5.5–9.5 kHz`, Spotify `pedalboard` `80 Hz` HPF / `+1.5 dB @ 155 Hz` / `-2.0 dB @ 3.45 kHz` / `2:1` comp / `-1.5 dBTP` limiter, `-56 dBFS` room tone, `-10 to -12 dB` word-aligned game ducking, and two-pass `-14.0 LUFS` / `-1.5 dBTP` `loudnorm`).

### 7.2 Script Copywriting & Delivery Preferences
- **Narrator persona & audience tone:** Follow `docs/video/NARRATION_SPEC.md` Section 3.1 (calm engineer/coach rooting for Pit, warm and understated, zero hype/clickbait, dry understatement on failures, plain visual language, silent during key audio payoffs/montages).
- **Hardware wording:** Always say **"on a MacBook Pro"** (never `"on this Mac"` or `"Apple Silicon"`).
- **Subject naming:** Refer to the RL agent consistently as **"Pit"** / **"he"** throughout narration.
- **Sentence breaks inside one cue:** Whenever two sentences in the same cue need a clear terminal pitch drop and fresh sentence onset (for example, `"Watch this jump off the left edge.\nHe already gets..."`), place an explicit `\n` in `tagged_text`. The synthesis engine generates each line independently and inserts a clean **`240 ms`** inter-sentence pause.
- **Prosody punctuation rules:**
  - Add a subtle ellipsis before reactive interjections so they land naturally (e.g., `"Up in the high tower now, and... oof,"`).
  - Place a comma before adverbial timing phrases like `"right as he pushes"` (`"his very last bar of health, right as he pushes"`) so TTS never pauses between `"right"` and `"as"` (preserving `"right"` = *just as*, not the direction *right*).
- **Inter-cue breathing room:** Maintain at least **`1.15 s`** of breathing room before major gameplay callouts (e.g., between `"live enemy radar."` and `"Watch this jump"`), `>= 0.65 s` between standard Stage 1 cues, and `>= 0.45 s` between intro cues.

### 7.3 Freeze-Hold Editing Policy
- **Video adapts to natural speech—never speed up or squeeze speech to fit video.**
- **Never freeze Pit mid-jump or mid-combat.**
- When opening narration for a new stage requires extra time before a downstream anchor event, place the **exact minimal hold** on the **very first motionless standing frame of that stage (`raw_s = 0.05 s`)** while Pit stands outside the starting door.
- Only permit in-stage holds on clean grounded/transition frames (such as `0.25 s` after entering a side room) with zero visual freeze badges or border changes.

### 7.4 Mandatory Review Gate Before Final Delivery
1. Run the 4-layer automated gate (`Wav2Vec2-Phoneme` IPA, `mlx-whisper` word alignment, `20 ms` RMS fluency/stutter scan, `-45 dBFS` edge check).
2. **Multimodal audio listen-back:** Listen directly to every newly synthesized cue WAV (or stitched `cues_reel_16k.wav`) via multimodal audio review to catch subtle inflection, pacing, or phrasing issues that automated metrics miss.
3. **Visual frame check:** Extract and inspect key frames (opening hold, gameplay action, side-room/special state, and end screen) and verify `-14.0 LUFS` / `<= -1.3 dBTP` before handing off the master.

---

## 8. Reproducible Production Pipeline

All production code lives in `tools/video/` inside the repository; all rendered `.mp4`/`.wav` outputs and caches are written outside git to `../videos/voice_engine/` (override with `KID_ICARUS_VIDEO_WORK_DIR`).

| File | Responsibility |
| --- | --- |
| `docs/video/episodes/ep01-pure-gym/script.yaml` | Episode cues (`display_text`, `tagged_text`, anchor words, segment timings) |
| `tools/video/lexicon.yaml` | Heteronym & *Kid Icarus* pronunciation dictionary + IPA targets |
| `tools/video/text_prep.py` | `spacy` POS heteronym blocker, `num2words`, lexicon normalizer (preserves `\n`) |
| `tools/video/mastering.py` | Breath-safe trim, split-band de-esser, `pedalboard` chain, `-56 dBFS` room tone |
| `tools/video/synthesize_and_verify.py` | 4-layer verification gate (`VerificationGate`), SHA-256 cache, `audition.html`, and legacy `Kokoro-82M-bf16` (`am_fenrir`) reference synthesis |
| `tools/video/render_ep2.py` | Episode 2 multi-grid clear sync, 24-death wall, 864-run mosaic, isolated NES SFX synthesis, and `-14 LUFS` mux (defaults to `qwen_am_fenrir`) |
| `tools/video/timeline_sync.py` | Word-aligned anchor solver, opening-frame hold solver, `timeline.json`, `captions.srt` |
| `tools/video/finalize_speaker.py` | Clean `1920x1080` Pillow HUD/outro renderer + audio stem mix + `-14 LUFS` MP4 mux |
| `tools/video/render_episode.py` | Deterministic `1.0x` NES replay renderer (`seg1`, `seg2`, `seg3` in isolated subprocesses) |
| `tools/video/render_short.py` | Native `1080x1920` (`9:16`) YouTube Shorts timeline, kinetic captions, HUD renderer, and `-14 LUFS` mux |

### Build Command Sequence (Run from `repo/`)

> **Voice run ID:** New episodes and Episode 1 re-voices use `qwen_am_fenrir` (synthesized with `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` cloning `am_fenrir`, verified via `VerificationGate`, and written to `runs/qwen_am_fenrir/cues_verified.json`). Pass `kokoro_v2` only when reproducing legacy Episode 1 Kokoro audio.

```bash
# 1. Synthesize & 4-layer verify cues into runs/qwen_am_fenrir/cues_verified.json
#    (Qwen3-TTS-12Hz-1.7B-Base-8bit zero-shot cloning am_fenrir via mlx-audio,
#     verified with tools/video/synthesize_and_verify.py VerificationGate;
#     or legacy Kokoro reference generation via: synthesize_and_verify.py kokoro_v2)

# 2. Compute anchor-locked timeline & captions.srt, and render clean HUD/outro cards
python3 tools/video/timeline_sync.py qwen_am_fenrir
~/.local/bin/uv run --python 3.12 --with pillow --with numpy --with pedalboard --with soundfile --with scipy \
  python3 tools/video/finalize_speaker.py cards qwen_am_fenrir

# 3. Render deterministic 1080p60 segments (separate processes due to single emulator limit)
venv/bin/python tools/video/render_episode.py qwen_am_fenrir seg1
venv/bin/python tools/video/render_episode.py qwen_am_fenrir seg2
venv/bin/python tools/video/render_episode.py qwen_am_fenrir seg3

# 4. Mix stems, 2-pass -14.0 LUFS loudnorm, and mux final MP4 with soft mov_text captions
~/.local/bin/uv run --python 3.12 --with pillow --with numpy --with pedalboard --with soundfile --with scipy \
  python3 tools/video/finalize_speaker.py mux qwen_am_fenrir
```

---

## 9. Repository Publishing & Video Link Placement

Once an episode is published on YouTube, record and link it consistently across these four repository locations:

1. **Per-Episode Archive (`docs/video/episodes/epNN-<slug>/`):**
   - Required files: `README.md`, `script.yaml`, `captions.srt`, and `youtube-metadata.md`.
   - Every episode `README.md` must include:
     - Direct YouTube link + clickable hero screenshot linking to the YouTube URL.
     - Plain-language overview of what the episode demonstrates (with chapter timestamps).
     - Summary of recent training/engineering progress captured in the featured checkpoint.
     - Key screenshots from the rendered episode.
     - A short **Files in This Directory** table describing each file in the episode folder.
2. **Series Index (`docs/video/README.md`):**
   - Append a new row to the **Episodes** table linking the milestone/checkpoint, YouTube watch URL, and episode archive `README.md`.
3. **Repository Front Page (`README.md`):**
   - Update the `- **Latest YouTube video:**` bullet under `## Current Status` to point to the newest YouTube episode and its `docs/video/episodes/epNN-<slug>/README.md`.
4. **Milestone Log (`MILESTONES.md`):**
   - Fill in the `YouTube` column of the **Summary Table** and the `- **YouTube:**` line in the corresponding milestone section.

### YouTube Metadata File Format (`youtube-metadata.md` & `short-metadata.md`)
Store every episode's and Short's upload copy in a uniform, copy-paste-ready Markdown template:
- H1 header (`# YouTube Upload Metadata — Episode N` or `# YouTube Shorts Upload Metadata — Episode N Short`).
- Single chosen title line (`## Title: <Exact YouTube Title>`).
- `## Description` containing a single fenced `text` code block formatted strictly in YouTube plain text (`*bold*`, `_italics_`, bare `https://...` URLs including `https://github.com/wblakecaldwell/kid-icarus-trainer`, timestamps at the very start of each line with no leading `- ` so automatic YouTube Chapters work, and `#Hashtags` inside the code fence).
- `## Pinned Comment` containing a single fenced `text` code block ready to paste directly after publishing.
- Upload `captions.srt` in YouTube Studio (**Subtitles -> Upload file -> With timing**) so viewers receive punctuation-accurate captions instead of auto-captions.
- Keep rendered `.mp4` and `.wav` files out of git; optionally attach the finished `.mp4` and `captions.srt` to a matching GitHub Release tag (e.g., `ep01-pure-gym`).

---

## 10. YouTube Shorts Specification (`1080x1920` Vertical Companion Format)

Every main episode may ship a companion vertical **YouTube Short** (`35` to `55` seconds, strictly `< 60 s`) linking directly to the full episode via YouTube Studio's native **Related video** link. Shorts must be **natively re-rendered at `1080x1920`** from the exact deterministic `1.0x` NES replays — never cropped or zoomed from the `16:9` master.

### 10.1 Visual Reference Frames (`1080x1920`)

| Short State | Reference Frame |
| --- | --- |
| **Blind Stage 1 • Side-Room Door Trap** (Glowing `#FB923C` Side-Room Mode badge + kinetic captions) | ![Short Stage 1 Side Room](references/08_short_stage1_sideroom.png) |
| **Blind Stage 2 Tease + Related Video CTA** (Violet mode pill + `WATCH FULL EPISODE 1` card + bottom-left vector arrow pill) | ![Short Stage 2 CTA](references/09_short_stage2_cta.png) |

### 10.2 Story Arc & Pacing Standard
- **Target length:** `35` to `55 s` (`< 60 s` hard cap).
- **Zero-delay hook (`0:00–0:07`):** Open immediately on live `1.0x` gameplay with the Pure-Gym twist; never start with greetings or logos.
- **Proof + visual reveal (`0:07–0:15`):** Show a fast procedural drill (e.g., ambush room clear) while introducing the `18x16` block grid and `live[adj]` enemy radar.
- **Anchor-synced real-stage highlights (`0:15–0:35`):** Feature 1 to 2 signature blind moments (such as a screen-wrap jump and a door-trap escape) locked to exact gameplay frames; keep any grounded hold brief (`<= 3.0 s`).
- **Non-spoiler cliffhanger (`0:35–0:42`):** Escalate to a high-stakes moment (e.g., `1 HP` above `2,000 px`) and cut cleanly *before* the episode's outcome so the viewer has a genuine reason to click through.
- **Tease + Related Video CTA (`final 6–9 s`):** Cut to a brief unseen-stage tease and direct the viewer to tap the linked full episode below.

### 10.3 Container, Encoding & Loudness Rules
- **Resolution & Frame Rate:** `1080 x 1920` (`9:16`, `yuv420p`), native NES `60.0998 fps` (`937978/15607`), `H.264` (`libx264`, `-preset fast`, `-crf 17`), `-movflags +faststart`.
- **Audio & True-Peak Headroom:** Same `Qwen3-TTS-12Hz-1.7B-Base-8bit` (`qwen_am_fenrir` clone of `am_fenrir`) voice, 4-layer gate, multimodal listen-back, `-56 dBFS` room tone, and `-11.5 dB` word-aligned ducking as long-form episodes. Run two-pass `loudnorm` with `target_i=-14.0` and `target_tp=-2.4` before `AAC-LC 192 kbps` encoding so the final MP4 stays strictly `<= -1.3 dBTP` after AAC inter-sample overshoot.
- **Full Tail Muxing:** Map `0:v:0`, `1:a:0`, and `2:s:0` (`mov_text`) **without** `-shortest` so a slightly earlier final caption does not clip the `0.55–0.85 s` audio/video fade-out tail.

### 10.4 Exact `1080x1920` Geometry & YouTube Shorts UI Safe Zones

| Element | Coordinates `(x0, y0) -> (x1, y1)` | Dimensions `(w x h)` | Styling & Safe-Zone Behavior |
| --- | --- | --- | --- |
| **Top Shorts Safe Margin** | `(0, 0) -> (1080, 136)` | `1080 x 136` | Empty `#0F1219` — clears mobile status bar & Shorts top header |
| **Compact Header Card** | `(56, 136) -> (1024, 244)` | `968 x 108` | Radius `14 px`, `#161A24`, `KID ICARUS AI • 0% REAL GAME`, mode pill (`x=636..1004`), live `HEIGHT`/`KILLS` bar + readout, and 7 HP pips (active `#34D399`; switches to crimson `#F43F5E` at `1 HP`) |
| **NES Gameplay Card** | `(168, 256) -> (912, 966)` | `744 x 710` | Centered integer `3x` NES viewport (`720 x 672` at `180, 286`) with red/white hitbox boxes; clears right-side Shorts buttons (`x >= 930` below `y = 950`) |
| **Kinetic Captions Band** | `(56, 976) -> (920, 1094)` | `864 x 118` | Dedicated center bridge strictly `x <= 920`; word-highlighted `Avenir Next` Bold `42 px` (see Section 10.5) |
| **AI Vision Card** | `(56, 1104) -> (912, 1598)` | `856 x 494` | Strictly `x <= 912` and `y <= 1598` (100% clear of right action buttons & bottom Shorts chrome) |
| **18x16 AI World Grid** | `(76, 1146) -> (460, 1578)` | `384 x 432` | `16 x 18` tiles at `TILE = 24 px`, identical color encoding to `16:9` episodes |
| **World Grid Key** | `(482, 1146) -> (892, 1370)` | `410 x 224` | 7 compact legend rows (`16 x 16` swatches, `28 px` row spacing) |
| **Live Radar Mode Card** | `(482, 1384) -> (892, 1462)` | `410 x 78` | Default `#1C2230` (`CLIMB RADAR • ACTIVE`); flips to `#402210` fill + `#FB923C` border (`SIDE-ROOM MODE • ACTIVE`) whenever `numbers[9] > 0.5` |
| **Info / CTA Card** | `(482, 1474) -> (892, 1580)` | `410 x 106` | Shows `2.4 MB NEURAL NETWORK` summary during gameplay; swaps to `#38BDF8`-bordered `WATCH FULL EPISODE 1` card on the final CTA cue |
| **Related Video Pointer Pill** | `(56, 1612) -> (476, 1668)` | `420 x 56` | Appears only during the final CTA sentence with a gentle `+/- 4 px` vertical bob, pointing directly above YouTube's native Related Video pill |
| **Bottom Shorts Safe Margin** | `(0, 1602) -> (1080, 1920)` | `1080 x 318` | Reserved for `@ai-blake` handle, Short title, and clickable Related Video link pill (pointer pill sits at top edge `y = 1612..1668` during CTA only) |

### 10.5 Burned-In Kinetic Captions Policy (Shorts Exception)
- Unlike `16:9` long-form episodes (Section 6), vertical Shorts **include burned-in word-highlighted kinetic captions** in the dedicated center bridge (`y = 976..1094`) so muted mobile viewers retain full context, while still embedding soft `captions.srt` (`mov_text`).
- Group `display_text` into `3` to `4` word chunks (breaking naturally on clause punctuation), map each word to exact `mlx-whisper` timestamps, draw a `#161A24` rounded pill behind the chunk, and highlight the active spoken word inside a mode-accent pill (`#38BDF8`, `#F59E0B`, `#34D399`, `#C084FC`) with `#0F1219` text.
- Pre-render all kinetic caption strips, HUD cards, and live numeric glyphs via `uv --with pillow` into `.npy`/`.npz` caches so the `repo/venv` emulator render passes stay pure `numpy` with zero Pillow dependency.
- **Vector icons only:** Draw downward CTA arrows using Pillow geometry (`rectangle` + `polygon`); never rely on Unicode arrow glyphs (`↓`), which render as missing-glyph boxes in `Avenir Next.ttc`.

### 10.6 Reproducible Shorts Build Sequence & Archive
Store each episode's Short archive alongside the episode in `docs/video/episodes/epNN-<slug>/` (`short_script.yaml`, `short_captions.srt`, `short-metadata.md`) and write rendered MP4/audio artifacts outside git under `../videos/short-NN-<slug>/`.

```bash
# 1. Synthesize & 4-layer verify Short cues into runs/qwen_am_fenrir/cues_verified.json
#    (Qwen3-TTS-12Hz-1.7B-Base-8bit cloning am_fenrir, verified via VerificationGate)

# 2. Compute anchor-locked Short timeline, captions.srt, and pre-rendered HUD + kinetic caption strips
~/.local/bin/uv run --python 3.12 --with pillow --with numpy python3 tools/video/render_short.py timeline qwen_am_fenrir
~/.local/bin/uv run --python 3.12 --with pillow --with numpy python3 tools/video/render_short.py cards qwen_am_fenrir

# 3. Render deterministic 1080x1920 segments (isolated processes for FCEUmm)
venv/bin/python tools/video/render_short.py seg1 qwen_am_fenrir
venv/bin/python tools/video/render_short.py seg2 qwen_am_fenrir
venv/bin/python tools/video/render_short.py seg3 qwen_am_fenrir

# 4. Mix stems, two-pass -14.0 LUFS / -2.4 dBTP loudnorm, and mux final Short MP4
~/.local/bin/uv run --python 3.12 --with pillow --with numpy --with pedalboard --with soundfile --with scipy \
  python3 tools/video/render_short.py mux qwen_am_fenrir
```
- After uploading in YouTube Studio, link the full episode under **Details -> Related video** so the clickable link pill appears directly beneath the bottom-left CTA pointer.

