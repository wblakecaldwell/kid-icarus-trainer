# Kid Icarus AI — Official YouTube Video Production Specification

This document lives in `docs/video/` alongside `NARRATION_SPEC.md` and reference frames in `docs/video/references/`. It defines the visual aesthetic, layout geometry, color palette, typography, overlay rules, locked Qwen3-TTS (`am_fenrir` clone) voice standards, pacing, freeze-hold editing, and YouTube publishing standards for the *Kid Icarus AI* YouTube series.

### Requirement Levels (RFC 2119 / RFC 8174) & Style

The key words **`MUST`**, **`MUST NOT`**, **`REQUIRED`**, **`SHOULD`**, **`SHOULD NOT`**, and **`MAY`** in this document are to be interpreted as described in [BCP 14](https://www.rfc-editor.org/info/bcp14) ([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119), [RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all capitals, as shown here. Specifications **SHOULD** use concise, active, STE-style technical prose.

> **Guiding Principle:** Every visual and spoken choice **MUST** serve **YouTube viewers** — never an internal developer dashboard. Internal experiment identifiers, model names, emulator names, and debug badges **MUST NOT** appear in any rendered episode.

---

## 1. Visual Reference Gallery

Canonical split-screen HUD reference frames are captured from Episode 1 (`1920x1080`, `60.1 fps`) and stored in `docs/video/references/`. Alternate story-driven layouts (such as Episode 2's `4x2` synchronized clear grid and `864`-run death mosaic) **MAY** be used when the episode narrative calls for them, and **SHOULD** archive their reference stills inside `docs/video/episodes/epNN-<slug>/screenshots/`.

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

| Parameter | Required Value | Level / Notes |
| --- | --- | --- |
| **Resolution** | `1920 x 1080` (`16:9`) | **MUST** be Full HD progressive (`yuv420p`) |
| **Frame Rate** | Native NES `60.0998 fps` (`937978/15607`) | Active gameplay **MUST** run at `1.0x` real emulator speed |
| **Video Codec** | `H.264` (`libx264`, `-preset fast`, `-crf 17`) | Split-screen NES scaling **SHOULD** use integer `3x` nearest-neighbor (zero blur) |
| **Audio Codec** | `AAC-LC`, `48,000 Hz`, Stereo, `192 kbps` | **MUST** be muxed from `48 kHz` float/24-bit PCM master |
| **Integrated Loudness** | `-14.0 LUFS` (`+/- 0.2 LU`) | **MUST** pass two-pass `loudnorm` or verified linear loudness leveling |
| **True Peak Ceiling** | `<= -1.3 dBTP` (target `-1.5` to `-1.8 dBTP`) | **MUST** stay strictly below `-1.3 dBTP` in the final MP4 |
| **Subtitles / Captions** | Standalone `captions.srt` (+ optional `mov_text` stream) | Long-form (`16:9`) frames **MUST NOT** burn in verbatim transcript captions |
| **Streaming Flag** | `-movflags +faststart` | **MUST** be enabled for immediate web playback |

---

## 3. Complete Color Palette

Split-screen HUD episodes **SHOULD** follow these exact palette values.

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
| **Episode Goals / Warning** | `(251, 146, 60)` | `#FB923C` | Outro goals header, active `Side-Room Mode` bar, failure counter |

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

All on-screen text **SHOULD** render via Pillow using macOS **`Avenir Next.ttc`** (`/System/Library/Fonts/Avenir Next.ttc`).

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

Split-screen HUD layouts **SHOULD** apply vertical offset `PANEL_DY = 80` so viewports stay centered while leaving the bottom `170 px` clear for YouTube captions and the playback scrubber.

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
| **YouTube Safe Footer** | `(0, 910) -> (1920, 1080)` | `1920 x 170` | Empty `#0F1219` background for YouTube CC & scrubber |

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

### KEEP (`SHOULD` appear on split-screen HUD episodes)
- Clean episode title & hardware/size subtitle (`KID ICARUS AI // EPISODE 1`, `0% REAL STAGES IN TRAINING • 2.4 MB MODEL • MACBOOK PRO`).
- Top-center mode pill distinguishing training levels from blind real-stage exams.
- Top-right live `HEIGHT CLIMBED` and `HEALTH` gauges.
- Clean panel headers: `NES GAMEPLAY` and `WHAT THE AI ACTUALLY SEES (18x16 GRID + ENEMY RADAR)`.
- **Red enemy hitbox boxes and white Pit hitbox box overlaid on the NES viewport** to bridge the game screen and the AI radar (introduce briefly in narration when first shown).
- `WORLD GRID KEY` and live `10 BODY TELEMETRY INPUTS` bars.
- Clean end-screen summary card with viewer-friendly metrics and next-episode goals.

### DITCH (`MUST NOT` appear on screen)
- **Voice or prototype tags:** Titles **MUST NOT** display voice model names or `PROTOTYPE` labels.
- **Freeze-hold badges or warning borders:** Renders **MUST NOT** draw `FREEZE HOLD • AI PLAY ANALYSIS` banners or glowing amber borders during timed pauses.
- **Burned-in narrator quotes:** Long-form (`16:9`) renders **MUST NOT** draw spoken narration quotes as graphic cards on screen; rely on voice plus soft captions (`captions.srt`).
- **Internal developer or emulator jargon:** Frames **MUST NOT** display `FCEUMM`, `RAM`, checkpoint names (`050-v2_upper`), dataset split names (`test-1`), parameter counts (`525K params`), or `"Apple Silicon"` / `"on this Mac"` phrasing.

---

## 7. Official Voice, Script & Pacing Standards

See `docs/video/NARRATION_SPEC.md` for full DSP, verification-gate, and persona specifications.

### 7.1 Locked Series Voice & Anti-Artifact Rules
- **Primary Engine (`MUST`):** Use local Apple Silicon MLX `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` via `mlx-audio` (`HF_HUB_OFFLINE=1` when cached; 100% local, zero API cost).
- **Voice Identity (`MUST`):** Zero-shot clone Kokoro's **`am_fenrir`** (warm US English male) from a clean `24 kHz` mono `am_fenrir` reference WAV + exact `ref_text` under run ID `qwen_am_fenrir`.
- **Whole-Episode Engine Consistency (`MUST`):** Voice every cue in an episode or Short through `qwen_am_fenrir`. Renders **MUST NOT** mix Kokoro and Qwen3 cues inside one video.
- **Reference-Clip Isolation (`MUST`):** Every synthesis pass **MUST** use a reference clip whose `ref_text` does not overlap the target cue (maintain a secondary clean `am_fenrir` reference clip for overlapping cues).
- **Sampling & Take Selection (`SHOULD` / `MAY`):** Default to `temperature = 0.75` (`SHOULD`). For hero exclamations or emphatic lines, operators **MAY** sweep `[0.60, 0.75, 0.85]` in `audition.html`, and automated synthesis **MAY** retry up to 6 takes on verification failure.
- **No PSOLA Pitch-Bend Rescue (`MUST NOT`):** Operators **MUST NOT** use post-hoc PSOLA pitch shifting (`tools/video/prosody_edit.py`) to fix flat takes; regenerate natively in Qwen3-TTS instead.
- **Zero AI-Giveaway Artifacts (`MUST NOT`):** The pipeline **MUST NOT** use lossy MP3 intermediates, aggressive breath-clipping silence removal, speech time-stretching (`atempo`), raw harsh sibilance (`5.5–9.5 kHz`), or dead digital silence between cues.
- **Heteronym Control (`MUST`):** Feed clean normalized plain English (`spoken_text` with digits/acronyms expanded; **MUST NOT** pass Misaki `[word](/ipa/)` brackets to Qwen3) and enforce every heteronym acoustically via `Wav2Vec2-Phoneme` (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`).
- **Legacy Reference Engine (`MAY`):** `mlx-community/Kokoro-82M-bf16` (`am_fenrir`, `lang_code="a"`) **MAY** be used only to reproduce legacy Episode 1 audio or generate canonical `am_fenrir` reference clips. Re-voicing Episode 1 writes a drop-in `runs/qwen_am_fenrir/cues_verified.json` into the existing pipeline.
- **Audio Mastering (`MUST` / `SHOULD`):** Every cue **MUST** pass through `tools/video/mastering.py` (`48 kHz` PCM, breath-safe `-58 dBFS` trim `90/135/50 ms`, split-band de-esser `5.5–9.5 kHz`, `pedalboard` `80 Hz` HPF / `+1.5 dB @ 155 Hz` / `-2.0 dB @ 3.45 kHz` / `2:1` comp / `-1.5 dBTP` limiter, `-56 dBFS` room tone, `-10 to -12 dB` word-aligned game ducking, and `-14.0 LUFS` / `<= -1.3 dBTP` final leveling).

### 7.2 Script Copywriting & Delivery Preferences
- **Narrator persona (`SHOULD`):** Follow `docs/video/NARRATION_SPEC.md` Section 3.1 (calm engineer/coach rooting for Pit, warm and understated, zero hype/clickbait, dry understatement on failures, plain visual language, silent during key audio payoffs/montages).
- **Hardware wording (`SHOULD`):** Say **"on a MacBook Pro"** (never `"on this Mac"` or `"Apple Silicon"`).
- **Subject naming (`MUST`):** Refer to the RL agent consistently as **"Pit"** / **"he"** throughout narration.
- **Sentence breaks inside one cue (`SHOULD`):** Place an explicit `\n` in `tagged_text` when two sentences need a clear terminal pitch drop and fresh onset (default `240 ms` inter-sentence pause, or a longer beat when paced for a title card).
- **Prosody punctuation (`SHOULD`):**
  - Use a subtle ellipsis before reactive interjections (e.g., `"Up in the high tower now, and... oof,"`).
  - Place a comma before adverbial timing phrases (`"his very last bar of health, right as he pushes"`) so TTS keeps `"right as"` together.
- **Inter-cue breathing room (`SHOULD`):** Maintain `>= 1.15 s` before major gameplay callouts, `>= 0.65 s` between standard Stage 1 cues, and `>= 0.45 s` between intro cues.

### 7.3 Freeze-Hold Editing Policy
- Video timing **MUST** adapt to natural speech; speech **MUST NOT** be sped up or squeezed to fit video.
- Renders **MUST NOT** freeze Pit mid-jump or mid-combat.
- Opening-stage holds **SHOULD** sit on the first motionless standing frame (`raw_s = 0.05 s`) outside the starting door.
- In-stage holds **MAY** be placed only on clean grounded/transition frames (such as `0.25 s` after entering a side room) and **MUST NOT** show freeze badges or border changes.

### 7.4 Mandatory Review Gate Before Final Delivery
1. Every cue **MUST** pass the 4-layer automated gate (`Wav2Vec2-Phoneme` IPA, `mlx-whisper` word alignment, `20 ms` RMS fluency/stutter scan, `-45 dBFS` edge check).
2. The operator **MUST** perform **multimodal audio listen-back** on every newly synthesized cue WAV (or stitched `cues_reel_16k.wav`) to catch subtle inflection or pacing flaws.
3. The operator **MUST** inspect key rendered frames and verify `-14.0 LUFS` (`+/- 0.2 LU`) and `<= -1.3 dBTP` via `ffmpeg`/`ffprobe` before delivery.

---

## 8. Reproducible Production Pipeline

All production code **MUST** live in `tools/video/` inside the repository; all rendered `.mp4`/`.wav` outputs and caches **MUST** stay outside git under `../videos/` (override work dir with `KID_ICARUS_VIDEO_WORK_DIR`).

| File | Responsibility |
| --- | --- |
| `docs/video/episodes/epNN-<slug>/script.yaml` | Episode cues (`display_text`, `tagged_text`, anchor words, segment timings) |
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

> **Voice run ID:** New episodes and re-voiced masters **MUST** use `qwen_am_fenrir` (`runs/qwen_am_fenrir/cues_verified.json`). Operators **MAY** pass `kokoro_v2` only when reproducing legacy Episode 1 audio.

```bash
# 1. Synthesize & 4-layer verify cues into runs/qwen_am_fenrir/cues_verified.json
#    (Qwen3-TTS-12Hz-1.7B-Base-8bit zero-shot cloning am_fenrir via mlx-audio,
#     verified with tools/video/synthesize_and_verify.py VerificationGate;
#     legacy Kokoro reference generation: synthesize_and_verify.py kokoro_v2)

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

Once an episode is published on YouTube, operators **MUST** record and link it across these four repository locations:

1. **Per-Episode Archive (`docs/video/episodes/epNN-<slug>/`):**
   - **REQUIRED** files: `README.md`, `script.yaml`, `captions.srt`, and `youtube-metadata.md` (plus `screenshots/` when episode-specific stills are archived).
   - Every episode `README.md` **MUST** include:
     - Direct YouTube link + clickable hero screenshot linking to the YouTube URL.
     - Plain-language overview of what the episode shows (with chapter timestamps).
     - Summary of recent training/engineering progress captured in the featured checkpoints.
     - Key screenshots extracted cleanly from the rendered episode.
     - A **Files in This Directory** table.
2. **Series Index (`docs/video/README.md`):**
   - Append a row to the **Episodes** table linking the milestone/checkpoint, YouTube URL, and episode `README.md` (**MUST**).
3. **Repository Front Page (`README.md`):**
   - Update `- **Latest YouTube video:**` under `## Current Status` to point to the newest YouTube episode and its episode `README.md` (**MUST**).
4. **Milestone Log (`MILESTONES.md`):**
   - Update the `YouTube` column of the **Summary Table** and the `- **YouTube:**` line in the matching milestone section (**MUST**).

### YouTube Metadata File Format (`youtube-metadata.md` & `short-metadata.md`)
Upload copy **SHOULD** follow this uniform copy-paste template:
- H1 header (`# YouTube Upload Metadata — Episode N` or `# YouTube Shorts Upload Metadata — Episode N Short`).
- Single title line (`## Title: <Exact YouTube Title>`).
- `## Description` containing one fenced `text` block in YouTube plain text (`*bold*`, `_italics_`, bare `https://...` URLs including `https://github.com/wblakecaldwell/kid-icarus-trainer`, timestamps at line start with no leading `- ` for automatic YouTube Chapters, and `#Hashtags` inside the fence).
- `## Pinned Comment` containing one fenced `text` block ready to paste after publishing.
- Operators **SHOULD** upload `captions.srt` in YouTube Studio (**Subtitles -> Upload file -> With timing**) so viewers get verified punctuation and spelling instead of auto-captions.
- Rendered `.mp4` and `.wav` files **MUST NOT** be committed to git; operators **MAY** attach finished `.mp4` and `captions.srt` assets to a GitHub Release tag (e.g., `ep02-eight-blind-clears`).

---

## 10. YouTube Shorts Specification (`1080x1920` Vertical Companion Format)

Any main episode **MAY** ship a companion vertical **YouTube Short** (`35` to `55 s` target, **MUST** stay `< 60 s`) linking to the full episode via YouTube Studio's native **Related video** link. Shorts **MUST** be natively re-rendered at `1080x1920` from deterministic `1.0x` NES replays and **MUST NOT** be cropped or zoomed from a `16:9` master.

### 10.1 Visual Reference Frames (`1080x1920`)

| Short State | Reference Frame |
| --- | --- |
| **Blind Stage 1 • Side-Room Door Trap** (Glowing `#FB923C` Side-Room Mode badge + kinetic captions) | ![Short Stage 1 Side Room](references/08_short_stage1_sideroom.png) |
| **Blind Stage 2 Tease + Related Video CTA** (Violet mode pill + `WATCH FULL EPISODE 1` card + bottom-left vector arrow pill) | ![Short Stage 2 CTA](references/09_short_stage2_cta.png) |

### 10.2 Story Arc & Pacing Standard
- **Length:** Target `35` to `55 s` (`SHOULD`); hard cap `< 60 s` (`MUST`).
- **Zero-delay hook (`0:00–0:07`):** Open immediately on live `1.0x` gameplay with the Pure-Gym rule (`SHOULD`); **MUST NOT** open with greetings or logos.
- **Proof + visual reveal (`0:07–0:15`):** Show a fast procedural drill while introducing the `18x16` block grid and `live[adj]` enemy radar (`SHOULD`).
- **Anchor-synced real-stage highlights (`0:15–0:35`):** Feature 1 to 2 signature blind moments locked to exact frames; grounded holds **SHOULD** stay `<= 3.0 s`.
- **Non-spoiler cliffhanger (`0:35–0:42`):** Escalate to a high-stakes moment and cut before the outcome (`SHOULD`).
- **Tease + Related Video CTA (`final 6–9 s`):** Cut to an unseen-stage tease and direct viewers to the linked full episode below (`SHOULD`).

### 10.3 Container, Encoding & Loudness Rules
- **Resolution & Frame Rate (`MUST`):** `1080 x 1920` (`9:16`, `yuv420p`), native NES `60.0998 fps` (`937978/15607`), `H.264` (`libx264`, `-preset fast`, `-crf 17`), `-movflags +faststart`.
- **Audio & True-Peak Headroom (`MUST`):** Use the same `Qwen3-TTS-12Hz-1.7B-Base-8bit` (`qwen_am_fenrir`) voice, 4-layer gate, multimodal listen-back, `-56 dBFS` room tone, and `-11.5 dB` word-aligned ducking as long-form episodes. Run two-pass `loudnorm` with `target_i=-14.0` and `target_tp=-2.4` before `AAC-LC 192 kbps` encoding so the final MP4 stays strictly `<= -1.3 dBTP`.
- **Full Tail Muxing (`MUST`):** Map `0:v:0`, `1:a:0`, and `2:s:0` (`mov_text`) **without** `-shortest` so an earlier final caption never clips the `0.55–0.85 s` audio/video fade-out tail.

### 10.4 Exact `1080x1920` Geometry & YouTube Shorts UI Safe Zones

| Element | Coordinates `(x0, y0) -> (x1, y1)` | Dimensions `(w x h)` | Styling & Safe-Zone Behavior |
| --- | --- | --- | --- |
| **Top Shorts Safe Margin** | `(0, 0) -> (1080, 136)` | `1080 x 136` | Empty `#0F1219` — clears mobile status bar & Shorts top header |
| **Compact Header Card** | `(56, 136) -> (1024, 244)` | `968 x 108` | Radius `14 px`, `#161A24`, `KID ICARUS AI • 0% REAL GAME`, mode pill (`x=636..1004`), live `HEIGHT`/`KILLS` bar + readout, and 7 HP pips (active `#34D399`; crimson `#F43F5E` at `1 HP`) |
| **NES Gameplay Card** | `(168, 256) -> (912, 966)` | `744 x 710` | Centered integer `3x` NES viewport (`720 x 672` at `180, 286`) with red/white hitbox boxes; clears right-side Shorts buttons (`x >= 930` below `y = 950`) |
| **Kinetic Captions Band** | `(56, 976) -> (920, 1094)` | `864 x 118` | Strictly `x <= 920`; word-highlighted `Avenir Next` Bold `42 px` (see Section 10.5) |
| **AI Vision Card** | `(56, 1104) -> (912, 1598)` | `856 x 494` | Strictly `x <= 912` and `y <= 1598` (clear of right action buttons & bottom Shorts chrome) |
| **18x16 AI World Grid** | `(76, 1146) -> (460, 1578)` | `384 x 432` | `16 x 18` tiles at `TILE = 24 px`, identical color encoding to `16:9` episodes |
| **World Grid Key** | `(482, 1146) -> (892, 1370)` | `410 x 224` | 7 compact legend rows (`16 x 16` swatches, `28 px` row spacing) |
| **Live Radar Mode Card** | `(482, 1384) -> (892, 1462)` | `410 x 78` | Default `#1C2230` (`CLIMB RADAR • ACTIVE`); flips to `#402210` fill + `#FB923C` border (`SIDE-ROOM MODE • ACTIVE`) when `numbers[9] > 0.5` |
| **Info / CTA Card** | `(482, 1474) -> (892, 1580)` | `410 x 106` | Shows `2.4 MB NEURAL NETWORK` during gameplay; swaps to `#38BDF8`-bordered `WATCH FULL EPISODE N` card on the final CTA cue |
| **Related Video Pointer Pill** | `(56, 1612) -> (476, 1668)` | `420 x 56` | Appears only during the final CTA sentence with `+/- 4 px` vertical bob above YouTube's native Related Video pill |
| **Bottom Shorts Safe Margin** | `(0, 1602) -> (1080, 1920)` | `1080 x 318` | Reserved for `@ai-blake` handle, Short title, and clickable Related Video link pill |

### 10.5 Burned-In Kinetic Captions Policy (Shorts Exception)
- Unlike `16:9` long-form episodes (Section 6), vertical Shorts **SHOULD** render burned-in word-highlighted kinetic captions in the center bridge (`y = 976..1094`) for muted mobile playback while also exporting `captions.srt`.
- Kinetic captions **SHOULD** group `display_text` into `3` to `4` word chunks aligned to `mlx-whisper` word timestamps, backed by `#161A24` pills with the active word highlighted in the mode accent color (`#38BDF8`, `#F59E0B`, `#34D399`, `#C084FC`) and `#0F1219` text.
- Kinetic strips, HUD cards, and numeric glyphs **MUST** pre-render via `uv --with pillow` into `.npy`/`.npz` caches so `repo/venv` emulator renders require only `numpy`.
- **Vector icons only (`MUST`):** Draw downward CTA arrows with Pillow geometry (`rectangle` + `polygon`); **MUST NOT** use Unicode arrow glyphs (`↓`), which render as missing-glyph boxes in `Avenir Next.ttc`.

### 10.6 Reproducible Shorts Build Sequence & Archive
Short archives **MUST** live alongside the episode in `docs/video/episodes/epNN-<slug>/` (`short_script.yaml`, `short_captions.srt`, `short-metadata.md`), and rendered MP4/audio files **MUST** stay outside git under `../videos/short-NN-<slug>/`.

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
- After uploading in YouTube Studio, operators **SHOULD** link the full episode under **Details -> Related video** so the clickable link pill appears directly beneath the bottom-left CTA pointer.
