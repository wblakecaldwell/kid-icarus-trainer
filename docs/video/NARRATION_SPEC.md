# Video Narration and Synchronization Specification

## 1. Purpose, Requirement Levels, and Writing Style

This document lives in `docs/video/` inside the repository. It defines requirements for AI voice narration, pronunciation verification, audio mastering, and gameplay synchronization across all narrated YouTube releases. It complements `docs/video/PRODUCTION_SPEC.md`.

### 1.1 Requirement Levels (RFC 2119 / RFC 8174)

The key words **`MUST`**, **`MUST NOT`**, **`REQUIRED`**, **`SHOULD`**, **`SHOULD NOT`**, and **`MAY`** in this document are to be interpreted as described in [BCP 14](https://www.rfc-editor.org/info/bcp14) ([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119), [RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all capitals, as shown here.

- **`MUST` / `MUST NOT`:** Hard invariant. Violating the rule breaks correctness or series quality.
- **`SHOULD` / `SHOULD NOT`:** Strong default. Deviate only with a clear technical or creative reason.
- **`MAY`:** Permitted option left to the operator.

### 1.2 Writing Style (STE-Style Prose)

Authors **SHOULD** keep this specification in Simplified Technical English (STE)-style prose:

- Sentences **SHOULD** stay short (<= 20 words for rules, <= 25 words for descriptions).
- Statements **SHOULD** use active voice, simple verbs, and at most three nouns per cluster.
- Each concept **MUST** use one consistent technical name from Section 2.
- All specification text **MUST** remain neutral technical prose and **MUST NOT** quote chat messages.

## 2. Technical Names

This specification uses these approved technical names:

- **Cue:** One timed narration unit that contains display text, spoken text, and synchronization targets.
- **Display text:** Clean caption text written to `captions.srt` and embedded as soft `mov_text` subtitles.
- **Spoken text:** Normalized plain-English text sent to the TTS model.
- **Lexicon:** The YAML dictionary at `tools/video/lexicon.yaml` mapping words to verified spellings and IPA targets.
- **Heteronym:** An English word with one spelling and multiple pronunciations (for example, `live`, `bow`, `record`, `read`, `close`).
- **Phoneme check:** The automated step that compares spoken IPA phonemes from audio against expected IPA targets.
- **Word alignment:** The automated step that extracts exact start and end timestamps for each spoken word.
- **Anchor word:** A marked word inside a cue that aligns to a specific gameplay frame.
- **Freeze hold:** A pause on one grounded gameplay frame that lets narration finish before live action resumes.
- **Audition sheet:** A local HTML page (`audition.html`) with inline audio players for review before video rendering.
- **Reference clip:** A clean `24 kHz` mono `am_fenrir` WAV sample and exact transcript (`ref_text`) used to clone the series narrator in Qwen3-TTS.
- **Audio stem:** A time-aligned WAV output track (`voice.wav`, `game.wav`, or `master.wav`).

## 3. Text Preparation and Pronunciation Control

Every script **MUST** pass text normalization and pronunciation checks before voice synthesis begins.

- Each cue **MUST** store both `display_text` and `spoken_text`. The pipeline **MUST NOT** feed raw `display_text` directly to the TTS model.
- The pipeline **MUST** use `display_text` only for `captions.srt` and soft subtitles. Long-form (`16:9`) renders **MUST NOT** burn spoken quotes onto video frames.
- `spoken_text` **MUST** expand all digits, acronyms, dimensions, and units into spoken words (for example, `18x16` -> `eighteen by sixteen`, `NES` -> `N E S`, `95%` -> `ninety-five percent`).
- Narration sentences **SHOULD** stay conversational (`12` to `22` words).
- Authors **SHOULD** place a newline (`\n`) in `spoken_text` when two sentences need a clear pitch drop and clean pause between them.
- Authors **SHOULD** place punctuation before reactive interjections (`and... oof,`) and timing clauses (`bar of health, right as he pushes`) to guide prosody.
- Pre-flight validation **MUST** run `spacy` part-of-speech tagging on every cue to detect untagged heteronyms (`live`, `bow`, `record`, `read`, `close`, `lead`).
- Pre-flight validation **MUST** fail when an untagged heteronym appears and **MUST** require an explicit tag (such as `live[adj]` or `bow[weapon]`).
- Tagged heteronyms and *Kid Icarus* terms **MUST** resolve through `tools/video/lexicon.yaml`:
  - For **Qwen3-TTS** (primary engine), `spoken_text` **MUST** contain clean normalized plain English (never Misaki `[word](/ipa/)` brackets), and the phoneme check **MUST** enforce the target IPA acoustically.
  - For legacy **Kokoro-82M** synthesis, tagged terms **MUST** resolve into native Misaki IPA syntax (for example, `[live](/lˈIv/)`).

### 3.1 Narrator Persona and Audience Tone

Scripts **SHOULD** target a curious general audience that enjoys games and engineering.

- The narrator **SHOULD** adopt the persona of a calm engineer and coach who roots for Pit.
- Delivery **SHOULD** stay warm, conversational, and understated throughout the episode.
- Scripts **MUST NOT** use hype words, clickbait phrasing, or loud gamer slang (never `"insane"`, `"crazy"`, `"mind-blowing"`, or `"smash subscribe"`).
- Failures and close calls **SHOULD** use brief, dry understatement (for example, `"tough break"` or `"he almost made that look easy"`).
- Explanations **SHOULD** stay plain and visual, replacing ML jargon with concrete terms (`"fake procedural levels"` instead of `"PPO rollouts"`).
- Scripts **MUST** report real numbers and limits honestly and **SHOULD** show failures alongside wins so every clear feels earned.
- Narration **SHOULD** stay silent during key audio payoffs, fast montages, and victory fanfares so game audio carries the moment.
- Scripts **MUST** refer to the player consistently as `"Pit"` / `"he"` and **SHOULD** refer to the hardware as `"a MacBook Pro"`.
- Episodes **SHOULD** open with one clear hook and rule and close with one concrete goal for the next episode.

## 4. Voice Synthesis and Automated Verification Gate

The voice engine generates candidate takes locally and filters them through an automated four-layer gate.

### 4.1 Synthesis and Caching

- Synthesis **MUST** output raw uncompressed float PCM audio (`24 kHz` or `48 kHz`). The pipeline **MUST NOT** use lossy MP3 intermediates or time-stretching (`atempo`).
- New episodes and Shorts **MUST** use local `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` via `mlx-audio` (`HF_HUB_OFFLINE=1` when cached) as the primary voice engine.
- Synthesis **MUST** zero-shot clone the locked series narrator (`am_fenrir`) from a clean `24 kHz` mono Kokoro `am_fenrir` reference clip and exact `ref_text`.
- Every cue in a single episode or Short **MUST** use the same engine (`qwen_am_fenrir`). The pipeline **MUST NOT** mix Kokoro and Qwen3 cues inside one video.
- A synthesis pass **MUST NOT** use a reference clip whose `ref_text` overlaps the target cue. The operator **MUST** switch to a secondary clean `am_fenrir` reference clip when text overlaps.
- Qwen3 synthesis **SHOULD** default to `temperature = 0.75`. For hero exclamations or emphatic lines, the operator **MAY** sweep `[0.60, 0.75, 0.85]` and audition candidates in `audition.html`.
- Automated synthesis **MAY** retry up to 6 takes per cue when a take fails verification.
- Operators **MUST NOT** apply post-hoc PSOLA pitch shifting (`tools/video/prosody_edit.py`) to rescue flat prosody; operators **MUST** regenerate the line in Qwen3-TTS instead.
- Local `mlx-community/Kokoro-82M-bf16` (`am_fenrir`, `lang_code="a"`) **MAY** be used only to reproduce legacy Episode 1 audio or generate canonical `am_fenrir` reference clips.
- Verified cues **SHOULD** be cached by the SHA-256 hash of `spoken_text`, model/voice ID, reference clip, and DSP version.
- Cues with `\n` **SHOULD** split into separate synthesis passes joined with a clean `240 ms` pause (or a longer deliberate beat when paced for a title card). Short closely linked clauses **MAY** synthesize in one pass when cadence improves.

### 4.2 Four-Layer Verification Gate

Every candidate take **MUST** pass all four automated checks before selection:

1. **Phoneme check:** Extract raw IPA phonemes with local `wav2vec2-xlsr-53-espeak-cv-ft`. The gate **MUST** reject any take where a tagged heteronym misses its expected IPA target.
2. **Word alignment check:** Transcribe the audio with local `mlx-whisper` word timestamps. The gate **MUST** reject takes that drop, add, repeat, or misread standard English words.
3. **Fluency check:** Scan the `20 ms` RMS envelope across unpunctuated word boundaries. The gate **MUST** reject takes with mid-clause pauses (`>= 210 ms` below `-31.5 dBFS`) or plosive stutters.
4. **Boundary check:** Measure RMS energy in the first and last `20 ms` after trimming. The gate **MUST** reject any take where either edge exceeds `-45 dBFS`.

### 4.3 Multimodal Audio Listen-Back

- The operator **MUST** listen directly to every newly synthesized cue WAV (or stitched `cues_reel_16k.wav`) via multimodal audio review before final delivery.
- The operator **MUST** reject and regenerate any cue with subtle cadence slips, flat proper-name inflection, swallowed consonants, or awkward phrasing even if it passed automated metrics.
- Audition sessions **SHOULD** write a self-contained `audition.html` with inline audio players, transcripts, and verification tags.

## 5. Audio Mastering and Mixing Standards

Every winning voice take **MUST** pass through the deterministic mastering chain (`tools/video/mastering.py`):

1. Resample voice takes to `48 kHz` float PCM and remove DC offset (**MUST**).
2. Trim outer silence below `-58 dBFS` while preserving `90 ms` onset margin, `135 ms` release margin, and `50 ms` raised-cosine fades (**SHOULD**).
3. Process voice audio with `pedalboard` (**SHOULD**):
   - `80 Hz` high-pass filter.
   - `+1.5 dB` warmth at `155 Hz` and `-2.0 dB` cut at `3.45 kHz`.
   - Split-band dynamic de-esser attenuating `5.5` to `9.5 kHz`.
   - Gentle `2:1` vocal compression and `-1.5 dBTP` true-peak limiter.
4. Layer continuous `-56 dBFS` band-limited room tone (`90` to `1800 Hz`) across `voice.wav` so gaps never drop to dead digital silence (**MUST**).
5. Duck `game.wav` by `10` to `12 dB` during speech using word-aligned envelopes with `180 ms` lookahead and `240 ms` release (**SHOULD**).
6. Normalize `master.wav` to **`-14.0 LUFS` (`+/- 0.2 LU`) integrated loudness** and **`<= -1.3 dBTP` true peak** in the final AAC MP4 (**MUST**).

## 6. Gameplay Synchronization (Video to Voice)

Video edits **MUST** adapt to natural speech timing rather than squeezing or stretching voice audio.

- Active NES gameplay **MUST** run at true `1.0x` emulator speed (`60.0998 fps`). The renderer **MUST NOT** slow down or speed up active gameplay.
- Deterministic replay capture **MUST** log exact frame timestamps of gameplay events from emulator RAM.
- **Single-anchor alignment:** Cues with one anchor **SHOULD** start at `t_start = t_event - t_anchor_word` so the anchor word lands on the target frame.
- **Two-anchor freeze hold:** When `dt_voice > dt_game` between two anchors, the timeline solver **SHOULD** insert `dt_voice - dt_game` on a clean grounded frame.
- **Freeze-hold placement:** The renderer **MUST NOT** freeze Pit mid-jump or mid-combat. Opening-stage holds **SHOULD** sit on the first motionless standing frame (`raw_s = 0.05 s`).
- **Clean holds:** Freeze holds **MUST NOT** display debug badges, freeze labels, or warning borders.
- Timelines **SHOULD** keep at least `1.15 s` of breathing room before major gameplay callouts and `>= 0.65 s` between standard stage cues.
- The mux step **MUST** export word-aligned captions to `captions.srt` and **MAY** embed them as a soft `mov_text` track.

## 7. Episode Production Procedure

To produce a narrated episode, execute these steps in order:

1. Scout deterministic seeds and record exact gameplay event timestamps (**MUST**).
2. Write `script.yaml` with `display_text`, tagged `spoken_text`, and event anchor targets for each cue (**MUST**).
3. Run pre-flight heteronym and lexicon validation on `script.yaml` and resolve all flagged words (**MUST**).
4. Synthesize and 4-layer verify all `48 kHz` cue WAVs and `cues_verified.json` with `Qwen3-TTS-12Hz-1.7B-Base-8bit` cloning `am_fenrir` under run ID `qwen_am_fenrir` (**MUST**).
5. Listen to every new cue via multimodal audio review and regenerate until natural (**MUST**).
6. Build the synced timeline and `captions.srt` via `tools/video/timeline_sync.py qwen_am_fenrir` (or `tools/video/render_ep2.py timeline`) (**MUST**).
7. Build clean YouTube HUD/title cards via `tools/video/finalize_speaker.py cards qwen_am_fenrir` (or `render_ep2.py cards`) (**MUST**).
8. Render deterministic `1080p60` video segments in isolated emulator subprocesses (**MUST**).
9. Mix audio stems, normalize to `-14.0 LUFS`, and mux the final MP4 with `captions.srt` (**MUST**).
10. Inspect rendered frames and verify `-14.0 LUFS` and `<= -1.3 dBTP` with `ffmpeg` and `ffprobe` (**MUST**).

## 8. Hard Constraints

- Rendered `.mp4` videos, `.wav` audio stems, voice model caches, and personal voice recordings **MUST** stay outside git in `../videos/`.
- TTS, image, and audio mastering dependencies **MUST NOT** be added to `repo/venv` or `requirements.txt`; video tools **MUST** run through `uv`.
- Video tooling **MUST NOT** alter NES emulator physics, controller determinism, or `1.0x` active gameplay speed to fit narration.
- All repository and specification text **MUST** remain neutral and technical.
