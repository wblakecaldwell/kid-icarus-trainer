# Video Narration and Synchronization Specification

## 1. Purpose and Writing Standard

This document lives in `docs/video/` inside the repository.
This document defines the requirements for AI voice narration, pronunciation checks, audio mastering, and gameplay synchronization.
This specification complements `docs/video/PRODUCTION_SPEC.md` for all narrated YouTube releases.

Maintain this document in **ASD-STE100** (Simplified Technical English):

- Use short sentences: maximum 20 words for instructions, maximum 25 words for descriptions.
- Use active voice and simple verb forms.
- Use imperative verbs for procedures.
- Limit noun clusters to three nouns.
- Use one consistent word for each concept.
- Write neutral technical prose. Do not quote chat messages.

## 2. Technical Names

This specification uses these approved technical names:

- **Cue:** One timed narration unit that contains display text, spoken text, and synchronization targets.
- **Display text:** The clean caption text written to `captions.srt` and embedded as soft `mov_text` subtitles.
- **Spoken text:** The normalized text sent to the TTS model.
- **Lexicon:** The YAML dictionary at `tools/video/lexicon.yaml` that maps words to verified spellings and IPA targets.
- **Heteronym:** An English word with one spelling and multiple pronunciations (for example, `live`, `bow`, `record`, `read`, `close`).
- **Phoneme check:** The automated step that compares spoken IPA phonemes from audio against expected IPA targets.
- **Word alignment:** The automated step that extracts exact start and end timestamps for each spoken word.
- **Anchor word:** A marked word inside a cue that aligns to a specific gameplay frame.
- **Freeze hold:** A pause on one grounded gameplay frame that gives narration enough time to finish before live action resumes.
- **Audition sheet:** The local HTML page (`audition.html`) that plays all rendered cues for review before video rendering.
- **Reference clip:** A clean `24 kHz` mono `am_fenrir` WAV sample and exact transcript (`ref_text`) used to clone the series narrator in Qwen3-TTS.
- **Audio stem:** A time-aligned WAV output track (`voice.wav`, `game.wav`, or `master.wav`).

## 3. Text Preparation and Pronunciation Control

Every script must pass text normalization and pronunciation checks before voice synthesis begins.

- Store both `display_text` and `spoken_text` in each cue. Never feed raw `display_text` directly to the TTS model.
- Use `display_text` only for `captions.srt` and soft subtitles. Never burn spoken quotes onto video frames.
- Expand all digits, dimensions, and units into full words in `spoken_text` (for example, `18x16` becomes `eighteen by sixteen`).
- Write conversational sentences of `12` to `22` words. Refer to the player consistently as `Pit` and hardware as `a MacBook Pro`.
- Place a newline (`\n`) in `spoken_text` when two sentences need a clear pitch drop and clean `240 ms` pause between them.
- Place punctuation before reactive interjections (`and... oof,`) and timing clauses (`bar of health, right as he pushes`) to control prosody.
- Run `spacy` part-of-speech tagging on every cue to detect untagged heteronyms (`live`, `bow`, `record`, `read`, `close`, `lead`).
- Stop pre-flight validation when an untagged heteronym appears. Require an explicit tag such as `live[adj]` or `bow[weapon]`.
- Resolve tagged heteronyms and *Kid Icarus* terms through `tools/video/lexicon.yaml`.
  - For Qwen3-TTS (primary engine), send clean normalized plain English in `spoken_text` and enforce heteronym pronunciation with the automated IPA phoneme check.
  - For legacy Kokoro-82M synthesis, resolve tagged terms into native Misaki IPA syntax (for example, `[live](/lˈIv/)`).

### 3.1 Narrator Persona and Audience Tone

Write every script for a curious general audience that enjoys games and engineering.

- Adopt the persona of a calm engineer and coach who roots for Pit.
- Use a warm, conversational, and understated tone throughout the episode.
- Avoid hype words, clickbait phrasing, and loud gamer slang (never use "insane", "crazy", "mind-blowing", or "smash subscribe").
- Use brief, dry understatement for failures and close calls (for example, "tough break" or "he almost made that look easy").
- Keep explanations plain and visual. Replace machine-learning jargon with concrete terms (say "fake procedural levels" instead of "PPO rollouts").
- State real numbers and limits honestly. Show failures alongside wins so every clear feels earned.
- Stay silent during key audio payoffs, fast montages, and victory fanfares. Let the game audio carry the moment.
- Refer to the player consistently as "Pit" and "he". Refer to the hardware as "a MacBook Pro".
- Open each episode with one clear hook and rule. Close each episode with one concrete goal for the next episode.

## 4. Voice Synthesis and Automated Verification Gate

The voice engine generates candidate takes locally and filters them through an automated four-layer gate.

### 4.1 Synthesis and Caching

- Generate raw uncompressed float PCM audio (`24 kHz` or `48 kHz`). Do not use lossy MP3 intermediates or speed stretching.
- Use local `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` via `mlx-audio` (`HF_HUB_OFFLINE=1`) as the primary series voice engine.
- Clone the locked series narrator identity (`am_fenrir`) zero-shot from a clean `24 kHz` mono Kokoro `am_fenrir` reference clip and exact `ref_text`.
- Voice every cue in an episode with the same engine (`qwen_am_fenrir`). Never mix Kokoro and Qwen3 cues in one episode.
- Avoid overlapping text between `ref_text` and the target cue. Switch to a secondary clean `am_fenrir` reference clip when text overlaps.
- Use `temperature = 0.75` as the default Qwen3 sampling setting. Sweep `[0.60, 0.75, 0.85]` for hero exclamations or emphatic lines, and retry up to 6 takes if a take fails verification.
- Do not use post-hoc PSOLA pitch shifting to fix flat prosody. Regenerate the line in Qwen3-TTS instead.
- Retain local `mlx-community/Kokoro-82M-bf16` (`am_fenrir`, `lang_code="a"`) only as the legacy Episode 1 engine and canonical `am_fenrir` reference-clip generator.
- Cache each verified cue by the SHA-256 hash of `spoken_text`, the voice/model identifier, reference clip, and DSP version.
- Split cues that contain `\n` into separate synthesis passes (or keep closely linked short clauses together when cadence improves), trim inner silence, and join them with a clean `240 ms` pause (or longer deliberate beat when marked).

### 4.2 Four-Layer Verification Gate

Every candidate take must pass four automated checks before selection:

1. **Phoneme check:** Extract raw IPA phonemes with local `wav2vec2-xlsr-53-espeak-cv-ft`. Reject the take if any heteronym misses its expected IPA target.
2. **Word alignment check:** Transcribe the audio with local `mlx-whisper` word timestamps. Reject takes that drop, add, repeat, or misread standard English words.
3. **Fluency check:** Scan the `20 ms` RMS envelope across unpunctuated word boundaries. Reject takes with mid-clause pauses (`>= 210 ms` below `-31.5 dBFS`) or plosive stutters.
4. **Boundary check:** Measure RMS energy in the first and last `20 ms` after trimming. Reject the take if either edge exceeds `-45 dBFS`.

### 4.3 Multimodal Audio Listen-Back

- Listen directly to every new cue WAV (or stitched `cues_reel_16k.wav`) with multimodal audio review before video delivery.
- Reject and revise any cue with subtle cadence slips, swallowed consonants, or awkward phrasing that passed automated thresholds.
- Generate `audition.html` with inline audio players, transcripts, and IPA verification badges.

## 5. Audio Mastering and Mixing Standards

Process all winning takes through a deterministic studio mastering chain:

1. Resample voice takes to `48 kHz` float PCM and remove DC offset.
2. Trim outer silence below `-58 dBFS`. Keep `90 ms` onset margin, `135 ms` release margin, and `50 ms` raised-cosine fades.
3. Process the voice signal with `pedalboard`:
   - Apply an `80 Hz` high-pass filter.
   - Apply `+1.5 dB` warmth at `155 Hz` and `-2.0 dB` cut at `3.45 kHz`.
   - Attenuate harsh sibilance dynamically in the `5.5` to `9.5 kHz` band.
   - Apply gentle `2:1` vocal compression and a `-1.5 dBTP` true-peak limiter.
4. Add continuous `-56 dBFS` band-limited room tone (`90` to `1800 Hz`) across `voice.wav` to prevent dead digital silence.
5. Duck `game.wav` by `10` to `12 dB` during speech. Use word-aligned envelopes with `180 ms` lookahead and `240 ms` release.
6. Normalize `master.wav` with two-pass `ffmpeg loudnorm` to **`-14.0 LUFS` integrated loudness** and **`-1.5 dBTP` true peak**.

## 6. Gameplay Synchronization (Video to Voice)

Synchronize video cuts and freeze holds to measured voice timestamps so commentary lands on exact gameplay frames.

- Keep all active NES gameplay at true `1.0x` emulator speed (`60.10 fps`). Never slow down or speed up active play.
- Log exact frame timestamps of gameplay events from emulator RAM during deterministic replay capture.
- **Single-anchor alignment:** Place the cue at `t_start = t_event - t_anchor_word` so the anchor word lands on the target frame.
- **Two-anchor freeze hold:** Compute `dt_voice - dt_game` between two anchor words. Insert that exact hold duration when `dt_voice > dt_game`.
- **Freeze-hold placement:** Never pause mid-jump or mid-combat. Place opening-stage holds on the first motionless standing frame (`raw_s = 0.05 s`).
- **Clean holds:** Do not display debug freeze badges or warning borders during holds.
- Enforce at least `1.15 s` of breathing room before major gameplay callouts and at least `0.65 s` between standard Stage 1 cues.
- Export word-aligned soft subtitles to `captions.srt` and embed them as a `mov_text` track.

## 7. Episode Production Procedure

To produce a narrated episode, do these steps in order:

1. Scout deterministic seeds and record exact gameplay event timestamps.
2. Write `script.yaml` with `display_text`, tagged `spoken_text`, and event anchor targets for each cue.
3. Run pre-flight heteronym and lexicon validation on `script.yaml`. Fix all flagged words.
4. Generate and 4-layer verify all `48 kHz` cue WAVs and `cues_verified.json` with `Qwen3-TTS-12Hz-1.7B-Base-8bit` cloning `am_fenrir` (run ID `qwen_am_fenrir`).
5. Listen to every new cue with multimodal audio review. Regenerate or refine wording and punctuation until every cue sounds natural.
6. Run `tools/video/timeline_sync.py qwen_am_fenrir` (or `render_ep2.py timeline`) to compute anchor offsets, opening-frame holds, `timeline.json`, and `captions.srt`.
7. Run `tools/video/finalize_speaker.py cards qwen_am_fenrir` to build clean YouTube HUD backgrounds and the end-screen summary card per `docs/video/PRODUCTION_SPEC.md`.
8. Render `1080p60` segments (`seg1`, `seg2`, `seg3`) via `tools/video/render_episode.py qwen_am_fenrir` in separate subprocesses.
9. Run `tools/video/finalize_speaker.py mux qwen_am_fenrir` to mix audio stems, normalize to `-14.0 LUFS`, and mux the final MP4 with soft captions.
10. Inspect rendered frames and verify `-14.0 LUFS` and `<= -1.3 dBTP` with `ffmpeg` and `ffprobe`.

## 8. Hard Constraints

- Keep rendered `.mp4` videos, `.wav` audio stems, voice model caches, and personal voice recordings outside git in `../videos/`.
- Do not add TTS, image, or audio mastering dependencies to `repo/venv` or `requirements.txt`. Run video tools through `uv`.
- Never alter NES emulator physics, controller determinism, or `1.0x` active gameplay speed to fit narration.
- Keep all repository and specification text neutral and technical.
