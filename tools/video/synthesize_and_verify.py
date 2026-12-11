"""Synthesize cues with local Kokoro-82M (am_fenrir), run the 4-layer verification gate, cache by SHA-256, and emit audition.html."""
import difflib
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy import signal
import soundfile as sf

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent.parent
WORK_DIR = Path(os.environ.get("KID_ICARUS_VIDEO_WORK_DIR", REPO_DIR.parent / "videos" / "voice_engine"))
DEFAULT_SCRIPT = REPO_DIR / "docs" / "video" / "episodes" / "ep01-pure-gym" / "script.yaml"
sys.path.insert(0, str(TOOLS_DIR))

import mastering
import text_prep

REF_DIR = WORK_DIR / "references"
CACHE_DIR = WORK_DIR / "cache"
RUNS_DIR = WORK_DIR / "runs"
DSP_VERSION = "v1_pedalboard_48k"


LORE_ALLOWLIST = {"pit", "icarus", "specknose", "specknoses", "palutena", "fceumm", "nes", "ram"}


def detect_stutters_and_midclause_pauses(mono_48k: np.ndarray, words: list[dict], display_text: str) -> tuple[bool, list[str]]:
    """Detect unpunctuated mid-phrase pauses (>=210ms < -32dB) and isolated <95ms plosive false-start stutters."""
    sr = mastering.SR
    hop = int(0.020 * sr)
    n_frames = len(mono_48k) // hop
    if n_frames < 10 or not words:
        return True, []

    frames = mono_48k[:n_frames * hop].reshape(n_frames, hop)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12))

    # Map which word indices in display_text carry trailing clause punctuation
    raw_disp_words = display_text.replace("18x16", "eighteen by sixteen").replace("2.4", "two point four").split()
    punct_after_disp = {i for i, tok in enumerate(raw_disp_words) if tok[-1:] in ".,;:?!—-"}
    disp_clean = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in raw_disp_words]
    whisp_clean = [re.sub(r"[^a-z0-9]", "", w["word"].lower()) for w in words]

    sm = difflib.SequenceMatcher(None, disp_clean, whisp_clean)
    punct_after_whisp = set()
    for _tag, i1, i2, j1, j2 in sm.get_opcodes():
        for di in range(i1, i2):
            if di in punct_after_disp and j2 > j1:
                wi = min(j2 - 1, j1 + (di - i1))
                punct_after_whisp.add(wi)
    # Also trust punctuation Whisper itself placed if display_text has punctuation within +/-1 token
    for wi, w in enumerate(words):
        if w["word"][-1:] in ".,;:?!" and any(abs(wi - p) <= 1 for p in punct_after_whisp):
            punct_after_whisp.add(wi)

    issues = []

    # 1. Check acoustic silence valleys inside or between unpunctuated words
    # Whisper often tucks pre-word silence INSIDE the next word's [start..end] box!
    for wi in range(len(words) - 1):
        if wi in punct_after_whisp:
            continue
        # Inspect window from midpoint of word[wi] to midpoint of word[wi+1]
        t_lo = words[wi]["start"] + 0.06
        t_hi = max(t_lo + 0.12, words[wi + 1]["end"] - 0.06)
        f0 = max(0, int(t_lo / 0.020))
        f1 = min(n_frames, int(t_hi / 0.020) + 1)
        if f1 - f0 < 6:
            continue
        sub = rms_db[f0:f1]
        quiet = sub < -31.5
        # Longest contiguous quiet run
        max_run = cur_run = 0
        for q in quiet:
            if q:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 0
        if max_run * 20 >= 210:
            issues.append(f"midclause_pause({max_run*20}ms between '{words[wi]['word']}' and '{words[wi+1]['word']}')")

        # Detect isolated 1-3 frame (20-60ms) plosive stutter blip surrounded by >=2 quiet frames (< -31dB)
        for k in range(2, len(sub) - 3):
            if sub[k - 1] < -31.0 and sub[k - 2] < -31.0:
                # 1 or 2 frame spike followed immediately by drop back below -31dB
                if sub[k] > -27.5 and sub[k + 1] < -31.0:
                    issues.append(f"plosive_stutter(@{ (f0+k)*0.02:.2f}s near '{words[wi+1]['word']}')")
                    break
                if sub[k] > -27.5 and sub[k + 1] > -27.5 and sub[k + 2] < -31.0:
                    issues.append(f"plosive_stutter(@{ (f0+k)*0.02:.2f}s near '{words[wi+1]['word']}')")
                    break

    return len(issues) == 0, issues


HOMOPHONE_EQUIV = {
    "flyers": "fliers",
    "seas": "sees",
    "seize": "sees",
    "climed": "climb",
    "climbed": "climb",
    "uff": "oof",
}


def _spell_numbers(s: str) -> str:
    """Spell out digit groups and percent signs left after the fixed replacements, so '95%' and '95 percent' compare equal."""
    from num2words import num2words
    s = re.sub(r"(\d)\s*%", r"\1 percent", s)
    return re.sub(r"\d[\d,]*", lambda m: num2words(int(m.group(0).replace(",", ""))), s)


def _norm_letters(s: str) -> str:
    txt = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return " ".join(HOMOPHONE_EQUIV.get(w, w) for w in txt.split())


class VerificationGate:
    def __init__(self):
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()

        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.torch = torch
        self.w2v_proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft")
        self.w2v_mod = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft")
        self.w2v_mod.eval()

    def extract_ipa(self, mono_48k: np.ndarray) -> str:
        wav16 = signal.resample_poly(mono_48k, 1, 3).astype(np.float32)
        inp = self.w2v_proc(wav16, sampling_rate=16000, return_tensors="pt")
        with self.torch.no_grad():
            ids = self.torch.argmax(self.w2v_mod(inp.input_values).logits, dim=-1)
        return self.w2v_proc.batch_decode(ids)[0]

    def align_whisper(self, wav_path: Path) -> tuple[str, list[dict]]:
        import mlx_whisper
        res = mlx_whisper.transcribe(
            str(wav_path),
            path_or_hf_repo="mlx-community/whisper-base-mlx",
            word_timestamps=True,
        )
        words = []
        for seg in res.get("segments", []):
            for w in seg.get("words", []):
                words.append({
                    "word": w["word"].strip(),
                    "start": round(float(w["start"]), 3),
                    "end": round(float(w["end"]), 3),
                })
        return res.get("text", "").strip(), words

    def check_take(self, mono_48k: np.ndarray, wav_path: Path, cue: dict) -> dict:
        import jiwer

        dur = round(float(len(mono_48k) / mastering.SR), 3)
        edge_db = round(float(mastering.boundary_max_db(mono_48k)), 1)
        boundary_ok = bool(edge_db <= -45.0)

        ipa_raw = self.extract_ipa(mono_48k)
        ipa_compact = ipa_raw.replace(" ", "")
        ipa_ok = True
        ipa_notes = []
        for chk in cue.get("ipa_checks", []):
            must = chk.get("ipa_must_contain", "")
            if must and must not in ipa_compact:
                # Also accept close diphthong variant aɪ / ɑɪ
                alt = must.replace("aɪ", "ɑɪ")
                if alt not in ipa_compact:
                    ipa_ok = False
                    ipa_notes.append(f"missing /{must}/ for {chk['tag']}")
                else:
                    ipa_notes.append(f"verified /{alt}/ for {chk['tag']}")
            elif must:
                ipa_notes.append(f"verified /{must}/ for {chk['tag']}")

        transcript, words = self.align_whisper(wav_path)
        ref_clean = _norm_letters(_spell_numbers(cue["display_text"].replace("18x16", "eighteen by sixteen").replace("2.4", "two point four").replace("2,000", "two thousand").replace("2,100", "twenty one hundred").replace("1,500", "fifteen hundred").replace("45", "forty five").replace("Stage 1", "stage one").replace("Stage 2", "stage two").replace("Episode 2", "episode two")))
        hyp_clean = _norm_letters(_spell_numbers(transcript.replace("18x16", "eighteen by sixteen").replace("18 by 16", "eighteen by sixteen").replace("2.4", "two point four").replace("2,000", "two thousand").replace("2000", "two thousand").replace("2,100", "twenty one hundred").replace("2100", "twenty one hundred").replace("1,500", "fifteen hundred").replace("1500", "fifteen hundred").replace("45", "forty five").replace("stage 1", "stage one").replace("stage 2", "stage two").replace("episode 2", "episode two")))
        cer = round(float(jiwer.cer(ref_clean, hyp_clean)), 3) if ref_clean and hyp_clean else 1.0
        wer = round(float(jiwer.wer(ref_clean, hyp_clean)), 3) if ref_clean and hyp_clean else 1.0
        # Allow minor fantasy-noun homophones (Specknoses/Pit) while blocking dropped clauses, stutters, or babble
        word_diff = abs(len(hyp_clean.split()) - len(ref_clean.split()))
        # Strict non-lore English word check (catches e.g. 'led' instead of 'ledge')
        ref_toks = [w for w in ref_clean.split() if w not in LORE_ALLOWLIST]
        hyp_toks = [w for w in hyp_clean.split() if w not in LORE_ALLOWLIST]
        bad_words = []
        sm_w = difflib.SequenceMatcher(None, ref_toks, hyp_toks)
        for op, i1, i2, j1, j2 in sm_w.get_opcodes():
            if op in ("replace", "delete"):
                for rw in ref_toks[i1:i2]:
                    # Allow minor plural/contraction/homophone tolerance only if edit distance <= 1 AND length >= 6
                    joined_hyp = " ".join(hyp_toks[j1:j2])
                    if rw not in joined_hyp and not (len(rw) >= 6 and difflib.SequenceMatcher(None, rw, joined_hyp).ratio() >= 0.84):
                        bad_words.append(f"expected '{rw}' got '{joined_hyp}'")

        fluency_ok, fluency_issues = detect_stutters_and_midclause_pauses(mono_48k, words, cue["display_text"])
        whisper_ok = bool((cer <= 0.12) and (word_diff <= 3) and (len(bad_words) == 0) and (dur >= 1.0) and (dur <= 14.5))

        passed = bool(boundary_ok and ipa_ok and whisper_ok and fluency_ok)
        quality_rank = round(100.0 - cer * 100.0 - len(bad_words) * 15.0 - len(fluency_issues) * 20.0 - max(0.0, dur - 10.5) * 3.0, 2)
        return {
            "passed": passed,
            "quality_rank": quality_rank,
            "duration_s": dur,
            "boundary_db": edge_db,
            "boundary_ok": boundary_ok,
            "ipa_ok": ipa_ok,
            "ipa_notes": ipa_notes,
            "ipa_excerpt": ipa_raw[-90:],
            "fluency_ok": bool(fluency_ok),
            "fluency_issues": fluency_issues,
            "bad_words": bad_words,
            "whisper_ok": whisper_ok,
            "cer": cer,
            "wer": wer,
            "transcript": transcript,
            "words": words,
        }


def cue_cache_key(spoken_text: str, ref_bytes: bytes) -> str:
    h = hashlib.sha256()
    h.update(DSP_VERSION.encode())
    h.update(b"|")
    h.update(spoken_text.encode())
    h.update(b"|")
    h.update(hashlib.sha256(ref_bytes).digest())
    return h.hexdigest()[:20]


def write_audition_html(speaker: str, results: list[dict], out_html: Path):
    rows = []
    for r in results:
        rel_wav = os.path.relpath(r["wav"], out_html.parent)
        badge_cls = "pass" if r["verification"]["passed"] else "warn"
        badge_txt = "PASS" if r["verification"]["passed"] else "FALLBACK BEST"
        ipa_str = ", ".join(r["verification"]["ipa_notes"]) or "No heteronyms"
        rows.append(f"""
        <tr>
          <td><strong>{html.escape(r['id'])}</strong><br><span class="meta">{r['verification']['duration_s']:.2f}s</span></td>
          <td>
            <div class="disp">{html.escape(r['display_text'])}</div>
            <div class="spok">Spoken: <code>{html.escape(r['spoken_text'])}</code></div>
            <div class="whisp">Whisper heard: <em>{html.escape(r['verification']['transcript'])}</em> (CER={r['verification']['cer']:.3f})</div>
          </td>
          <td><span class="badge {badge_cls}">{badge_txt}</span><br><span class="meta">{html.escape(ipa_str)}<br>Edge: {r['verification']['boundary_db']} dB</span></td>
          <td><audio controls preload="none" src="{html.escape(rel_wav)}"></audio></td>
        </tr>""")

    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Audition Sheet — {html.escape(speaker)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f1219; color: #e2e8f0; margin: 32px; }}
h1 {{ color: #f8fafc; }}
table {{ width: 100%; border-collapse: collapse; background: #161b26; border-radius: 10px; overflow: hidden; }}
th, td {{ padding: 12px 14px; border-bottom: 1px solid #2a3244; text-align: left; vertical-align: top; }}
th {{ background: #1e2536; color: #94a3b8; font-size: 13px; text-transform: uppercase; }}
.disp {{ font-size: 15px; color: #f8fafc; margin-bottom: 4px; }}
.spok, .whisp, .meta {{ font-size: 12px; color: #94a3b8; margin-top: 3px; }}
.badge {{ display: inline-block; padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; }}
.pass {{ background: #065f46; color: #6ee7b7; }}
.warn {{ background: #78350f; color: #fcd34d; }}
audio {{ height: 34px; width: 250px; }}
</style></head><body>
<h1>Audition Sheet — Speaker: {html.escape(speaker)}</h1>
<p class="meta">Reroll a single cue: <code>DELETE its cache file in videos/voice_engine/cache/{html.escape(speaker)}/ and re-run synthesize_and_verify.py {html.escape(speaker)}</code></p>
<table><thead><tr><th>Cue</th><th>Text &amp; AI Listen-Back</th><th>3-Layer Gate</th><th>Preview</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></body></html>"""
    out_html.write_text(page)


def write_multi_audition_html(speakers: list[str], all_results: dict[str, list[dict]], out_html: Path):
    n_cues = len(next(iter(all_results.values())))
    rows = []
    for i in range(n_cues):
        base_cue = all_results[speakers[0]][i]
        audio_cols = []
        for sp in speakers:
            r = all_results[sp][i]
            rel_wav = os.path.relpath(r["wav"], out_html.parent)
            v = r["verification"]
            ipa_s = ", ".join(v["ipa_notes"]) or "OK"
            audio_cols.append(
                f"<td><audio controls preload='none' src='{html.escape(rel_wav)}'></audio>"
                f"<div class='meta'>{v['duration_s']:.2f}s • CER={v['cer']:.2f} • {html.escape(ipa_s)}</div></td>"
            )
        rows.append(
            f"<tr><td><strong>{html.escape(base_cue['id'])}</strong><div class='disp'>{html.escape(base_cue['display_text'])}</div></td>"
            + "".join(audio_cols) + "</tr>"
        )
    headers = "".join(f"<th>{html.escape(sp.upper())}</th>" for sp in speakers)
    out_html.write_text(f"""<!doctype html>
<html><head><meta charset="utf-8"><title>3-Way Voice Comparison Audition Sheet</title>
<style>
body {{ font-family: -apple-system, sans-serif; background: #0f1219; color: #e2e8f0; margin: 28px; }}
table {{ width: 100%; border-collapse: collapse; background: #161b26; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid #2a3244; vertical-align: top; text-align: left; }}
th {{ background: #1e2536; color: #38bdf8; }}
.disp {{ font-size: 13px; color: #cbd5e1; margin-top: 4px; max-width: 360px; }}
.meta {{ font-size: 11px; color: #94a3b8; margin-top: 4px; }}
audio {{ width: 230px; height: 32px; }}
</style></head><body>
<h1>Episode 1 Side-by-Side Voice Audition ({', '.join(s.upper() for s in speakers)})</h1>
<table><thead><tr><th>Cue &amp; Script</th>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>
</body></html>""")


KOKORO_SPEAKERS = {
    "kokoro_v2": ("am_fenrir", "a"),
}


def run_for_speakers(speakers: list[str], script_path: Path):
    from mlx_audio.tts.utils import load_model
    import mlx.core as mx

    cues = text_prep.prepare_cues(script_path)
    print(f"Pre-flight spacy + lexicon check PASSED for {len(cues)} cues.")
    for c in cues:
        if c["ipa_checks"]:
            print(f"  Heteronym resolved in {c['id']}: {c['ipa_checks']} -> {c['spoken_text']!r}")

    gate = VerificationGate()
    qm = None
    km = None

    all_results = {}
    for speaker in speakers:
        print(f"\n================ SPEAKER: {speaker.upper()} ================")
        is_kokoro = speaker in KOKORO_SPEAKERS
        if is_kokoro:
            k_voice, k_lang = KOKORO_SPEAKERS[speaker]
            ref_bytes = f"kokoro:{k_voice}:{k_lang}:misaki_v1".encode()
            prep_ref = None
            ref_txt = ""
        else:
            raw_ref = REF_DIR / f"{speaker}.wav"
            ref_txt = (REF_DIR / f"{speaker}.txt").read_text().strip()
            prep_ref = mastering.prepare_clone_reference(raw_ref, REF_DIR / "_prepared" / f"{speaker}_24k.wav")
            ref_bytes = prep_ref.read_bytes()

        sp_cache = CACHE_DIR / speaker
        sp_run = RUNS_DIR / speaker
        sp_cues_dir = sp_run / "cues"
        sp_cache.mkdir(parents=True, exist_ok=True)
        sp_cues_dir.mkdir(parents=True, exist_ok=True)

        sp_results = []
        for cue in cues:
            # For Kokoro, use native Misaki IPA syntax [live](/lˈIv/) for live[adj]
            base_spoken = cue["spoken_text"]
            if is_kokoro and any(ch["tag"] == "live[adj]" for ch in cue["ipa_checks"]):
                base_spoken = base_spoken.replace("lyve", "[live](/lˈIv/)")

            ckey = cue_cache_key(base_spoken, ref_bytes)
            c_wav = sp_cache / f"{cue['id']}_{ckey}.wav"
            c_meta = sp_cache / f"{cue['id']}_{ckey}.json"
            final_cue_wav = sp_cues_dir / f"{cue['id']}.wav"

            if c_wav.exists() and c_meta.exists():
                ver = json.loads(c_meta.read_text())
                data, _ = sf.read(str(c_wav), dtype="float32")
                sf.write(str(final_cue_wav), np.column_stack([data, data]) if data.ndim == 1 else data, mastering.SR, subtype="PCM_16")
                print(f"  [CACHE HIT] {speaker}/{cue['id']} ({ver['duration_s']}s, passed={ver['passed']})")
            else:
                if is_kokoro and km is None:
                    km = load_model("mlx-community/Kokoro-82M-bf16")
                elif not is_kokoro and qm is None:
                    qm = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit")

                best_attempt = None
                if is_kokoro:
                    param_grid = [("speed", 0.96), ("speed", 1.00), ("speed", 1.04)]
                    spoken_variants = [base_spoken]
                else:
                    param_grid = [("temp", t) for t in (0.55, 0.62, 0.68, 0.74, 0.80)]
                    spoken_variants = [base_spoken]
                    if any(ch["spoken"] == "lyve" for ch in cue["ipa_checks"]):
                        spoken_variants.append(base_spoken.replace("lyve", "lighv"))

                solved = False
                for sv_i, sp_text in enumerate(spoken_variants):
                    for t_i, (pname, pval) in enumerate(param_grid):
                        t0 = time.time()
                        segs = []
                        sr_out = 24000
                        if is_kokoro:
                            gen = km.generate(sp_text, voice=k_voice, speed=pval, lang_code=k_lang)
                        else:
                            gen = qm.generate(
                                sp_text,
                                ref_audio=str(prep_ref),
                                ref_text=ref_txt,
                                temperature=pval,
                                lang_code="English",
                                split_pattern="\n",
                            )
                        for r in gen:
                            segs.append(np.asarray(r.audio, dtype=np.float32))
                            sr_out = r.sample_rate
                        if len(segs) > 1:
                            pause = np.zeros(int(0.24 * mastering.SR), dtype=np.float32)
                            trimmed = [
                                mastering.trim_with_breath_margins(
                                    mastering.resample_mono(s, sr_out, mastering.SR),
                                    thresh_db=-52.0,
                                    onset_ms=35.0,
                                    release_ms=65.0,
                                    fade_ms=15.0,
                                )
                                for s in segs
                            ]
                            parts = []
                            for si, ts in enumerate(trimmed):
                                if si > 0:
                                    parts.append(pause)
                                parts.append(ts)
                            raw_mono = np.concatenate(parts)
                            mast_48k = mastering.master_cue_48k(raw_mono, mastering.SR)
                        else:
                            mast_48k = mastering.master_cue_48k(segs[0], sr_out)
                        tmp_wav = sp_cues_dir / f"_tmp_{cue['id']}.wav"
                        sf.write(str(tmp_wav), mast_48k, mastering.SR, subtype="PCM_16")
                        ver = gate.check_take(mast_48k, tmp_wav, cue)
                        tmp_wav.unlink(missing_ok=True)
                        print(
                            f"  [{speaker}/{cue['id']}] v{sv_i+1} take {t_i+1} ({pname}={pval}) -> "
                            f"passed={ver['passed']} dur={ver['duration_s']}s cer={ver['cer']} "
                            f"ipa={ver['ipa_ok']}{ver['ipa_notes']} fluency={ver['fluency_issues']} bad_words={ver['bad_words']} ({time.time()-t0:.1f}s)",
                            flush=True,
                        )
                        cand = (ver["passed"], ver["quality_rank"], mast_48k, ver)
                        if best_attempt is None or (cand[0], cand[1]) > (best_attempt[0], best_attempt[1]):
                            best_attempt = cand
                        if ver["passed"] and ver["cer"] <= 0.08:
                            solved = True
                            break
                    if solved:
                        break

                _, _, win_48k, ver = best_attempt
                sf.write(str(c_wav), win_48k, mastering.SR, subtype="PCM_16")
                c_meta.write_text(json.dumps(ver, indent=2))
                sf.write(str(final_cue_wav), np.column_stack([win_48k, win_48k]), mastering.SR, subtype="PCM_16")

            sp_results.append({
                **cue,
                "wav": str(final_cue_wav),
                "verification": ver,
            })

        (sp_run / "cues_verified.json").write_text(json.dumps(sp_results, indent=2))
        write_audition_html(speaker, sp_results, sp_run / "audition.html")
        # Also write compact speech-only stitched reel (0.3s gaps) for fast ~3K-token multimodal audio review
        gap = np.zeros(int(0.30 * mastering.SR), dtype=np.float32)
        reel_parts = []
        for r in sp_results:
            d, _ = sf.read(r["wav"], dtype="float32")
            reel_parts.append(d.mean(axis=1) if d.ndim > 1 else d)
            reel_parts.append(gap)
        sf.write(str(sp_run / "cues_reel_16k.wav"), signal.resample_poly(np.concatenate(reel_parts), 1, 3).astype(np.float32), 16000, subtype="PCM_16")
        all_results[speaker] = sp_results

    if qm is not None:
        del qm
    if km is not None:
        del km
    mx.clear_cache()
    write_multi_audition_html(speakers, all_results, WORK_DIR / "audition_all.html")
    print(f"\nCompleted synthesis & verification for {speakers}. Multi-audition sheet: {WORK_DIR / 'audition_all.html'}")


def main():
    speakers = sys.argv[1:] or ["kokoro_v2"]
    script_path = Path(os.environ.get("KID_ICARUS_SCRIPT", DEFAULT_SCRIPT))
    run_for_speakers(speakers, script_path)


if __name__ == "__main__":
    main()
