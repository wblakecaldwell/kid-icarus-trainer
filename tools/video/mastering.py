"""Broadcast vocal mastering via Spotify pedalboard, studio room tone, word-aligned ducking, and 2-pass -14 LUFS loudnorm."""
import json
from pathlib import Path
import re
import subprocess
import wave

import numpy as np
from pedalboard import Compressor, Gain, HighpassFilter, Limiter, PeakFilter, Pedalboard
from scipy import signal
import soundfile as sf

SR = 48000


def resample_mono(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).squeeze()
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if orig_sr == target_sr:
        return x
    g = np.gcd(int(orig_sr), int(target_sr))
    return signal.resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)


def prepare_clone_reference(raw_wav_path: Path, out_24k_path: Path) -> Path:
    """Clean & level-match human mic reference clip to -20 dBFS speech RMS at 24 kHz mono for Qwen3-TTS cloning."""
    data, sr = sf.read(str(raw_wav_path), dtype="float32")
    x = resample_mono(data, sr, 24000)
    x = x - float(np.mean(x))
    # Gentle 80 Hz rumble cut so room HVAC / desk vibration is not cloned
    hp = Pedalboard([HighpassFilter(cutoff_frequency_hz=80.0)])
    x = hp(x, 24000)
    active = x[np.abs(x) > 0.008]
    rms = float(np.sqrt(np.mean(active ** 2))) if len(active) > 200 else float(np.sqrt(np.mean(x ** 2) + 1e-9))
    if rms > 1e-6:
        target = 10.0 ** (-20.0 / 20.0)
        x = x * min(8.0, target / rms)
    x = np.clip(x, -0.95, 0.95)
    out_24k_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_24k_path), x, 24000, subtype="PCM_16")
    return out_24k_path


def trim_with_breath_margins(x_48k: np.ndarray, thresh_db: float = -58.0, onset_ms: float = 90.0, release_ms: float = 135.0, fade_ms: float = 50.0) -> np.ndarray:
    win = int(0.015 * SR)
    if len(x_48k) <= win * 4:
        return x_48k
    thresh = 10.0 ** (thresh_db / 20.0)
    rms = np.sqrt(np.convolve(x_48k ** 2, np.ones(win, np.float32) / win, mode="same") + 1e-12)
    active = np.flatnonzero(rms > thresh)
    if len(active) == 0:
        return x_48k
    i0 = max(0, int(active[0]) - int(onset_ms * 0.001 * SR))
    i1 = min(len(x_48k), int(active[-1]) + int(release_ms * 0.001 * SR))
    out = x_48k[i0:i1].copy()
    fn = min(int(fade_ms * 0.001 * SR), len(out) // 4)
    if fn > 8:
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        out[:fn] *= fade
        out[-fn:] *= fade[::-1]
    return out


def dynamic_deess_48k(x: np.ndarray, thresh_db: float = -23.5, max_cut_db: float = 5.5) -> np.ndarray:
    sos = signal.butter(2, [5500.0, 9500.0], btype="bandpass", fs=SR, output="sos")
    sib = signal.sosfiltfilt(sos, x).astype(np.float32)
    rest = x - sib
    win = int(0.007 * SR)
    env_db = 20.0 * np.log10(np.sqrt(np.convolve(sib ** 2, np.ones(win, np.float32) / win, mode="same") + 1e-12) + 1e-8)
    cut_db = np.minimum(np.clip(env_db - thresh_db, 0.0, max_cut_db * 2.0) * 0.65, max_cut_db)
    return (rest + sib * (10.0 ** (-cut_db / 20.0))).astype(np.float32)


VOCAL_BOARD = Pedalboard([
    HighpassFilter(cutoff_frequency_hz=80.0),
    PeakFilter(cutoff_frequency_hz=155.0, gain_db=1.5, q=0.85),
    PeakFilter(cutoff_frequency_hz=3450.0, gain_db=-2.0, q=1.35),
    Compressor(threshold_db=-20.5, ratio=2.0, attack_ms=12.0, release_ms=110.0),
    Limiter(threshold_db=-1.5, release_ms=60.0),
])


def master_cue_48k(raw_audio: np.ndarray, orig_sr: int, target_speech_rms_db: float = -18.5) -> np.ndarray:
    x = resample_mono(raw_audio, orig_sr, SR)
    x = x - float(np.mean(x))
    x = trim_with_breath_margins(x)

    # Pre-level into compressor sweet spot (-20 dBFS active speech)
    act = x[np.abs(x) > 0.012]
    rms = float(np.sqrt(np.mean(act ** 2))) if len(act) > 200 else float(np.sqrt(np.mean(x ** 2) + 1e-9))
    if rms > 1e-6:
        x = x * ((10.0 ** (-20.0 / 20.0)) / rms)

    x = dynamic_deess_48k(x)
    x = VOCAL_BOARD(x, SR).astype(np.float32)

    # Match post-chain active speech level across all cues & voices
    act2 = x[np.abs(x) > 0.012]
    rms2 = float(np.sqrt(np.mean(act2 ** 2))) if len(act2) > 200 else float(np.sqrt(np.mean(x ** 2) + 1e-9))
    if rms2 > 1e-6:
        x = x * min(3.0, (10.0 ** (target_speech_rms_db / 20.0)) / rms2)
    x = Limiter(threshold_db=-1.5)(x, SR).astype(np.float32)
    # Re-apply gentle 35ms edge fades after gain/limiting so edges stay < -60 dBFS
    fn = min(int(0.035 * SR), len(x) // 5)
    if fn > 8:
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        x[:fn] *= fade
        x[-fn:] *= fade[::-1]
    return x


def boundary_max_db(x_48k: np.ndarray) -> float:
    n = min(int(0.020 * SR), len(x_48k) // 6)
    head = 20.0 * np.log10(float(np.sqrt(np.mean(x_48k[:n] ** 2) + 1e-12)))
    tail = 20.0 * np.log10(float(np.sqrt(np.mean(x_48k[-n:] ** 2) + 1e-12)))
    return max(head, tail)


def make_room_tone_48k(n_samples: int, level_db: float = -56.0, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n_samples, 2)).astype(np.float32)
    sos = signal.butter(2, [90.0, 1800.0], btype="bandpass", fs=SR, output="sos")
    tone = signal.sosfilt(sos, white, axis=0).astype(np.float32)
    rms = float(np.sqrt(np.mean(tone ** 2) + 1e-12))
    return tone * ((10.0 ** (level_db / 20.0)) / rms)


def two_pass_loudnorm(in_wav: Path, out_wav: Path, target_i: float = -14.0, target_tp: float = -1.5, target_lra: float = 11.0):
    """Run exact EBU R128 / ITU-R BS.1770-4 two-pass ffmpeg loudnorm to -14 LUFS and -1.5 dBTP."""
    p1 = subprocess.run([
        "ffmpeg", "-hide_banner", "-i", str(in_wav),
        "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    m = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", p1.stderr)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm pass 1 JSON from stderr:\n{p1.stderr[-600:]}")
    stats = json.loads(m.group(0))
    filt = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:linear=true:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}"
    )
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(in_wav),
        "-af", filt, "-ar", str(SR), "-ac", "2", str(out_wav),
    ], check=True)
    return stats
