"""
12-dim prosody feature extraction per FOUNDATION §3.2.
[f0_mean, f0_std, f0_p95, voiced_fraction, energy_mean, energy_std,
 pauses_per_sec, mean_pause_ms, syllables_per_sec, jitter, shimmer, hnr]

Tools: parselmouth (f0/jitter/shimmer/hnr), librosa (RMS energy, spectral flux).
"""
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call
import yaml
import os


def _load_constants():
    cfg_path = os.path.join(os.path.dirname(__file__), "../../configs/constants.yaml")
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


CONST = _load_constants()
SAMPLE_RATE = CONST["sample_rate"]


def extract_prosody_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract 12-dim prosody feature vector from an audio chunk.

    Args:
        audio: float32/float64 mono audio array
        sr: sample rate (default 16000)

    Returns:
        np.ndarray of shape (12,)
    """
    audio_f64 = audio.astype(np.float64)
    duration = len(audio_f64) / sr

    if duration < 0.05:
        return np.zeros(12, dtype=np.float32)

    snd = parselmouth.Sound(audio_f64, sampling_frequency=sr)
    pitch = call(snd, "To Pitch", 0.0, 75.0, 600.0)
    f0_values = pitch.selected_array['frequency']
    voiced_mask = f0_values > 0
    voiced_f0 = f0_values[voiced_mask]

    if len(voiced_f0) < 5:
        return None                                       # not enough voicing to measure prosody

    if len(voiced_f0) > 2:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_p95 = float(np.percentile(voiced_f0, 95))
        voiced_fraction = len(voiced_f0) / len(f0_values) if len(f0_values) > 0 else 0.0
    else:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_p95 = float(np.percentile(voiced_f0, 95))
        voiced_fraction = len(voiced_f0) / len(f0_values) if len(f0_values) > 0 else 0.0

    rms = librosa.feature.rms(y=audio_f64, frame_length=2048, hop_length=512)[0]
    energy_mean = float(np.mean(rms)) if len(rms) > 0 else 0.0
    energy_std = float(np.std(rms)) if len(rms) > 0 else 0.0

    pauses_per_sec, mean_pause_ms = _detect_pauses(audio_f64, sr, duration)

    syllables_per_sec = _count_syllables(audio_f64, sr, duration)

    jitter, shimmer, hnr = _voice_quality(snd)

    features = np.array([
        f0_mean, f0_std, f0_p95, voiced_fraction,
        energy_mean, energy_std,
        pauses_per_sec, mean_pause_ms,
        syllables_per_sec,
        jitter, shimmer, hnr
    ], dtype=np.float32)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


def _detect_pauses(audio: np.ndarray, sr: int, duration: float) -> tuple:
    """Detect pauses using energy thresholding."""
    if duration < 0.3:
        return 0.0, 0.0

    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

    if len(rms) == 0 or np.max(rms) < 1e-8:
        return 0.0, 0.0

    threshold = 0.15 * np.percentile(rms, 95)             # was np.max(rms)
    is_pause = rms < threshold

    pause_segments = []
    in_pause = False
    pause_start = 0

    for i, p in enumerate(is_pause):
        if p and not in_pause:
            in_pause = True
            pause_start = i
        elif not p and in_pause:
            in_pause = False
            pause_segments.append(i - pause_start)
    if in_pause:
        pause_segments.append(len(is_pause) - pause_start)

    min_pause_frames = max(1, int(0.1 / 0.010))
    pause_segments = [p for p in pause_segments if p >= min_pause_frames]

    pauses_per_sec = len(pause_segments) / duration if duration > 0 else 0.0
    mean_pause_ms = (np.mean(pause_segments) * 10.0) if pause_segments else 0.0

    return pauses_per_sec, mean_pause_ms


def _count_syllables(audio: np.ndarray, sr: int, duration: float) -> float:
    """Count syllables via spectral flux peak detection."""
    if duration < 0.3:
        return 0.0

    S = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
    if S.shape[1] < 3:
        return 0.0

    flux = np.sum(np.maximum(0, np.diff(S, axis=1)), axis=0)
    if len(flux) == 0 or np.max(flux) < 1e-8:
        return 0.0

    flux_norm = flux / np.max(flux)

    min_dist = max(1, int(0.1 * sr / 512))
    try:
        peaks, _ = librosa.util.peak_pick(
            flux_norm,
            pre_max=min_dist, post_max=min_dist,
            pre_avg=min_dist, post_avg=min_dist,
            delta=0.05, wait=min_dist
        )
        syllables_per_sec = len(peaks) / duration
    except Exception:
        syllables_per_sec = 0.0

    return syllables_per_sec


def _voice_quality(snd) -> tuple:
    """Compute jitter, shimmer, HNR via parselmouth."""
    try:
        point_process = call(snd, "To PointProcess (periodic, cc)", 75, 600)

        jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)

        jitter = 0.0 if not np.isfinite(jitter) else jitter
        shimmer = 0.0 if not np.isfinite(shimmer) else shimmer
        hnr = 0.0 if not np.isfinite(hnr) else hnr

    except Exception:
        jitter, shimmer, hnr = 0.0, 0.0, 0.0

    return jitter, shimmer, hnr
