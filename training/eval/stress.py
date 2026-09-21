"""stress_v1 / narrowband_v1 — errata v1.2 / AD-1.
Recipe: 16k -> 8k (soxr_hq) -> G.711-style mu-law 256-level round-trip -> 16k.
Eval role: stress_v1 (report-only EER). Training role: narrowband_v1 (MANDATORY in
any fine-tune, applied to BOTH classes). Single source of truth for the recipe."""
from __future__ import annotations

import numpy as np

MU = 255.0
_LOG1P_MU = float(np.log1p(MU))


def mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """Log-domain mu-law companding quantization, 256 levels. Version: mulaw256."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    sign = np.sign(x)
    comp = np.log1p(MU * np.abs(x)) / _LOG1P_MU
    q = np.round(comp * 127.0) / 127.0
    mag = (np.exp(q * _LOG1P_MU) - 1.0) / MU
    return (sign * mag).astype(np.float32)


def narrowband_v1(y: np.ndarray) -> np.ndarray:
    import librosa
    y = np.asarray(y, dtype=np.float32)
    y8 = librosa.resample(y, orig_sr=16000, target_sr=8000, res_type="soxr_hq")
    y8 = mulaw_roundtrip(y8)
    y16 = librosa.resample(y8.astype(np.float32), orig_sr=8000, target_sr=16000,
                           res_type="soxr_hq").astype(np.float32)
    if len(y16) != len(y):  # keep sample alignment
        y16 = np.resize(y16, len(y)) if len(y16) > len(y) else np.pad(y16, (0, len(y) - len(y16)))
    return y16.astype(np.float32)


def stress_v1(y: np.ndarray) -> np.ndarray:
    return narrowband_v1(y)  # same chain, eval-role name