"""edge/l2_prosody.py — L2 prosody scorer (XGBoost)."""
import numpy as np
import xgboost as xgb
import time
import os
import math
import json

# --- L2 calibration constants (SINGLE SOURCE OF TRUTH for cloud + edge) ---
L2_CENTER = 0.12
L2_SLOPE  = 30.0

_FALLBACK = None

def _load_fallback():
    global _FALLBACK
    if _FALLBACK is None:
        try:
            with open(os.path.join("configs", "l2_fallback.json")) as f:
                _FALLBACK = json.load(f)
        except Exception:
            _FALLBACK = {"enabled": False}
    return _FALLBACK

def fallback_active() -> bool:
    return bool(_load_fallback().get("enabled"))

_FN12 = ["f0_mean","f0_std","f0_p95","voiced_frac","energy_mean","energy_std",
         "pauses_per_sec","mean_pause_ms","syll_per_sec","jitter","shimmer","hnr"]

def _fallback_score(feats12):
    fb = _load_fallback()
    z = float(fb["bias"])
    for name, mu, sd, w in zip(fb["features"], fb["means"], fb["stds"], fb["weights"]):
        z += w * (float(feats12[_FN12.index(name)]) - mu) / (sd + 1e-9)
    return float(1.0 / (1.0 + math.exp(-z)))

def calibrate_l2(raw):
    """Raw score -> calibrated p_prosody. None passthrough.
    Fallback mode: already a probability -> passthrough."""
    if raw is None:
        return None
    if fallback_active():
        return float(min(max(raw, 0.0), 1.0))
    return float(1.0 / (1.0 + np.exp(-L2_SLOPE * (raw - L2_CENTER))))

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/l2_xgb.json")
_META_PATH = os.path.join(os.path.dirname(__file__), "../models/l2_meta.json")

_model = None
_meta = None


def _load_model():
    global _model, _meta
    if _model is None:
        import json
        _model = xgb.XGBClassifier()
        _model.load_model(MODEL_PATH)
        with open(_META_PATH) as f:
            _meta = json.load(f)
    return _model, _meta


def l2_score(chunk: np.ndarray):
    """RAW XGBoost P(spoof) as float, or None if the chunk must be skipped.
    CONTRACT: float | None. The calibration sigmoid lives in crimson_api.
    Telemetry is logged here, never returned."""
    from training.features.prosody_extract import extract_prosody_features

    t0 = time.time()
    try:
        feats = extract_prosody_features(chunk, sr=16000)
    except Exception as e:
        print(f"[L2] feature extraction failed: {e}")
        return None
    if feats is None:
        return None
    feats = np.asarray(feats, dtype=np.float32)
    if feats.size != 12 or not np.all(np.isfinite(feats)):
        return None
    if fallback_active():
        return _fallback_score(feats)
    mdl, meta = _load_model()
    try:
        prob = float(mdl.predict_proba(feats.reshape(1, -1))[0, 1])
    except Exception as e:
        print(f"[L2] predict failed: {e}")
        return None
    print(f"[L2] {(time.time()-t0)*1000:.0f}ms v={meta.get('dev_accuracy', '?')} raw={prob:.3f}")
    return prob
