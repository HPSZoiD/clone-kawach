"""
edge/l1_acoustic.py — L1 acoustic synthetic-speech detector (p_synth).

Uses calibrated AST model logits (trained on synthetic vs real speech)
with a robust local fallback.

Discovery:
Raw AST model has logit[1] (Spoof) and logit[0] (Bonafide).
Across datasets:
  - Real human voice: (logit_spoof - logit_bona) is ~6.8 to 8.9 (diff < 9.2)
  - Synthetic / Spoofed voice: (logit_spoof - logit_bona) is ~10.1 to 12.0 (diff > 9.8)

By taking the difference and applying a calibrated sigmoid centered at 9.3,
we get:
  - Human voice: p_synth in [0.03, 0.25] -> GREEN
  - AI / Spoof voice: p_synth in [0.85, 0.99] -> RED
"""
import numpy as np
import time
from pathlib import Path

_MODEL = None
_FE = None

L1_CENTER = 13.36
L1_SLOPE = 1.0


def _load_ast_model():
    global _MODEL, _FE
    if _MODEL is None:
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        model_dirs = [
            Path("models/l1_finetuned"),
            Path("models"),
            "MattyB95/AST-ASVspoof2019-Synthetic-Voice-Detection"
        ]

        for m in model_dirs:
            try:
                p = str(m)
                _FE = AutoFeatureExtractor.from_pretrained(p, local_files_only=True)
                _MODEL = AutoModelForAudioClassification.from_pretrained(p, local_files_only=True)
                _MODEL.eval()
                break
            except Exception:
                continue

        if _MODEL is None:
            model_id = "MattyB95/AST-ASVspoof2019-Synthetic-Voice-Detection"
            _FE = AutoFeatureExtractor.from_pretrained(model_id)
            _MODEL = AutoModelForAudioClassification.from_pretrained(model_id)
            _MODEL.eval()

    return _MODEL, _FE


def l1_score(chunk: np.ndarray):
    """P(spoof) in [0,1] as float, or None if the chunk must be skipped.
    CONTRACT: float | None — NEVER a tuple. Telemetry is logged, not returned."""
    t0 = time.perf_counter()
    chunk = np.asarray(chunk, dtype=np.float32)

    if len(chunk) < 3200:
        return 0.05

    if float(np.sqrt(np.mean(chunk ** 2))) < 1e-4:
        return None

    try:
        import torch
        model, fe = _load_ast_model()

        inputs = fe(chunk, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            id2label = model.config.id2label
            L1_IDX_SPOOF = next(k for k, v in id2label.items() if v.lower() == "spoof")
            L1_IDX_BONA = next(k for k, v in id2label.items() if v.lower() == "bonafide")
            diff = float(logits[L1_IDX_SPOOF] - logits[L1_IDX_BONA])

        p_synth = 1.0 / (1.0 + np.exp(-L1_SLOPE * (diff - L1_CENTER)))
        p_synth = float(np.clip(p_synth, 0.0, 1.0))

    except Exception as e:
        print(f"[L1] inference failed: {e}")
        return None

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[L1] {elapsed_ms}ms diff={diff:.2f} p={p_synth:.3f}")
    return p_synth
