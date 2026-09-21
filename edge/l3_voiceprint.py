"""ECAPA-TDNN voiceprint — FOUNDATION §2/§10. l3_embed -> (192,) L2-normed.
Enrollment = mean of per-chunk embeddings, L2-normed. Budget <100 ms/chunk."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

_CLASSIFIER = None


def _get_classifier():
    global _CLASSIFIER
    if _CLASSIFIER is None:
        from speechbrain.inference.speaker import EncoderClassifier
        # Use local HF cache snapshot to avoid symlink issues on Windows
        from huggingface_hub import snapshot_download
        local_path = snapshot_download("speechbrain/spkrec-ecapa-voxceleb",
                                       allow_patterns=["*.yaml", "*.ckpt", "*.json"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _CLASSIFIER = EncoderClassifier.from_hparams(
            source=local_path,
            run_opts={"device": device})
    return _CLASSIFIER


def l3_embed(chunk: np.ndarray) -> np.ndarray | None:
    chunk = np.asarray(chunk, dtype=np.float32)
    # BUG-15: gate by RMS — silent chunks produce garbage embeddings
    if float(np.sqrt(np.mean(chunk ** 2))) < 1e-4:
        return None
    wav = torch.from_numpy(chunk).unsqueeze(0)
    with torch.inference_mode():
        emb = _get_classifier().encode_batch(wav).squeeze(0).squeeze(0).cpu().numpy()
    n = float(np.linalg.norm(emb))
    return (emb / max(n, 1e-12)).astype(np.float32)


def enroll_from_wav(y: np.ndarray) -> np.ndarray:
    """Enroll from a full waveform by chunking into 3s segments and averaging embeddings."""
    import yaml
    with open(REPO_ROOT / "configs/constants.yaml") as f:
        cfg = yaml.safe_load(f)
    chunk_samples = cfg["chunk_samples"]
    hop_samples = cfg["hop_samples"]

    embs = []
    i = 0
    while i + chunk_samples <= len(y):
        chunk = y[i:i + chunk_samples]
        embs.append(l3_embed(chunk))
        i += hop_samples

    if not embs:
        embs = [l3_embed(y[:chunk_samples])]

    m = np.mean(embs, axis=0)
    n = float(np.linalg.norm(m))
    return (m / max(n, 1e-12)).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


class IdentityTracker:
    """BUG-14/16/17: Identity tracker with exact sum accumulation, MIN_EMB, clipped cosine."""
    MIN_EMB = 3
    def __init__(self):
        self.n = 0
        self.sum = None

    def update(self, emb: np.ndarray, speech_ratio: float = 1.0) -> float | None:
        if emb is None:
            return None
        if speech_ratio is not None and speech_ratio < 0.3:
            return None                  # don't embed near-silent chunks (BUG-15)

        sim = None
        if self.n >= self.MIN_EMB:
            mean_dir = self.sum / max(np.linalg.norm(self.sum), 1e-12)
            sim = float(np.clip(np.dot(mean_dir, emb), 0.0, 1.0))
        self.sum = emb.copy() if self.sum is None else self.sum + emb
        self.n += 1
        return sim