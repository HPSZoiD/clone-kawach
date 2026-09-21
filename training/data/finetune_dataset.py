"""1.F dataset: manifest-driven, production-mirroring 3 s crops (zero-pad at END, like
edge.chunker), on-the-fly narrowband_v1 (AD-1, both classes), duplication oversampling."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from contracts.constants import CHUNK_SAMPLES
from training.eval.stress import narrowband_v1

REPO = Path(__file__).resolve().parents[2]


def resolve_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO / p


def load_rows(path: str | Path) -> list[dict]:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return m["entries"] if isinstance(m, dict) else m


def random_crop(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Single 3 s window with production chunker semantics: zero-pad at the end when short."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) <= CHUNK_SAMPLES:
        out = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        out[: len(y)] = y
        return out
    s = int(rng.integers(0, len(y) - CHUNK_SAMPLES + 1))
    return y[s: s + CHUNK_SAMPLES].copy()


def expand_rows(rows: list[dict], factors: dict) -> list[dict]:
    out: list[dict] = []
    for r in rows:
        out.extend([r] * int(factors.get(r.get("group", "core"), 1)))
    return out


class FinetuneDataset:
    def __init__(self, rows: list[dict], spoof_idx: int, other_idx: int,
                 narrowband_p: float = 0.0, seed: int = 0):
        self.rows = rows
        self.spoof_idx = int(spoof_idx)
        self.other_idx = int(other_idx)
        self.p = float(narrowband_p)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        y, sr = sf.read(str(resolve_path(r["path"])), dtype="float32")
        if sr != 16000:
            raise ValueError(f"{r['path']}: expected 16 kHz, got {sr}")
        y = random_crop(y, self.rng)
        if self.p > 0 and self.rng.random() < self.p:
            y = narrowband_v1(y)
        return {"wave": y, "label": self.spoof_idx if r["label"] == "spoof" else self.other_idx}
