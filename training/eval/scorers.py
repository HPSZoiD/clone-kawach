"""L1 scorer registry v2 — HF + local (fine-tuned) scorers. FOUNDATION §0.4: every scorer
exposes .version. Deterministic gate numbers: fp32, batch=1, inference_mode."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

SPOOF_HINTS = ("spoof", "fake", "synth", "attack", "deepfake", "fraud")


def _auto_orientation(id2label: dict) -> int:
    hits = [i for i, lab in id2label.items() if any(h in str(lab).lower() for h in SPOOF_HINTS)]
    if len(hits) == 1:
        return int(hits[0])
    raise RuntimeError(f"orientation unresolved from id2label={id2label}; pass spoof_idx")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class BaseScorer:
    def __init__(self, model_id: str, revision, fe, model, device: str, spoof_idx):
        import torch
        self._torch = torch
        self.model_id, self.revision = model_id, revision
        self.fe, self.model, self.device = fe, model, device
        self.id2label = dict(model.config.id2label)
        self.spoof_idx = int(spoof_idx) if spoof_idx is not None else _auto_orientation(self.id2label)

    def score(self, wave: np.ndarray) -> float:
        inputs = self.fe(np.asarray(wave, dtype=np.float32), sampling_rate=16000,
                         return_tensors="pt")
        with self._torch.inference_mode():
            logits = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).logits
        p = self._torch.softmax(logits.float(), dim=-1)[0]
        return float(p[self.spoof_idx].item())


class HFClassificationScorer(BaseScorer):
    def __init__(self, model_id: str, revision=None, spoof_idx=None, device="cuda"):
        from huggingface_hub import model_info
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        kw = {"revision": revision} if revision else {}
        fe = AutoFeatureExtractor.from_pretrained(model_id, **kw)
        model = AutoModelForAudioClassification.from_pretrained(model_id, **kw).to(device).eval()
        super().__init__(model_id, revision or model_info(model_id).sha, fe, model, device, spoof_idx)
        self.version = f"{model_id}@{self.revision[:12]}"


class LocalScorer(BaseScorer):
    def __init__(self, path: str, spoof_idx=None, device="cuda"):
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        p = Path(path)
        if not p.is_dir():
            p = REPO / path
        fe = AutoFeatureExtractor.from_pretrained(str(p))
        model = AutoModelForAudioClassification.from_pretrained(str(p)).to(device).eval()
        wfile = next((p / n for n in ("model.safetensors", "pytorch_model.bin")
                      if (p / n).exists()), None)
        if wfile is None:
            raise FileNotFoundError(f"no weights file in {p}")
        super().__init__(str(p), None, fe, model, device, spoof_idx)
        self.version = f"local:{wfile.name}@{_sha256_file(wfile)[:12]}"


def resolve_sel() -> dict:
    """Default selection: configs/models.yaml l1.active -> 'pinned' | 'finetuned'."""
    import yaml
    l1 = yaml.safe_load((REPO / "configs" / "models.yaml").read_text(encoding="utf-8"))["l1"]
    sel = l1.get(l1.get("active", "pinned")) or l1["pinned"]
    if "model_id" in sel:
        return {"model_id": sel["model_id"], "revision": sel.get("revision"),
                "spoof_idx": sel.get("spoof_idx")}
    return {"path": sel["path"], "spoof_idx": sel.get("spoof_idx")}


def load_scorer(sel: dict, device: str = "cuda"):
    if "path" in sel:
        return LocalScorer(sel["path"], spoof_idx=sel.get("spoof_idx"), device=device)
    return HFClassificationScorer(sel["model_id"], revision=sel.get("revision"),
                                  spoof_idx=sel.get("spoof_idx"), device=device)
