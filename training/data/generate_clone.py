"""XTTS-2 clone generation (D1): real_you -> clone_you. FOUNDATION v1.2 Phase 1.
RUN WITH TTS VENV. Requires env HF_TOKEN (gated repo coqui/XTTS-v2, CPML)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    if not os.environ.get("HF_TOKEN"):
        print("BLOCK: HF_TOKEN not set. Human: accept CPML license at coqui/XTTS-v2, "
              "create a read token, export as HF_TOKEN.", file=sys.stderr)
        return 3
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))["clone_generator"]
    out_path = REPO_ROOT / "data" / "enrollment" / "clone_you.wav"
    if out_path.exists():
        print(f"BLOCK: {out_path} exists (asset pinned by sha256; regeneration = planner decision)",
              file=sys.stderr)
        return 2
    y, sr = sf.read(str(REPO_ROOT / "data" / "enrollment" / "real_you.wav"), dtype="float32")
    assert sr == 16000
    s0, s1 = [int(v * sr) for v in cfg["ref_slice_s"]]
    ref = REPO_ROOT / "data" / "enrollment" / "_clone_ref.wav"
    sf.write(str(ref), y[s0:s1], sr, subtype="PCM_16")
    text = (REPO_ROOT / cfg["text_config"]).read_text(encoding="utf-8").strip()

    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    tmp24 = REPO_ROOT / "data" / "enrollment" / "_clone_24k.wav"
    tts.tts_to_file(text=text, speaker_wav=str(ref), language="en", file_path=str(tmp24))
    y24, sr24 = sf.read(str(tmp24), dtype="float32")
    import librosa
    y16 = librosa.resample(y24, orig_sr=sr24, target_sr=16000, res_type="soxr_hq")
    sf.write(str(out_path), y16.astype(np.float32), 16000, subtype="PCM_16")
    for t in (ref, tmp24):
        t.unlink(missing_ok=True)

    yv, srv = sf.read(str(out_path), dtype="float32")
    peak = 20 * np.log10(float(np.max(np.abs(yv))) + 1e-12)
    rms = 20 * np.log10(float(np.sqrt(np.mean(np.square(yv)))) + 1e-12)
    side = {"model": cfg["model"], "revision": cfg.get("revision", "RESOLVE_AT_DOWNLOAD"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "text_config": cfg["text_config"], "ref_slice_s": cfg["ref_slice_s"],
            "sample_rate": srv, "duration_s": round(len(yv) / srv, 2),
            "peak_dbfs": round(peak, 2), "rms_dbfs": round(rms, 2),
            "sha256": sha256_file(out_path),
            "note": "XTTS sampling is stochastic; asset pinned by sha256. Regeneration = planner decision."}
    out_path.with_suffix(".stats.json").write_text(json.dumps(side, indent=2, sort_keys=True),
                                                   encoding="utf-8")
    print(json.dumps(side, indent=2))
    print("clone_you.wav: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())