"""1.F data gen A: XTTS-2 clones of ASVspoof TRAIN-split speakers (label: spoof).
RUN WITH TTS VENV. Harman + eval-split speakers NEVER used. Idempotent (skips existing,
rebuilds manifest from disk). Stochastic synthesis — assets pinned by sha256.
Usage: python training/data/gen_clones_train.py
"""
from __future__ import annotations

import os
os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_ENABLE_SYMLINKS"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from training.data.asvspoof_loader import (find_protocol_files, find_split_dir,  # noqa: E402
                                           locate_flac_dir, parse_protocol)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "finetune.yaml").read_text(encoding="utf-8"))["phase1f"]
    n_clones, seed = int(cfg["data"]["n_clones"]), int(cfg["seed"])
    out_dir = REPO_ROOT / cfg["paths"]["clone_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = [t.strip() for t in (REPO_ROOT / "configs" / "clone_train_texts.txt")
             .read_text(encoding="utf-8").splitlines() if t.strip()]

    root_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    root = (REPO_ROOT / root_cfg["asvspoof"]["root"]).resolve() / "LA"
    rows = [r for r in parse_protocol(find_protocol_files(root, "train"), "train")
            if r["label"] == "bonafide"]
    flac_dir = locate_flac_dir(find_split_dir(root, "train"))
    by_speaker: dict[str, list[str]] = {}
    for r in rows:
        by_speaker.setdefault(r["speaker"], []).append(r["utt_id"])
    speakers = sorted(s for s, u in by_speaker.items() if len(u) >= 3)
    print(f"eligible train bona speakers (>=3 utts): {len(speakers)}")
    if not speakers:
        return 2

    rng = random.Random(seed)
    import torch
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    ref_dir = out_dir / "_refs"
    ref_dir.mkdir(exist_ok=True)

    entries, generated, skipped = [], 0, 0
    for i in range(n_clones):
        out = out_dir / f"clone_{i:04d}.wav"
        spk = speakers[i % len(speakers)]
        if out.exists():
            skipped += 1
        else:
            utts = sorted(by_speaker[spk])
            ref_ids = rng.sample(utts, min(3, len(utts)))
            ys = []
            for uid in ref_ids:
                y, sr = sf.read(str(flac_dir / f"{uid}.flac"), dtype="float32")
                assert sr == 16000
                ys.append(y)
                ys.append(np.zeros(int(0.2 * 16000), dtype=np.float32))
            ref = np.concatenate(ys)[: int(10.0 * 16000)]
            ref_p = ref_dir / f"ref_{i:04d}.wav"
            sf.write(str(ref_p), ref, 16000, subtype="PCM_16")
            torch.manual_seed(seed + i)
            tmp = out_dir / f"_tmp_{i:04d}.wav"
            tts.tts_to_file(text=texts[i % len(texts)], speaker_wav=str(ref_p),
                            language="en", file_path=str(tmp))
            y, sr = sf.read(str(tmp), dtype="float32")
            import librosa
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="soxr_hq")
            sf.write(str(out), y16.astype(np.float32), 16000, subtype="PCM_16")
            tmp.unlink(missing_ok=True)
            ref_p.unlink(missing_ok=True)
            generated += 1
            if (i + 1) % 25 == 0:
                print(f"  clone {i + 1}/{n_clones} (gen {generated}, skip {skipped})", flush=True)
        entries.append({"path": str(out.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "label": "spoof", "group": "clone",
                        "source_speaker": spk, "text_idx": i % len(texts)})

    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "n": len(entries),
                "files_sha256": {e["path"]: sha256_file(REPO_ROOT / e["path"])
                                 for e in entries},
                "entries": entries}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True),
                                           encoding="utf-8")
    print(f"clones: generated={generated} skipped={skipped} total={len(entries)}")
    print(f"manifest -> {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
