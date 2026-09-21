"""1.F.3c — precompute AST features (fp16 shards) for 1.F train/dev/holdout.
Production-exact semantics: features per 3 s crop via edge.chunker.make_chunks +
per-crop fe normalization (NOT utterance-level). Variants: clean + narrowband_v1 (AD-1).
Idempotent; --force rebuilds. Usage: python scripts/precompute_features.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from edge.chunker import make_chunks               # noqa: E402
from training.eval.stress import narrowband_v1     # noqa: E402

FE_TIME_STEPS = 1024  # AST fe fixed time dim for 3 s @ 16kHz


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fe_crop(fe, y: np.ndarray) -> np.ndarray:
    inputs = fe([y], sampling_rate=16000, return_tensors="np")
    arr = np.asarray(inputs["input_values"], dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0, 0]   # (1, 1, time, bins) -> (time, bins)
    elif arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]  # (1, time, bins) -> (time, bins)
        else:
            raise ValueError(f"fe_crop only handles single audio, got batch {arr.shape[0]}")
    arr = arr.transpose(-1, -2)  # (time, bins) -> (bins, time)
    t = arr.shape[-1]
    if t >= FE_TIME_STEPS:
        arr = arr[..., :FE_TIME_STEPS]
    else:
        arr = np.pad(arr, ((0, 0), (0, FE_TIME_STEPS - t)))
    return arr.astype(np.float16)


def n_chunks(n_samples: int) -> int:
    CHUNK_SAMPLES = 48000
    HOP_SAMPLES = 24000
    if n_samples <= CHUNK_SAMPLES:
        return 1
    rem = (n_samples - CHUNK_SAMPLES) % HOP_SAMPLES
    return 1 + (n_samples - CHUNK_SAMPLES) // HOP_SAMPLES + (1 if rem else 0)


def build_sources():
    """Return (train_sources, dev_sources, holdout_sources)."""
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "finetune.yaml").read_text(encoding="utf-8"))["phase1f"]
    d = cfg["data"]
    root_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    root = (REPO_ROOT / root_cfg["asvspoof"]["root"]).resolve() / "LA"
    from training.data.asvspoof_loader import (find_protocol_files, find_split_dir,
                                               locate_flac_dir, parse_protocol)
    rows = parse_protocol(find_protocol_files(root, "train"), "train")
    flac_dir = locate_flac_dir(find_split_dir(root, "train"))
    rng = random.Random(int(cfg["seed"]))
    bona = sorted(r["utt_id"] for r in rows if r["label"] == "bonafide")
    spoof = sorted(r["utt_id"] for r in rows if r["label"] == "spoof")
    core = [{"path": str(flac_dir / f"{u}.flac"), "label": "bonafide", "group": "core", "utt": u}
            for u in rng.sample(bona, int(d["core_bona"]))]
    core += [{"path": str(flac_dir / f"{u}.flac"), "label": "spoof", "group": "core", "utt": u}
             for u in rng.sample(spoof, int(d["core_spoof"]))]

    ch = json.loads((REPO_ROOT / cfg["paths"]["channel_dir"] / "manifest.json")
                    .read_text(encoding="utf-8"))["entries"]
    ch_train = [{"path": str(REPO_ROOT / e["path"]), "label": e["label"],
                 "group": e["group"], "utt": e["source_utt"]}
                for e in ch if e["group"] != "channel_bona_holdout"]
    holdout = [{"path": str(REPO_ROOT / e["path"]), "label": e["label"],
                "group": e["group"], "utt": e["source_utt"]}
               for e in ch if e["group"] == "channel_bona_holdout"]

    cl = json.loads((REPO_ROOT / cfg["paths"]["clone_dir"] / "manifest.json")
                    .read_text(encoding="utf-8"))["entries"]
    clones = [{"path": str(REPO_ROOT / e["path"]), "label": "spoof", "group": e["group"],
               "utt": Path(e["path"]).stem} for e in cl]

    drows = parse_protocol(find_protocol_files(root, "dev"), "dev")
    dflac = locate_flac_dir(find_split_dir(root, "dev"))
    dbona = sorted(r["utt_id"] for r in drows if r["label"] == "bonafide")
    dspoof = sorted(r["utt_id"] for r in drows if r["label"] == "spoof")
    n = int(cfg["eval"]["dev_subsample"])
    nb = n * len(dbona) // (len(dbona) + len(dspoof))
    drng = random.Random(int(cfg["eval"]["dev_seed"]))
    lab = {r["utt_id"]: r["label"] for r in drows}
    dev = [{"path": str(dflac / f"{u}.flac"), "label": lab[u], "group": "dev", "utt": u}
           for u in drng.sample(dbona, nb) + drng.sample(dspoof, n - nb)]
    return core + ch_train + clones, dev, holdout


def fill_shard(name: str, sources: list[dict], fe, variants: tuple[str, ...]) -> dict:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "finetune.yaml").read_text(encoding="utf-8"))["phase1f"]
    cache = REPO_ROOT / cfg["paths"]["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    npy = cache / f"feat_{name}.npy"
    man = cache / f"feat_{name}.json"
    if npy.exists() and man.exists():
        print(f"[{name}] exists, skipping (use --force)")
        return json.loads(man.read_text(encoding="utf-8"))

    counts = []
    for s in sources:
        info = sf.info(s["path"])
        counts.append(n_chunks(int(info.frames)))
    total = sum(counts) * len(variants)
    rows, mem = [], None
    if total > 0:
        mem = np.lib.format.open_memmap(str(npy), mode="w+", dtype=np.float16,
                                        shape=(total, 128, FE_TIME_STEPS))
    k, t0 = 0, time.perf_counter()
    for s, nc in zip(sources, counts):
        y, sr = sf.read(s["path"], dtype="float32")
        if sr != 16000:
            raise ValueError(f"{s['path']}: sr {sr} != 16000")
        for ci, chunk in enumerate(make_chunks(y)):
            for v in variants:
                wave = narrowband_v1(chunk) if v == "narrowband_v1" else chunk
                mem[k] = fe_crop(fe, wave)
                rows.append({"shard_idx": k, "label": s["label"], "group": s["group"],
                             "utt": s["utt"], "chunk": ci, "variant": v,
                             "src": str(Path(s["path"]).relative_to(REPO_ROOT)).replace("\\", "/")})
                k += 1
        if k % 2000 < len(variants) * 2 or k == total:
            el = time.perf_counter() - t0
            print(f"  [{name}] {k}/{total} rows ({el:.0f}s elapsed)", flush=True)
    if mem is not None:
        mem.flush()
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(),
                "shard": str(npy.relative_to(REPO_ROOT)).replace("\\", "/"),
                "shape": [total, 128, FE_TIME_STEPS], "dtype": "float16",
                "variants": list(variants), "n_rows": total,
                "sha256": sha256_file(npy), "rows": rows}
    man.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[{name}] {total} rows -> {npy.name} sha={manifest['sha256'][:16]}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    pinned = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))["l1"]["pinned"]
    from transformers import AutoFeatureExtractor
    kw = {"revision": pinned["revision"]} if pinned.get("revision") else {}
    fe = AutoFeatureExtractor.from_pretrained(pinned["model_id"], **kw)

    train_src, dev_src, hold_src = build_sources()
    print(f"sources: train={len(train_src)} dev={len(dev_src)} holdout={len(hold_src)}")
    if args.force:
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "finetune.yaml").read_text(encoding="utf-8"))["phase1f"]
        for n in ("train", "dev", "holdout"):
            p = REPO_ROOT / cfg["paths"]["cache_dir"]
            (p / f"feat_{n}.npy").unlink(missing_ok=True)
            (p / f"feat_{n}.json").unlink(missing_ok=True)
    fill_shard("train", train_src, fe, ("clean", "narrowband_v1"))
    fill_shard("dev", dev_src, fe, ("clean",))
    fill_shard("holdout", hold_src, fe, ("clean",))
    print("precompute: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
