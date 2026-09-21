"""Stratified seed-42 10k eval subsample (D2). Writes data/manifests/eval_subsample_seed42.json.
Usage: python -m training.data.subsample"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from training.data.asvspoof_loader import (find_protocol_files, find_split_dir,  # noqa: E402
                                           locate_flac_dir, parse_protocol)


def main() -> int:
    gate = yaml.safe_load((REPO_ROOT / "configs" / "gate.yaml").read_text(encoding="utf-8"))["phase1_gate"]
    root_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    root = (REPO_ROOT / root_cfg["asvspoof"]["root"]).resolve() / "LA"
    size, seed = int(gate["subsample"]["size"]), int(gate["subsample"]["seed"])

    proto = find_protocol_files(root, "eval")
    rows = parse_protocol(proto, "eval")
    flac_dir = locate_flac_dir(find_split_dir(root, "eval"))
    bona = sorted(r["utt_id"] for r in rows if r["label"] == "bonafide")
    spoof = sorted(r["utt_id"] for r in rows if r["label"] == "spoof")
    by_id = {r["utt_id"]: r for r in rows}

    n_bona = size * len(bona) // (len(bona) + len(spoof))
    n_spoof = size - n_bona
    rng = random.Random(seed)
    picked_bona = rng.sample(bona, n_bona)
    picked_spoof = rng.sample(spoof, n_spoof)
    entries = []
    for uid in picked_bona + picked_spoof:
        p = flac_dir / f"{uid}.flac"
        if not p.exists():
            print(f"FAIL: missing flac {p}", file=sys.stderr)
            return 2
        entries.append({"utt_id": uid, "label": by_id[uid]["label"],
                        "system_id": by_id[uid]["system_id"],
                        "flac_path": str(p.relative_to(REPO_ROOT)).replace("\\", "/")})
    entries.sort(key=lambda e: e["utt_id"])
    canon = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    manifest = {"id": uuid.uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(),
                "split": "eval", "seed": seed, "size": size,
                "n_bona": n_bona, "n_spoof": n_spoof,
                "entries": entries, "entries_sha256": hashlib.sha256(canon.encode()).hexdigest()}
    out = REPO_ROOT / "data" / "manifests" / "eval_subsample_seed42.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"subsample: n={size} bona={n_bona} spoof={n_spoof} seed={seed}")
    print(f"manifest -> {out} (entries_sha256={manifest['entries_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())