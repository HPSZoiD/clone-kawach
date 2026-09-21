#!/usr/bin/env python3
"""ASVspoof 2019 LA dataset loader + gate.

Dataset: https://datashare.ed.ac.uk/handle/10283/3336
LA.zip (7.1 GB, MD5: 30c98f11d8b2bc21f2c257bfd78bb5c5)
Extracted under data/asvspoof2019/LA/
  ASVspoof2019_LA_train/   → 25,380 flac
  ASVspoof2019_LA_dev/      → 24,844 flac
  ASVspoof2019_LA_eval/     → 71,237 flac
  ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train,dev,eval}.trl.txt
"""
import hashlib
import json
import sys
import argparse
from pathlib import Path

SAMPLE_RATE = 16000
DATA_ROOT = Path(__file__).parent.parent.parent / "data" / "asvspoof2019"
LA_ROOT = DATA_ROOT / "LA"

PROTOCOLS = {
    "train": LA_ROOT / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt",
    "dev":   LA_ROOT / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval":  LA_ROOT / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt",
}

SPLIT_DIRS = {
    "train": LA_ROOT / "ASVspoof2019_LA_train" / "flac",
    "dev":   LA_ROOT / "ASVspoof2019_LA_dev" / "flac",
    "eval":  LA_ROOT / "ASVspoof2019_LA_eval" / "flac",
}

EXPECTED_TOTALS = {
    "train": 25380,
    "dev":   24844,
    "eval":  71237,
}

PROBLEMATIC_SAMPLE_RATES = {8000, 22050, 48000, 96000}


def find_split_dir(la_root: Path, split: str) -> Path:
    return {
        "train": la_root / "ASVspoof2019_LA_train",
        "dev":   la_root / "ASVspoof2019_LA_dev",
        "eval":  la_root / "ASVspoof2019_LA_eval",
    }[split]


def locate_flac_dir(split_path: Path) -> Path:
    sub = split_path / "flac"
    return sub if sub.exists() else split_path


def find_protocol_files(la_root: Path, split: str):
    return {
        "train": la_root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt",
        "dev":   la_root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt",
        "eval":  la_root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt",
    }[split]


def parse_protocol(protocol_path: Path, split: str):
    prefix_map = {"train": "LA_T", "dev": "LA_D", "eval": "LA_E"}
    expected_prefix = prefix_map[split]
    rows = []
    for line in protocol_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        utt_id = parts[1]
        if not utt_id.startswith(expected_prefix):
            raise ValueError(f"Wrong split prefix for {split}: {utt_id!r} does not start with {expected_prefix!r}")
        label = parts[-1]
        system_id = "-" if label == "bonafide" else (parts[3] if len(parts) > 3 else "-")
        rows.append({"utt_id": utt_id, "speaker": parts[0], "label": label, "is_bona": label == "bonafide", "split": split, "system_id": system_id})
    return rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(split: str, sample_limit: int | None = None, strict: bool = False):
    protocol = PROTOCOLS[split]
    audio_dir = SPLIT_DIRS[split]

    bona_count = 0
    spoof_count = 0
    missing_flac = 0
    spot_bad_sr = 0
    manifest = []
    problems = []
    spoof_per_system = {}

    lines = protocol.read_text().strip().splitlines()
    if sample_limit:
        lines = lines[:sample_limit]

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        file_id = parts[1]
        label = parts[-1]
        is_bona = label == "bonafide"

        system = parts[3] if len(parts) > 3 and parts[3] != "-" else None

        flac_path = audio_dir / f"{file_id}.flac"
        if not flac_path.exists():
            missing_flac += 1
            continue

        try:
            import soundfile as sf
            info = sf.info(flac_path)
            sr = info.samplerate
            if sr in PROBLEMATIC_SAMPLE_RATES:
                spot_bad_sr += 1
        except Exception:
            spot_bad_sr += 1

        entry = {
            "path": str(flac_path),
            "file_id": file_id,
            "label": label,
            "is_bona": is_bona,
            "split": split,
        }
        manifest.append(entry)

        if is_bona:
            bona_count += 1
        else:
            spoof_count += 1
            if system and split == "eval":
                spoof_per_system[system] = spoof_per_system.get(system, 0) + 1

    total = len(manifest)
    exp_total = EXPECTED_TOTALS[split]
    slack = max(50, int(exp_total * 0.001))
    delta_total = abs(total - exp_total)

    if strict and delta_total > slack:
        problems.append(
            f"{split}: total={total} expected={exp_total} delta={delta_total} slack={slack}"
        )

    if split == "eval" and total > 200_000:
        problems.append(
            f"{split}: HARD STOP 2021 - total={total} is the ~600k signature of "
            "ASVspoof2021 LA; the FOUNDATION gate dataset is ASVspoof2019 LA. "
            "Wrong archive downloaded. Do not proceed.")

    print(f"\n{'='*60}")
    print(f"Split: {split.upper()}")
    print(f"  total:    {total}")
    print(f"  bona:     {bona_count}")
    print(f"  spoof:    {spoof_count}")
    print(f"  expected: {exp_total}")
    print(f"  delta:    {delta_total} (slack={slack})")
    print(f"  missing_flac: {missing_flac}")
    print(f"  spot_bad_sr:  {spot_bad_sr}")
    if spoof_per_system:
        for sys_name in sorted(spoof_per_system):
            print(f"  system {sys_name}: {spoof_per_system[sys_name]}")
    if problems:
        for p in problems:
            print(f"  PROBLEM: {p}")
    print(f"{'='*60}")

    return manifest, problems, spoof_per_system


def main():
    parser = argparse.ArgumentParser(description="ASVspoof 2019 LA loader + gate")
    parser.add_argument("--strict", action="store_true", help="Fail if counts don't match expected")
    parser.add_argument("--sample", type=int, metavar="N", help="Sample N entries per split")
    parser.add_argument("--split", choices=["train", "dev", "eval"], help="Run specific split only")
    args = parser.parse_args()

    all_manifest = {}
    all_problems = []

    splits = [args.split] if args.split else ["train", "dev", "eval"]

    for split in splits:
        manifest, problems, spoof_per_system = load_split(split, sample_limit=args.sample, strict=args.strict)
        all_manifest[split] = manifest
        all_problems.extend(problems)

    manifest_dir = DATA_ROOT / "manifests"
    manifest_dir.mkdir(exist_ok=True)
    manifest_path = manifest_dir / "asvspoof2019_la.json"

    manifest_id = sha256(manifest_path)[:12] if manifest_path.exists() else "uninit"

    output = {
        "id": manifest_id,
        "dataset": "ASVspoof2019_LA",
        "sample_rate": SAMPLE_RATE,
        "splits": {s: {"count": len(m)} for s, m in all_manifest.items()},
        "manifest": all_manifest,
    }
    if spoof_per_system:
        output["splits"]["eval"]["spoof_per_system"] = spoof_per_system

    with open(manifest_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nManifest written: {manifest_path}")
    print(f"Manifest id: {manifest_id}")

    if all_problems:
        print("\nPROBLEMS FOUND:")
        for p in all_problems:
            print(f"  {p}")
        sys.exit(1)
    else:
        print("\nAll checks passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
