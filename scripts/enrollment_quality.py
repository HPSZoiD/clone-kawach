"""Enrollment audio quality: direct SNR measurement + optional documented gain.

Adjudicates the real_you.wav RMS deviation (planner, Phase 0): the level gate stays
at -30 dBFS; low-gain audio is accepted only if measured SNR is adequate, then fixed
with one digital gain (archived raw, logged in sidecar). Gate is never relaxed.

Usage (repo root):
    python scripts/enrollment_quality.py            # diagnose
    python scripts/enrollment_quality.py --fix      # diagnose + normalize (only if SNR passes)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.data.record_enrollment import dbfs, load_cfg, validate  # noqa: E402


def frame_db(y: np.ndarray, sr: int, win_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    win = int(round(sr * win_ms / 1000.0))
    hop = int(round(sr * hop_ms / 1000.0))
    if len(y) < win:
        raise ValueError(f"audio too short for {win_ms} ms frames")
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop]
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return 20.0 * np.log10(rms + 1e-12)


def diagnose(y: np.ndarray, sr: int, snr_min: float) -> dict:
    db = frame_db(np.asarray(y, dtype=np.float64), sr)
    p5, p10, p50, p75, p95 = (float(np.percentile(db, q)) for q in (5, 10, 50, 75, 95))
    snr = p75 - p5
    verdict = "ACCEPT" if snr >= snr_min else ("BORDERLINE" if snr >= 15.0 else "RE-RECORD")
    return {"frame_db_pct": {"p5": round(p5, 2), "p10": round(p10, 2), "p50": round(p50, 2),
                             "p75": round(p75, 2), "p95": round(p95, 2)},
            "snr_db": round(snr, 2), "snr_min": snr_min, "verdict": verdict}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="real_you.wav SNR adjudication")
    ap.add_argument("--fix", action="store_true", help="apply documented gain if SNR passes")
    ap.add_argument("--path", default=None, help="default: configs enrollment.out_path")
    args = ap.parse_args(argv)

    cfg = load_cfg()
    path = Path(args.path) if args.path else REPO_ROOT / cfg["out_path"]
    y, sr = sf.read(str(path), dtype="float32")
    if sr != 16000:
        print(f"FAIL: expected 16 kHz, got {sr}", file=sys.stderr)
        return 2

    d = diagnose(y, sr, float(cfg.get("snr_min", 20.0)))
    peak_db, rms_db = dbfs(y)
    print(json.dumps({"file": str(path), "rms_dbfs": round(rms_db, 2),
                      "peak_dbfs": round(peak_db, 2), **d}, indent=2))

    if d["verdict"] != "ACCEPT":
        print(f"\nVERDICT: {d['verdict']} (snr {d['snr_db']} dB). "
              + ("STOP and report to planner." if d["verdict"] == "BORDERLINE"
                 else "Re-record per planner protocol."))
        return 3 if d["verdict"] == "BORDERLINE" else 1
    if not args.fix:
        print("\nVERDICT: ACCEPT (diagnose-only; run --fix to normalize level)")
        return 0

    target_rms = float(cfg.get("rms_target_dbfs", -23.0))
    ceiling = float(cfg.get("peak_ceiling_dbfs", -4.0))
    gain_db = min(target_rms - rms_db, ceiling - peak_db)
    if gain_db <= 1.0:
        print(f"\nno gain needed (computed {gain_db:.2f} dB)")
        return 0

    raw = path.with_name(path.stem + "_raw" + path.suffix)
    raw_side = path.with_name(path.stem + "_raw.stats.json")
    side = path.with_suffix(".stats.json")
    if raw.exists():
        print(f"FAIL: archive already exists: {raw}", file=sys.stderr)
        return 2
    shutil.copy2(path, raw)
    if side.exists():
        shutil.copy2(side, raw_side)

    g = 10.0 ** (gain_db / 20.0)
    y2 = np.clip(np.asarray(y, dtype=np.float64) * g, -1.0, 1.0).astype(np.float32)
    sf.write(str(path), y2, sr, subtype="PCM_16")

    y3, sr3 = sf.read(str(path), dtype="float32")
    failures, stats = validate(y3, sr3, cfg)
    d2 = diagnose(y3, sr3, float(cfg.get("snr_min", 20.0)))
    record = {"id": side.stem, "updated_at": datetime.now(timezone.utc).isoformat(),
              "normalization": {"applied": True, "gain_db": round(gain_db, 2),
                                "archived_raw": str(raw),
                                "reason": "low mic gain; SNR adjudicated ACCEPT"},
              "stats": stats, "diagnostics": d2, "pass": not failures}
    side.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    print(f"\ngain +{gain_db:.2f} dB -> {path}\nraw archived -> {raw}")
    print(json.dumps({"stats": stats, "diagnostics": d2}, indent=2))
    print("RESULT:", "PASS" if not failures else f"FAIL {failures}")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
