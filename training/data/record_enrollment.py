"""Record + validate real_you.wav — FOUNDATION v1.0 Phase 0 (L3 enrollment & clone source).

Usage:
    python training/data/record_enrollment.py --list-devices
    python training/data/record_enrollment.py --duration 70
    python training/data/record_enrollment.py --validate-only data/enrollment/real_you.wav
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.constants import SAMPLE_RATE  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "data.yaml"

READING_PROMPT = (
    "Read any comfortable text (book, article) at your NATURAL pace and volume.\n"
    "Keep speaking until the timer ends; no long pauses.\n"
    "Quiet room, mic ~20-30 cm away, OS noise-suppression DISABLED."
)


def load_cfg() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["enrollment"]


def dbfs(y: np.ndarray) -> tuple[float, float]:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
    return 20.0 * np.log10(peak + 1e-12), 20.0 * np.log10(rms + 1e-12)


def speech_fraction(y: np.ndarray, top_db: float) -> float:
    import librosa
    intervals = librosa.effects.split(y, top_db=int(top_db))
    return float(sum(int(e - s) for s, e in intervals)) / max(1, len(y))


def validate(y: np.ndarray, sr: int, cfg: dict) -> tuple[list[str], dict]:
    dur = len(y) / sr
    peak_db, rms_db = dbfs(y)
    frac = speech_fraction(y, cfg["silence_top_db"])
    checks = [
        ("sample_rate", sr == SAMPLE_RATE, f"{sr} == {SAMPLE_RATE}"),
        ("duration", dur >= float(cfg["min_duration_s"]), f"{dur:.1f}s >= {cfg['min_duration_s']}s"),
        ("rms_dbfs", float(cfg["rms_dbfs_min"]) <= rms_db <= float(cfg["rms_dbfs_max"]),
         f"{rms_db:.1f} dBFS in [{cfg['rms_dbfs_min']}, {cfg['rms_dbfs_max']}]"),
        ("peak_dbfs", peak_db <= float(cfg["peak_dbfs_max"]),
         f"{peak_db:.1f} dBFS <= {cfg['peak_dbfs_max']}"),
        ("speech_fraction", frac >= float(cfg["min_speech_fraction"]),
         f"{frac:.2f} >= {cfg['min_speech_fraction']}"),
    ]
    failures = [name for name, ok, _ in checks if not ok]
    stats = {
        "sample_rate": sr, "duration_s": round(dur, 2),
        "peak_dbfs": round(peak_db, 2), "rms_dbfs": round(rms_db, 2),
        "speech_fraction": round(frac, 3),
        "checks": {name: {"ok": bool(ok), "detail": detail} for name, ok, detail in checks},
    }
    return failures, stats


def record(duration_s: float, device, device_sr: int) -> np.ndarray:
    import sounddevice as sd
    y = sd.rec(int(duration_s * device_sr), samplerate=device_sr, channels=1,
               dtype="float32", device=device)
    print("RECORDING - speak naturally...")
    for i in range(int(duration_s)):
        sd.sleep(1000)
        print(f"\r  {i + 1:3d}s / {int(duration_s)}s", end="", flush=True)
    print()
    return np.squeeze(y, axis=1) if y.ndim > 1 else y


def to_16k(y: np.ndarray, sr_in: int) -> np.ndarray:
    if sr_in == SAMPLE_RATE:
        return y
    import librosa
    return librosa.resample(y, orig_sr=sr_in, target_sr=SAMPLE_RATE, res_type="soxr_hq")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record/validate real_you.wav")
    ap.add_argument("--duration", type=float, default=70.0)
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--validate-only", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)
    cfg = load_cfg()
    out_path = Path(args.out) if args.out else REPO_ROOT / cfg["out_path"]

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0

    if args.validate_only:
        import soundfile as sf
        y, sr = sf.read(args.validate_only, dtype="float32")
        failures, stats = validate(y, sr, cfg)
        print(json.dumps(stats, indent=2))
        print("RESULT:", "PASS" if not failures else f"FAIL {failures}")
        return 0 if not failures else 2

    print(READING_PROMPT)
    input("Press ENTER when ready (3s countdown)... ")
    for i in (3, 2, 1):
        print(f"  {i}...")
        time.sleep(1.0)
    try:
        y = record(args.duration, args.device, int(cfg["device_sr"]))
    except Exception as e:  # noqa: BLE001
        print(f"Recording failed: {e}\nHints: --list-devices, then --device N; "
              "Linux: apt install libportaudio2; Windows: check mic privacy settings.")
        return 3

    y16 = to_16k(np.asarray(y, dtype=np.float32), int(cfg["device_sr"]))
    import soundfile as sf
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y16, SAMPLE_RATE, subtype="PCM_16")

    failures, stats = validate(y16, SAMPLE_RATE, cfg)
    sidecar = {
        "id": uuid.uuid4().hex,
        "path": str(out_path),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "device_sr_in": int(cfg["device_sr"]),
        "stats": stats,
        "pass": bool(not failures),
    }
    spath = out_path.with_suffix(".stats.json")
    spath.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"\nwrote {out_path}\nstats  {spath}")
    if failures:
        print("\nFAIL - retry: quieter room / mic closer / speak up / disable OS audio "
              "enhancements, then re-run.")
        return 2
    print("real_you.wav: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
