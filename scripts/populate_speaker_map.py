# scripts/populate_speaker_map.py
from pathlib import Path
from collections import Counter

def spk(stem):
    if stem == "Bluffer 1":
        return "s01"
    if not stem.startswith("New Recording "):
        return "???"
    try:
        n = int(stem.replace("New Recording ", "").strip())
    except ValueError:
        return "???"
    for lo, hi, tag in ((67, 94, "s01"), (95, 108, "s02"), (109, 123, "s03"),
                        (124, 138, "s04"), (139, 153, "s05"), (154, 168, "s06")):
        if lo <= n <= hi:
            return tag
    return "???"

SRC = Path("data/calibration/real_wav")
stems = sorted(p.stem.strip() for p in SRC.iterdir() if p.suffix.lower() == ".wav")
lines = [f"{s}|{spk(s)}" for s in stems]
Path("data/calibration/speaker_map.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("total:", len(lines))
print(Counter(l.split("|")[1] for l in lines))
bad = [l for l in lines if l.split("|")[1] not in
       ("s01", "s02", "s03", "s04", "s05", "s06")]
assert not bad, f"unmapped entries: {bad}"
print("MAP OK")
