# converts data/calibration/{real,clone} -> {real_wav,clone_wav}, 16kHz mono wav
import os
from pathlib import Path
import numpy as np, librosa, soundfile as sf

def convert_folder(src, dst):
    os.makedirs(dst, exist_ok=True)
    ok = fail = 0
    for p in sorted(Path(src).iterdir()):
        if p.suffix.lower() not in (".m4a", ".mp3", ".aac", ".ogg", ".flac", ".wav", ".webm"):
            continue
        out = Path(dst) / (p.stem + ".wav")
        if out.exists():
            continue
        try:
            y, _ = librosa.load(str(p), sr=16000, mono=True)
            sf.write(str(out), np.clip(y, -1.0, 1.0), 16000)
            ok += 1
        except Exception as e:
            print(f"FAIL {p.name}: {e}")
            fail += 1
    print(f"{src}: {ok} converted, {fail} failed")

if __name__ == "__main__":
    convert_folder("data/calibration/real", "data/calibration/real_wav")
    convert_folder("data/calibration/clone", "data/calibration/clone_wav")
