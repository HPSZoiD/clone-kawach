# convert real/ m4a -> real_wav/ using ffmpeg (imageio-ffmpeg binary)
# Usage: python scripts/convert_m4a_ffmpeg.py
import subprocess, sys
from pathlib import Path

import imageio_ffmpeg
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SRC, DST = Path("data/calibration/real"), Path("data/calibration/real_wav")

def main():
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.m4a")) + sorted(SRC.glob("*.mp3")) + sorted(SRC.glob("*.aac"))
    ok = fail = 0
    for p in files:
        out = DST / (p.stem + ".wav")
        if out.exists():
            ok += 1
            continue
        cmd = [FFMPEG, "-y", "-i", str(p), "-ac", "1", "-ar", "16000",
               "-sample_fmt", "s16", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and out.exists():
            ok += 1
        else:
            fail += 1
            print(f"FAIL {p.name}: {r.stderr.strip().splitlines()[-1] if r.stderr else 'unknown'}")
    print(f"real: {ok} converted, {fail} failed")

if __name__ == "__main__":
    sys.exit(main())
