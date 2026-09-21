"""edge/capture.py — Audio file streaming."""
import librosa
import numpy as np
from typing import Iterator
import yaml

def _load_constants():
    with open("configs/constants.yaml", "r") as f:
        return yaml.safe_load(f)

CONST = _load_constants()
SAMPLE_RATE = CONST["sample_rate"]

def read_stream(source: str) -> Iterator[np.ndarray]:
    """Reads an audio file and yields 1-second float32 frames."""
    y, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True)
    for start in range(0, len(y), SAMPLE_RATE):
        frame = y[start:start + SAMPLE_RATE]
        if len(frame) < SAMPLE_RATE:
            frame = np.pad(frame, (0, SAMPLE_RATE - len(frame)))
        yield frame.astype(np.float32)
