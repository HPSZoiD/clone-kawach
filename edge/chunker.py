"""edge/chunker.py — Chunking logic."""
import numpy as np
import yaml

def _load_constants():
    with open("configs/constants.yaml", "r") as f:
        return yaml.safe_load(f)

CONST = _load_constants()
CHUNK_SAMPLES = CONST["chunk_samples"]
HOP_SAMPLES = CONST["hop_samples"]

class Chunker:
    def __init__(self):
        self.buffer = np.zeros(0, dtype=np.float32)
        self.silence_run = 0

    def append(self, frame16000, is_speech):
        if is_speech:
            self.silence_run = 0
            self.buffer = np.concatenate([self.buffer, frame16000.astype(np.float32)])
        else:
            self.silence_run += 1
            if self.silence_run >= 2:                 # ~2 s sustained silence -> reset
                self.buffer = np.zeros(0, dtype=np.float32)
        out = []
        while len(self.buffer) >= CHUNK_SAMPLES:
            out.append(self.buffer[:CHUNK_SAMPLES].copy())
            self.buffer = self.buffer[HOP_SAMPLES:]
        return out
