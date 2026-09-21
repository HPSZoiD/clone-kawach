# cloud/engine/fsm.py
from typing import Any

class RiskFSM:
    STREAK_STRIDE = 2     # hop is 50% of chunk; stride 2 = independent evidence.
                          # Set to 1 to restore old (faster, double-counting) behavior.
    def __init__(self, profile: Any, streak_stride: int = 2):
        self.level = "GREEN"
        self.bad = 0
        self.good = 0
        self.profile = profile
        self.chunk_count = 0
        self.n_ev = 0
        self.min_chunks = 5  # Foundation §1
        self.STREAK_STRIDE = int(streak_stride)

    def step(self, risk: float) -> str:
        self.chunk_count += 1
        P = self.profile
        
        # Foundation §5.3: No verdict before MIN_CHUNKS
        if self.chunk_count < self.min_chunks:
            return "GREEN"
            
        self.n_ev += 1
        if self.STREAK_STRIDE > 1 and self.n_ev % self.STREAK_STRIDE != 0:
            return self.level                   # shared-audio chunk: level hold, no streak change
            
        if self.level == "GREEN":
            self.bad = self.bad + 1 if risk >= P.yellow else 0
            if self.bad >= P.yellow_streak:
                self.level = "YELLOW"
                self.bad = 0  # Erratum v1.2-1: reset on transition
                self.good = 0
        elif self.level == "YELLOW":
            self.bad = self.bad + 1 if risk >= P.red else 0
            self.good = self.good + 1 if risk < P.yellow else 0
            if self.bad >= P.red_streak:
                self.level = "RED"
                self.bad = 0
                self.good = 0
            elif self.good >= P.forgive_streak:
                self.level = "GREEN"
                self.bad = 0
                self.good = 0
        else:  # RED
            self.good = self.good + 1 if risk < P.yellow else 0
            if self.good >= P.forgive_red:
                self.level = "YELLOW"
                self.bad = 0
                self.good = 0
                
        return self.level
        
    def reset(self):
        self.level = "GREEN"
        self.bad = 0
        self.good = 0
        self.chunk_count = 0
        self.n_ev = 0
