# cloud/engine/smoother.py
from typing import Optional

class EWMA:
    """Exponentially Weighted Moving Average smoother.
    Foundation §5.1 specifies alpha = 0.3.
    """
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.val: Optional[float] = None

    def update(self, x: float) -> float:
        if self.val is None:
            self.val = x
        else:
            self.val = self.alpha * x + (1 - self.alpha) * self.val
        return self.val
        
    def reset(self):
        self.val = None


class SessionState:
    """BUG-18: Wraps all per-session state to prevent cross-session contamination."""
    def __init__(self, profile, alpha: float = 0.5):
        from edge.vad import VadStream
        from edge.chunker import Chunker
        from edge.l3_voiceprint import IdentityTracker
        from cloud.engine.fsm import RiskFSM

        self.vad = VadStream()
        self.chunker = Chunker()
        self.audio_smoother = EWMA(alpha=alpha)
        self.pros_smoother = EWMA(alpha=alpha)
        self.id_smoother = EWMA(alpha=alpha)
        self.identity = IdentityTracker()
        self.fsm = RiskFSM(profile)
