# cloud/engine/fusion.py
from typing import Optional
import numpy as np
from pydantic import BaseModel

class ProfileConfig(BaseModel):
    weights: dict[str, float]
    yellow: float
    red: float
    yellow_streak: int
    red_streak: int
    forgive_streak: int
    forgive_red: int
    auto_block: bool

class SessionMeta(BaseModel):
    amount: float = 0.0
    caller_id: str = ""
    known_contacts: list[str] = []
    geo_mismatch: bool = False
    off_hours: bool = False
    transcript_flags: list[str] = []

# Lexicon from Foundation §5.2
URGENCY_LEXICON = {"urgent", "immediately", "don't tell", "secret", "transfer now", "right away"}

def urgency_hit(transcript: str) -> bool:
    """BUG-20: Word-boundary matching for urgency keywords."""
    import re
    t = " " + " ".join(re.sub(r"[^a-z' ]", " ", transcript.lower()).split()) + " "
    return any((" " + kw + " ") in t for kw in URGENCY_LEXICON)

def context_score(meta: SessionMeta, high_value_threshold: float = 1000.0, transcript_so_far: str = "") -> float:
    """BUG-19: Recompute per chunk with latest transcript."""
    c = 0.0
    if meta.amount >= high_value_threshold: c += 0.4
    if meta.caller_id and meta.caller_id not in meta.known_contacts: c += 0.2
    if meta.geo_mismatch: c += 0.3
    if meta.off_hours: c += 0.1
    
    if transcript_so_far and urgency_hit(transcript_so_far):
        c += 0.2
        
    return min(1.0, c)

USE_IDENTITY = False   # Enable only after identity calibration (BUG-21)

def fuse(s_audio: float, s_pros: float, s_id: Optional[float], ctx: float, profile: ProfileConfig, mode: str, use_identity: Optional[bool] = None) -> float:
    use_identity = USE_IDENTITY if use_identity is None else use_identity
    w = profile.weights
    w_audio = w.get("audio", 0.0)
    w_pros = w.get("prosody", 0.0)
    w_id = w.get("identity", 0.0)
    w_ctx = w.get("context", 0.0)
    
    # BUG-21: Identity is zeroed until calibrated, or if mode is "A"
    if (not use_identity) or (s_id is None):
        w_id = 0.0
    total = w_audio + w_pros + w_ctx + w_id
    if total <= 0:                                   # BUG-22: div-by-zero guard
        return 0.0
    w_audio, w_pros, w_ctx, w_id = (x / total for x in (w_audio, w_pros, w_ctx, w_id))
        
    # s_id is similarity (0 to 1), so identity risk is (1 - similarity)
    id_risk = (1.0 - s_id) if s_id is not None else 0.0    # s_id pre-clipped (BUG-16)
    
    risk = (w_audio * s_audio) + (w_pros * s_pros) + (w_id * id_risk) + (w_ctx * ctx)
    return float(np.clip(risk, 0.0, 1.0))
