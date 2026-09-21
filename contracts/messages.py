"""Cross-boundary contracts — FOUNDATION v1.0 §4. The ONLY schema crossing planes (rule §0.1)."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex


class ChunkResult(BaseModel):
    type: Literal["chunk_result"] = "chunk_result"
    session_id: str
    chunk_id: int
    ts: str
    p_synth: float | None = Field(default=None, ge=0.0, le=1.0)
    p_prosody: float | None = Field(default=None, ge=0.0, le=1.0)
    sim: float | None = Field(default=None, ge=0.0, le=1.0)
    model_versions: dict[str, str]


class RiskUpdate(BaseModel):
    type: Literal["risk_update"] = "risk_update"
    session_id: str
    chunk_id: int
    s_audio: float
    s_pros: float
    s_id: float | None
    ctx: float
    risk: float
    level: Literal["GREEN", "YELLOW", "RED"]
    actions: list[str]


class ChallengeRequest(BaseModel):
    type: Literal["challenge_request"] = "challenge_request"
    session_id: str
    nonce: str  # 5 digits


class Verdict(BaseModel):
    session_id: str
    final_level: str
    risk_final: float
    chunk_series: list[dict]
    challenge: dict | None
    evidence_id: str