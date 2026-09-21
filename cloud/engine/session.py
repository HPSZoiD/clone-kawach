# cloud/engine/session.py
import redis
import os
from typing import Optional
from cloud.engine.smoother import EWMA
from cloud.engine.fsm import RiskFSM
from cloud.engine.fusion import ProfileConfig, fuse, SessionMeta, context_score

# Redis with in-memory fallback (Foundation §7)
try:
    r = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        db=0, decode_responses=True
    )
    r.ping()
    USE_REDIS = True
except Exception:
    USE_REDIS = False
    _memory_store = {}

class SessionState:
    def __init__(self, session_id: str, profile: ProfileConfig, mode: str = "A", meta: SessionMeta | None = None, profile_name: str = "GENERAL_CALL"):
        self.session_id = session_id
        self.profile = profile
        self.profile_name = profile_name
        self.mode = mode
        self.meta = meta or SessionMeta()
        self.challenge_nonce: str | None = None

        key = f"sess:{session_id}"
        data = {}
        if USE_REDIS and r.exists(key):
            data = r.hgetall(key)
        elif not USE_REDIS and session_id in _memory_store:
            data = _memory_store[session_id]

        self.s_audio_val = float(data["s_audio"]) if data.get("s_audio") not in (None, "") else None
        self.s_pros_val = float(data["s_pros"]) if data.get("s_pros") not in (None, "") else None
        self.s_id_val = float(data["s_id"]) if data.get("s_id") not in (None, "") else None
        self.ctx_val = float(data.get("ctx", 0.0))
        self.level = data.get("level", "GREEN")
        self.bad = int(data.get("bad", 0))
        self.good = int(data.get("good", 0))
        self.chunk_count = int(data.get("chunk_count", 0))

        if data.get("meta"):
            self.meta = SessionMeta.model_validate_json(data["meta"])
        if data.get("challenge_nonce"):
            self.challenge_nonce = data["challenge_nonce"]
        if data.get("profile_name"):
            self.profile_name = data["profile_name"]

        self.audio_smoother = EWMA()
        self.audio_smoother.val = self.s_audio_val
        self.pros_smoother = EWMA()
        self.pros_smoother.val = self.s_pros_val
        self.id_smoother = EWMA()
        self.id_smoother.val = self.s_id_val

        self.fsm = RiskFSM(profile)
        self.fsm.level = self.level
        self.fsm.bad = self.bad
        self.fsm.good = self.good
        self.fsm.chunk_count = self.chunk_count

    def save(self):
        data = {
            "s_audio": self.s_audio_val if self.s_audio_val is not None else "",
            "s_pros": self.s_pros_val if self.s_pros_val is not None else "",
            "s_id": self.s_id_val if self.s_id_val is not None else "",
            "ctx": str(self.ctx_val),
            "level": self.level,
            "bad": str(self.bad),
            "good": str(self.good),
            "chunk_count": str(self.chunk_count),
            "meta": self.meta.model_dump_json(),
            "profile_name": self.profile_name,
            "challenge_nonce": self.challenge_nonce or ""
        }
        key = f"sess:{self.session_id}"
        if USE_REDIS:
            r.hset(key, mapping=data)
            r.expire(key, 3600)  # TTL 1h per Foundation §7
        else:
            _memory_store[self.session_id] = data.copy()

    def update_meta(self, meta: SessionMeta):
        self.meta = meta
        self.save()

    def update(self, p_synth: float, p_prosody: float, sim: Optional[float]) -> float:
        self.ctx_val = context_score(self.meta)
        self.s_audio_val = self.audio_smoother.update(p_synth)
        self.s_pros_val = self.pros_smoother.update(p_prosody)
        if sim is not None:
            self.s_id_val = self.id_smoother.update(sim)
        else:
            self.s_id_val = None

        risk = fuse(self.s_audio_val, self.s_pros_val, self.s_id_val, self.ctx_val, self.profile, self.mode)
        self.level = self.fsm.step(risk)

        self.bad = self.fsm.bad
        self.good = self.fsm.good
        self.chunk_count = self.fsm.chunk_count

        self.save()
        return risk
