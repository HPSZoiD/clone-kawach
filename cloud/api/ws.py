# cloud/api/ws.py
import os
import json
import yaml
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from contracts.messages import ChunkResult, RiskUpdate, ChallengeRequest, Verdict, new_id
from cloud.engine.session import SessionState
from cloud.engine.fusion import ProfileConfig, SessionMeta
from cloud.engine.workflows import get_actions
from cloud.engine.challenge import generate_nonce, evaluate_challenge
from cloud.asr.engine import asr_engine
from typing import Dict, List
from cloud.api.rest import router as rest_router
from cloud.api.crimson_api import router as crimson_router

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(rest_router)
app.include_router(crimson_router)

def load_profiles():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, "configs", "profiles.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)["profiles"]

PROFILES = load_profiles()

class ConnectionManager:
    """Broadcasts RiskUpdates to all clients connected to a specific session."""
    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = []
        self.active_connections[session_id].append(websocket)

    def disconnect(self, websocket: WebSocket, session_id: str):
        if session_id in self.active_connections:
            if websocket in self.active_connections[session_id]:
                self.active_connections[session_id].remove(websocket)
            if not self.active_connections[session_id]:
                del self.active_connections[session_id]

    async def broadcast(self, session_id: str, message: str):
        if session_id in self.active_connections:
            for connection in self.active_connections[session_id]:
                try:
                    await connection.send_text(message)
                except Exception:
                    pass

manager = ConnectionManager()

# --- CRIMSON MOUNT (MUST BE BEFORE CATCH-ALL MOUNTS) ---
CRIMSON_DIR = Path(__file__).resolve().parents[2] / "web" / "crimson"
print(f"[CRIMSON] Static directory resolved to: {CRIMSON_DIR}")
print(f"[CRIMSON] Directory exists: {CRIMSON_DIR.exists()}")
if CRIMSON_DIR.exists():
    print(f"[CRIMSON] Contents: {os.listdir(CRIMSON_DIR)}")

app.mount(
    "/crimson",
    StaticFiles(directory=str(CRIMSON_DIR), html=True),
    name="crimson",
)

# --- ROOT DASHBOARD ---
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
web_dir = os.path.join(base_dir, "web")
os.makedirs(web_dir, exist_ok=True)

@app.get("/")
async def get_dashboard():
    return FileResponse(os.path.join(web_dir, "index.html"))

# --- REST ENDPOINTS (Foundation §4) ---

class CreateSessionRequest(BaseModel):
    session_id: str | None = None
    org_id: str
    profile: str = "GENERAL_CALL"
    mode: str = "A"
    meta: SessionMeta = SessionMeta()

@app.post("/v1/sessions")
async def create_session(req: CreateSessionRequest):
    session_id = req.session_id or new_id()
    profile_data = PROFILES.get(req.profile, PROFILES["GENERAL_CALL"])
    profile_obj = ProfileConfig(**profile_data)
    session = SessionState(session_id, profile_obj, req.mode, req.meta, profile_name=req.profile)
    session.save()
    return {"session_id": session_id}

@app.post("/v1/admin/profiles")
async def update_admin_profile():
    # Mock endpoint to satisfy Foundation §4 admin toggle requirement.
    return {"status": "ok", "message": "Profile thresholds updated (mock)."}

@app.post("/v1/challenge/response")
async def submit_challenge_response(
    session_id: str = Form(...),
    onset_ms: float = Form(...),
    p_synth_chunks: str = Form(...),
    asr_text: str = Form(None),
    challenge_audio: UploadFile = File(None)
):
    profile_obj = ProfileConfig(**PROFILES["GENERAL_CALL"])
    session = SessionState(session_id, profile_obj)

    if not session.challenge_nonce:
        raise HTTPException(404, "No active challenge for this session")

    try:
        p_synth_list = json.loads(p_synth_chunks)
    except:
        p_synth_list = []

    keywords_found = []
    if challenge_audio:
        audio_bytes = await challenge_audio.read()
        raw_text = asr_engine.transcribe(audio_bytes)
        print(f"ASR transcribed: '{raw_text}'")
        asr_text = raw_text
        keywords_found = asr_engine.scan_keywords(raw_text)
    else:
        keywords_found = asr_engine.scan_keywords(asr_text or "")

    normalized_text = asr_engine.normalize_nonce(asr_text or "")

    result = evaluate_challenge(
        session.challenge_nonce,
        onset_ms,
        asr_text,
        p_synth_list
    )

    if result["force_red"]:
        session.level = "RED"
        session.save()
        final_update = RiskUpdate(
            session_id=session_id,
            chunk_id=session.chunk_count,
            s_audio=session.s_audio_val or 0.0,
            s_pros=session.s_pros_val or 0.0,
            s_id=session.s_id_val,
            ctx=session.ctx_val,
            risk=1.0,
            level="RED",
            actions=["block", "step_up_auth"]
        )
        await manager.broadcast(session_id, final_update.model_dump_json())

    result["transcript"] = asr_text
    result["normalized_nonce"] = normalized_text
    result["keywords_found"] = keywords_found
    result["asr_backend"] = asr_engine.backend

    return result

# --- WEBSOCKET ---

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str, profile: str = "GENERAL_CALL", mode: str = "A"):
    await manager.connect(websocket, session_id)

    profile_data = PROFILES.get(profile, PROFILES["GENERAL_CALL"])
    profile_obj = ProfileConfig(**profile_data)

    session = SessionState(session_id, profile_obj, mode, profile_name=profile)
    challenge_sent = False

    try:
        while True:
            data = await websocket.receive_text()
            msg = ChunkResult.model_validate_json(data)
            if msg.p_synth is None or msg.p_prosody is None:
                continue    # malformed/skipped chunk — never crash the session loop

            # ctx is now calculated internally inside session.update() using session.meta
            risk = session.update(msg.p_synth, msg.p_prosody, msg.sim)

            actions = get_actions(session.level, profile_obj.auto_block)

            update = RiskUpdate(
                session_id=session_id,
                chunk_id=msg.chunk_id,
                s_audio=session.s_audio_val if session.s_audio_val is not None else 0.0,
                s_pros=session.s_pros_val if session.s_pros_val is not None else 0.0,
                s_id=session.s_id_val,
                ctx=session.ctx_val,
                risk=risk,
                level=session.level,
                actions=actions
            )

            await manager.broadcast(session_id, update.model_dump_json())

            # Fire challenge request if needed
            if "challenge" in actions and not challenge_sent:
                nonce = generate_nonce()
                session.challenge_nonce = nonce
                session.save()
                challenge_req = ChallengeRequest(session_id=session_id, nonce=nonce)
                await manager.broadcast(session_id, challenge_req.model_dump_json())
                challenge_sent = True

    except WebSocketDisconnect:
        manager.disconnect(websocket, session_id)
    except Exception as e:
        print(f"WS Error: {e}")
        manager.disconnect(websocket, session_id)
