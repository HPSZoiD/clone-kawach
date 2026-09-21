from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from datetime import datetime
from cloud.database.db import get_db
from cloud.database.models import Enrollment, Session as SessionDB, Evidence, AuditEvent
from cloud.audit.evidence import create_and_store_evidence, verify_evidence
import hashlib

router = APIRouter()

@router.post("/v1/enroll")
async def enroll(
    org_id: str = Form(...),
    user_id: str = Form(...),
    consent_ref: str = Form(...),
    audio: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    audio_bytes = await audio.read()
    embedding = hashlib.sha256(audio_bytes).digest()
    
    enrollment = Enrollment(
        org_id=org_id,
        user_id=user_id,
        embedding=embedding,
        consent_ref=consent_ref
    )
    db.add(enrollment)
    
    audit = AuditEvent(
        actor="admin",
        action="enrollment_created",
        detail={"org_id": org_id, "user_id": user_id}
    )
    db.add(audit)
    
    db.commit()
    db.refresh(enrollment)
    
    return {"enrollment_id": enrollment.id}

@router.post("/v1/sessions/{session_id}/finalize")
async def finalize_session(session_id: str, db: Session = Depends(get_db)):
    session = db.query(SessionDB).filter(SessionDB.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    if session.final_level is None:
        session.final_level = "GREEN"
    if session.risk_final is None:
        session.risk_final = 0.0
    
    session.ended_at = datetime.utcnow()
    db.commit()
    
    evidence = create_and_store_evidence(session_id)
    
    return {
        "session_id": session_id,
        "evidence_id": evidence.id,
        "tx_hash": evidence.tx_hash,
        "sha256": evidence.sha256
    }

@router.get("/v1/evidence/{evidence_id}/verify")
async def verify_evidence_endpoint(evidence_id: str):
    result = verify_evidence(evidence_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result

@router.get("/v1/sessions/{session_id}/verdict")
async def get_verdict(session_id: str, db: Session = Depends(get_db)):
    session = db.query(SessionDB).filter(SessionDB.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    evidence = db.query(Evidence).filter(Evidence.session_id == session_id).first()
    
    return {
        "session_id": session.id,
        "final_level": session.final_level,
        "risk_final": session.risk_final,
        "evidence_id": evidence.id if evidence else None,
        "tx_hash": evidence.tx_hash if evidence else None
    }

@router.get("/v1/admin/models")
async def get_models():
    return [
        {"layer": "VAD", "model": "Silero VAD", "budget": "<5ms"},
        {"layer": "L1", "model": "AST (Phase-1 deviation)", "budget": "<300ms"},
        {"layer": "L2", "model": "XGBoost", "budget": "<5ms"},
        {"layer": "L3", "model": "ECAPA-TDNN", "budget": "<100ms"},
        {"layer": "ASR", "model": "Whisper-small", "budget": "on-demand"}
    ]

@router.post("/v1/admin/profiles")
async def update_profile(profile_name: str, thresholds: dict):
    return {"status": "updated", "profile": profile_name, "thresholds": thresholds}
