import hashlib
import json
from datetime import datetime
from sqlalchemy.orm import Session
from cloud.database.models import Session as SessionDB, ChunkResultDB, Evidence, AuditEvent
from cloud.storage.storage import evidence_storage
from cloud.database.db import SessionLocal
from cloud.audit.chain import chain_client

def build_canonical_bundle(session_id: str, db: Session) -> dict:
    session = db.query(SessionDB).filter(SessionDB.id == session_id).first()
    if not session:
        raise ValueError(f"Session {session_id} not found")

    chunks = db.query(ChunkResultDB).filter(ChunkResultDB.session_id == session_id).order_by(ChunkResultDB.chunk_id).all()

    bundle = {
        "session_id": session.id,
        "org_id": session.org_id,
        "profile": session.profile,
        "mode": session.mode,
        "started_at": session.started_at.isoformat() if session.started_at else None,
        "ended_at": session.ended_at.isoformat() if session.ended_at else None,
        "final_level": session.final_level,
        "risk_final": session.risk_final,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "p_synth": c.p_synth,
                "p_prosody": c.p_prosody,
                "sim": c.sim,
                "s_audio": c.s_audio,
                "s_pros": c.s_pros,
                "s_id": c.s_id,
                "ctx": c.ctx,
                "risk": c.risk,
                "level": c.level,
                "model_versions": c.model_versions,
                "ts": c.ts
            } for c in chunks
        ]
    }
    return bundle

def create_and_store_evidence(session_id: str) -> Evidence:
    db = SessionLocal()
    try:
        bundle = build_canonical_bundle(session_id, db)

        canonical_json = json.dumps(bundle, sort_keys=True, separators=(',', ':'))
        bundle_bytes = canonical_json.encode('utf-8')

        sha256_hash = hashlib.sha256(bundle_bytes).hexdigest()

        filename = f"evidence_{session_id}.json"
        uri = evidence_storage.upload_bundle(filename, bundle_bytes)

        tx_hash = chain_client.anchor_hash(session_id, sha256_hash)

        evidence = Evidence(
            session_id=session_id,
            bundle_uri=uri,
            sha256=sha256_hash,
            tx_hash=tx_hash,
            anchored_at=datetime.utcnow()
        )
        db.add(evidence)

        audit = AuditEvent(
            session_id=session_id,
            actor="system",
            action="evidence_anchored",
            detail={"sha256": sha256_hash, "uri": uri, "tx_hash": tx_hash}
        )
        db.add(audit)
        db.commit()
        db.refresh(evidence)
        return evidence
    finally:
        db.close()

def verify_evidence(evidence_id: str) -> dict:
    db = SessionLocal()
    try:
        evidence = db.query(Evidence).filter(Evidence.id == evidence_id).first()
        if not evidence:
            return {"match": False, "error": "Evidence not found"}

        bundle_bytes = evidence_storage.download_bundle(evidence.bundle_uri)

        computed_hash = hashlib.sha256(bundle_bytes).hexdigest()

        storage_match = (computed_hash == evidence.sha256)

        on_chain_hash = chain_client.get_anchored_hash(evidence.session_id)
        chain_match = True
        if on_chain_hash is not None:
            chain_match = (on_chain_hash == evidence.sha256)

        return {
            "match": storage_match and chain_match,
            "computed_hash": computed_hash,
            "stored_hash": evidence.sha256,
            "tx_hash": evidence.tx_hash,
            "chain_match": chain_match,
            "session_id": evidence.session_id
        }
    finally:
        db.close()
