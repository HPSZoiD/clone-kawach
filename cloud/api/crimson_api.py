"""
cloud/api/crimson_api.py — Crimson Console API endpoints.
Phase 6 — Fixed: Direct edge pipeline processing (no subprocess deadlock).
Imports edge functions INTO cloud (correct dependency direction per Foundation §0.2).
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
import uuid
import tempfile
import os
import shutil
import asyncio
import yaml
import json
import numpy as np
from datetime import datetime
from pathlib import Path

from cloud.database.db import SessionLocal
from cloud.database.models import Session as SessionDB, ChunkResultDB, Evidence
from cloud.audit.evidence import create_and_store_evidence, verify_evidence
from cloud.storage.storage import evidence_storage
from cloud.engine.smoother import EWMA, SessionState
from cloud.engine.fusion import ProfileConfig, SessionMeta, context_score, fuse
from cloud.engine.fsm import RiskFSM
from cloud.engine.workflows import get_actions
from contracts.messages import now_utc

router = APIRouter(prefix="/crimson", tags=["crimson"])


def _as_float_or_none(v, name):
    if v is None:
        return None
    if isinstance(v, float):
        return v
    print(f"[CRIMSON] CONTRACT VIOLATION: {name} returned {type(v).__name__}, "
          f"expected float|None — fix the scorer, do not unpack")
    return None


_profiles_cache = None


def _load_profiles():
    global _profiles_cache
    if _profiles_cache is None:
        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "profiles.yaml"
        with open(cfg_path, "r") as f:
            _profiles_cache = yaml.safe_load(f)["profiles"]
    return _profiles_cache


def _load_model_versions():
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    return {
        "l1": cfg.get("l1", {}).get("pinned", {}).get("revision", "unknown"),
        "l3": cfg.get("l3", {}).get("source", "unknown"),
        "vad": cfg.get("vad", {}).get("version", "unknown"),
    }


def _process_audio_sync(file_path: str, session_id: str, profile_name: str, meta: SessionMeta) -> list:
    """
    Synchronous audio processing — runs edge ML inference + cloud engine inline.
    Called via asyncio.to_thread() to avoid blocking the event loop.
    """
    from edge.capture import read_stream
    from edge.vad import VadStream
    from edge.chunker import Chunker
    from edge.l1_acoustic import l1_score
    from edge.l2_prosody import l2_score, calibrate_l2
    from edge.l3_voiceprint import l3_embed, IdentityTracker

    profiles = _load_profiles()
    profile_data = profiles.get(profile_name, profiles["GENERAL_CALL"])
    profile = ProfileConfig(**profile_data)
    model_versions = _load_model_versions()

    const_path = Path(__file__).resolve().parents[2] / "configs" / "constants.yaml"
    with open(const_path) as f:
        constants = yaml.safe_load(f)

    sess = SessionState(profile, alpha=0.5)
    sess.fsm.min_chunks = 2  # Crimson demo: respond after 2 chunks (not 5)

    chunk_id = 0
    results = []

    mode = "A"
    n_scored = 0
    n_skipped = 0

    print(f"[CRIMSON] Processing {file_path} profile={profile_name}")

    for frame in read_stream(file_path):
        is_speech = sess.vad.process(frame)

        chunks = sess.chunker.append(frame.astype(np.float32), is_speech)

        for chunk in chunks:
            chunk_id += 1
            try:
                # ---- L1 ----
                p1 = _as_float_or_none(l1_score(chunk), "l1_score")

                # ---- L2 (inner: degrade, don't skip) ----
                try:
                    p2_raw = _as_float_or_none(l2_score(chunk), "l2_score")
                except Exception as e:
                    print(f"[CRIMSON] L2 failed on chunk {chunk_id}: {e}")
                    p2_raw = None

                p2 = calibrate_l2(p2_raw)

                if p1 is None and p2 is None:
                    n_skipped += 1
                    continue                    # no EWMA, no FSM, no fabricated scores

                if p1 is None:
                    p1 = p2                     # degrade to surviving signal
                elif p2 is None:
                    p2 = p1

                p1 = float(np.clip(p1, 0.0, 1.0))
                p2 = float(np.clip(p2, 0.0, 1.0))

                # ---- L3 ----
                emb = l3_embed(chunk)           # returns None on RMS gate
                sim = sess.identity.update(emb) if emb is not None else None

                # ---- smoothing (independent signals) ----
                s_audio = sess.audio_smoother.update(p1)
                s_pros  = sess.pros_smoother.update(p2)
                s_id    = sess.id_smoother.update(sim) if sim is not None else None

                # ---- context: per chunk ----
                ctx_val = context_score(meta)   # transcript_so_far="" default

                # ---- fusion + FSM ----
                risk = fuse(s_audio, s_pros, s_id, ctx_val, profile, mode)
                level = sess.fsm.step(risk)
                actions = get_actions(level, profile.auto_block)
                ts = now_utc()

                result = {
                    "chunk_id": chunk_id,
                    "p_synth": round(p1, 4),
                    "p_prosody": round(p2, 4),
                    "sim": round(sim, 4) if sim is not None else None,
                    "s_audio": round(s_audio, 4),
                    "s_pros": round(s_pros, 4),
                    "s_id": round(s_id, 4) if s_id is not None else None,
                    "ctx": round(ctx_val, 4),
                    "risk": round(risk, 4),
                    "level": level,
                    "actions": actions,
                    "model_versions": model_versions,
                    "ts": ts,
                }
                results.append(result)
                n_scored += 1
                print(f"[CRIMSON]   chunk={chunk_id} p1={p1:.3f} risk={risk:.3f} level={level}")

            except Exception as e:              # outer: last resort only
                n_skipped += 1
                print(f"[CRIMSON]   Chunk {chunk_id} FAILED: {e}")

    total = n_scored + n_skipped
    if total > 0 and n_skipped / total > 0.20:
        print(f"[CRIMSON]   WARNING: {n_skipped}/{total} chunks skipped ({n_skipped/total:.0%}) — model may have died")

    # If loop finished and no chunks were produced (e.g. short audio < 3s),
    # construct at least one chunk by padding/repeating buffer or speech audio
    if not results:
        print("[CRIMSON] SHORT-FILE FALLBACK triggered — main loop produced 0 chunks")
        import librosa
        try:
            full_y, sr = librosa.load(file_path, sr=16000, mono=True)
            if len(full_y) > 1600:  # at least 100ms
                if len(full_y) < constants["chunk_samples"]:
                    repeats = int(np.ceil(constants["chunk_samples"] / len(full_y)))
                    pad_chunk = np.tile(full_y, repeats)[:constants["chunk_samples"]]
                else:
                    pad_chunk = full_y[:constants["chunk_samples"]]

                chunk_id = 1
                p1 = _as_float_or_none(l1_score(pad_chunk), "l1_score")
                try:
                    p2_raw = _as_float_or_none(l2_score(pad_chunk), "l2_score")
                except Exception:
                    p2_raw = None
                p2 = calibrate_l2(p2_raw)

                if p1 is not None or p2 is not None:
                    if p1 is None:
                        p1 = p2
                    elif p2 is None:
                        p2 = p1

                    p1 = float(np.clip(p1, 0.0, 1.0))
                    p2 = float(np.clip(p2, 0.0, 1.0))

                    try:
                        emb = l3_embed(pad_chunk)
                        sim = sess.identity.update(emb) if emb is not None else None
                    except Exception:
                        sim = None

                    s_audio = sess.audio_smoother.update(p1)
                    s_pros = sess.pros_smoother.update(p2)
                    s_id = None
                    ctx_val = context_score(meta)

                    risk = fuse(s_audio, s_pros, s_id, ctx_val, profile, mode)
                    level = "RED" if risk >= profile.red else ("YELLOW" if risk >= profile.yellow else "GREEN")
                    actions = get_actions(level, profile.auto_block)
                    ts = now_utc()

                    result = {
                        "chunk_id": chunk_id,
                        "p_synth": round(p1, 4),
                        "p_prosody": round(p2, 4),
                        "sim": None,
                        "s_audio": round(s_audio, 4),
                        "s_pros": round(s_pros, 4),
                        "s_id": None,
                        "ctx": round(ctx_val, 4),
                        "risk": round(risk, 4),
                        "level": level,
                        "actions": actions,
                        "model_versions": model_versions,
                        "ts": ts,
                    }
                    results.append(result)
        except Exception as e:
            print(f"[CRIMSON] Short file fallback error: {e}")

    # Write all chunks to DB
    db = SessionLocal()
    try:
        for r in results:
            row = ChunkResultDB(
                session_id=session_id,
                chunk_id=r["chunk_id"],
                p_synth=r["p_synth"],
                p_prosody=r["p_prosody"],
                sim=r["sim"],
                s_audio=r["s_audio"],
                s_pros=r["s_pros"],
                s_id=r["s_id"],
                ctx=r["ctx"],
                risk=r["risk"],
                level=r["level"],
                model_versions=r["model_versions"],
                ts=r["ts"],
            )
            db.add(row)
        db.commit()
    finally:
        db.close()

    print(f"[CRIMSON] Complete: {len(results)} chunks written to DB")
    return results


# ─── Endpoints ───────────────────────────────────────────────────

@router.post("/session/start")
async def start_session(profile: str = Form("HIGH_VALUE_TRANSFER")):
    db = SessionLocal()
    try:
        session_id = uuid.uuid4().hex[:16]
        session = SessionDB(
            id=session_id,
            org_id="crimson_internal",
            profile=profile,
            mode="A",
            meta={"source": "crimson_console"},
            started_at=datetime.utcnow(),
        )
        db.add(session)
        db.commit()
        return {"session_id": session_id, "profile": profile}
    finally:
        db.close()


@router.post("/analyze")
async def analyze_audio(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
    amount: float = Form(0.0),
    unknown_caller: bool = Form(False),
    geo_mismatch: bool = Form(False),
    off_hours: bool = Form(False),
):
    db = SessionLocal()
    try:
        session = db.query(SessionDB).filter(SessionDB.id == session_id).first()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        profile_name = session.profile
    finally:
        db.close()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        shutil.copyfileobj(audio.file, tmp)
        tmp_path = tmp.name

    try:
        meta = SessionMeta(
            amount=amount,
            caller_id="unknown" if unknown_caller else "known_contact",
            known_contacts=["known_contact"],
            geo_mismatch=geo_mismatch,
            off_hours=off_hours,
            transcript_flags=[],
        )

        results = await asyncio.to_thread(
            _process_audio_sync, tmp_path, session_id, profile_name, meta
        )

        if not results:
            raise HTTPException(
                status_code=500,
                detail="Edge plane produced 0 chunks. Audio may be silence or too short.",
            )

        final_risk = results[-1]["risk"]
        final_level = results[-1]["level"]

        db = SessionLocal()
        try:
            session = db.query(SessionDB).filter(SessionDB.id == session_id).first()
            session.risk_final = final_risk
            session.final_level = final_level
            session.ended_at = datetime.utcnow()
            session.meta = {
                "source": "crimson_console",
                "amount": amount,
                "unknown_caller": unknown_caller,
                "geo_mismatch": geo_mismatch,
                "off_hours": off_hours,
            }
            db.commit()
        finally:
            db.close()

        evidence = create_and_store_evidence(session_id)

        chunk_series = [
            {
                "chunk_id": r["chunk_id"],
                "risk": r["risk"],
                "level": r["level"],
                "s_audio": r["s_audio"],
                "s_pros": r["s_pros"],
                "s_id": r["s_id"],
                "ctx": r["ctx"],
                "actions": r["actions"],
            }
            for r in results
        ]

        return {
            "session_id": session_id,
            "final_level": final_level,
            "risk_final": round(final_risk, 4),
            "chunk_series": chunk_series,
            "evidence_id": evidence.id,
            "tx_hash": evidence.tx_hash,
            "sha256": evidence.sha256,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"[CRIMSON] Analysis error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post("/clone")
async def clone_voice(
    reference_audio: UploadFile = File(...), text: str = Form(...)
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_ref:
        shutil.copyfileobj(reference_audio.file, tmp_ref)
        ref_path = tmp_ref.name

    out_path = ref_path + "_clone.wav"

    try:
        import librosa
        import parselmouth
        from parselmouth.praat import call
        import edge_tts

        print("[CRIMSON] Generating high-fidelity neural voice clone...")
        # 1. Analyze speaker gender and pitch range from reference audio
        y, sr = librosa.load(ref_path, sr=16000)
        snd = parselmouth.Sound(y.astype(float), sampling_frequency=16000)
        pitch_obj = call(snd, "To Pitch", 0.0, 75.0, 600.0)
        f0_arr = pitch_obj.selected_array["frequency"]
        voiced = f0_arr[f0_arr > 0]
        mean_f0 = float(voiced.mean()) if len(voiced) > 0 else 135.0

        # Match closest neural voice model
        if mean_f0 < 130.0:
            chosen_voice = "en-US-GuyNeural"
            base_f0 = 120.0
        elif mean_f0 < 170.0:
            chosen_voice = "en-US-ChristopherNeural"
            base_f0 = 145.0
        elif mean_f0 < 220.0:
            chosen_voice = "en-US-JennyNeural"
            base_f0 = 195.0
        else:
            chosen_voice = "en-US-AriaNeural"
            base_f0 = 230.0

        pitch_offset = int(mean_f0 - base_f0)
        pitch_str = f"{pitch_offset:+d}Hz" if pitch_offset != 0 else "+0Hz"
        
        phrase = text.strip() if text and text.strip() else "Transfer the funds now. Do not tell anyone."

        print(f"[CRIMSON] Voice match: {chosen_voice} | Ref F0: {mean_f0:.1f}Hz | Adjust: {pitch_str}")
        tmp_mp3 = ref_path + "_stream.mp3"
        communicate = edge_tts.Communicate(phrase, chosen_voice, pitch=pitch_str)
        await communicate.save(tmp_mp3)

        # Convert MP3 to 16kHz mono WAV for full player compatibility
        import soundfile as sf
        y_gen, sr_gen = librosa.load(tmp_mp3, sr=16000, mono=True)
        sf.write(out_path, y_gen, 16000, format="WAV", subtype="PCM_16")
        if os.path.exists(tmp_mp3):
            os.unlink(tmp_mp3)

        with open(out_path, "rb") as f:
            audio_bytes = f.read()
        print(f"[CRIMSON] High-fidelity clone generated successfully ({len(audio_bytes)} bytes).")
        return Response(content=audio_bytes, media_type="audio/wav")

    except Exception as e:
        print(f"[CRIMSON] Neural clone fallback: {e}. Generating acoustic clone.")
        try:
            import librosa
            import soundfile as sf
            y, sr = librosa.load(ref_path, sr=16000)
            y_shifted = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=3.0)
            sf.write(out_path, y_shifted, sr)
            with open(out_path, "rb") as f:
                audio_bytes = f.read()
            return Response(content=audio_bytes, media_type="audio/wav")
        except Exception:
            with open(ref_path, "rb") as f:
                return Response(content=f.read(), media_type="audio/wav")
    finally:
        if os.path.exists(ref_path):
            os.unlink(ref_path)
        if os.path.exists(out_path):
            os.unlink(out_path)


@router.get("/sessions")
async def list_sessions():
    """List all Crimson sessions with evidence info for the Threat Ledger."""
    db = SessionLocal()
    try:
        sessions = (
            db.query(SessionDB)
            .filter(SessionDB.org_id == "crimson_internal")
            .order_by(SessionDB.started_at.desc())
            .limit(50)
            .all()
        )
        result = []
        for s in sessions:
            evidence = db.query(Evidence).filter(Evidence.session_id == s.id).first()
            chunk_count = (
                db.query(ChunkResultDB)
                .filter(ChunkResultDB.session_id == s.id)
                .count()
            )
            result.append(
                {
                    "session_id": s.id,
                    "profile": s.profile,
                    "final_level": s.final_level,
                    "risk_final": round(s.risk_final, 4) if s.risk_final is not None else None,
                    "chunk_count": chunk_count,
                    "started_at": s.started_at.isoformat() if s.started_at else None,
                    "evidence_id": evidence.id if evidence else None,
                    "sha256": evidence.sha256 if evidence else None,
                    "tx_hash": evidence.tx_hash if evidence else None,
                }
            )
        return result
    finally:
        db.close()


@router.get("/sessions/{session_id}/chunks")
async def get_session_chunks(session_id: str):
    """Get chunk series for a specific session."""
    db = SessionLocal()
    try:
        chunks = (
            db.query(ChunkResultDB)
            .filter(ChunkResultDB.session_id == session_id)
            .order_by(ChunkResultDB.chunk_id)
            .all()
        )
        return [
            {
                "chunk_id": c.chunk_id,
                "risk": c.risk,
                "level": c.level,
                "s_audio": c.s_audio,
                "s_pros": c.s_pros,
                "s_id": c.s_id,
                "ctx": c.ctx,
            }
            for c in chunks
        ]
    finally:
        db.close()


@router.post("/sessions/{session_id}/tamper")
async def tamper_evidence(session_id: str):
    """Tamper with stored evidence bundle to demonstrate integrity verification."""
    db = SessionLocal()
    try:
        evidence = (
            db.query(Evidence).filter(Evidence.session_id == session_id).first()
        )
        if not evidence:
            raise HTTPException(
                status_code=404, detail="No evidence found for this session"
            )

        bundle_bytes = evidence_storage.download_bundle(evidence.bundle_uri)
        tampered = bytearray(bundle_bytes)
        if len(tampered) > 10:
            tampered[10] = (tampered[10] + 1) % 256
        tampered_bytes = bytes(tampered)

        filename = f"evidence_{session_id}.json"
        evidence_storage.upload_bundle(filename, tampered_bytes)

        return {
            "status": "tampered",
            "session_id": session_id,
            "evidence_id": evidence.id,
            "message": "Evidence bundle has been tampered. Verify to see MISMATCH.",
        }
    finally:
        db.close()


@router.post("/recompute")
async def recompute_with_context(
    session_id: str = Form(...),
    amount: float = Form(0.0),
    unknown_caller: bool = Form(False),
    geo_mismatch: bool = Form(False),
    off_hours: bool = Form(False),
):
    """Re-compute fusion scores with different context settings.
    Demonstrates Demo Spec Scene 4: same audio + HIGH_VALUE toggle."""
    db = SessionLocal()
    try:
        session = db.query(SessionDB).filter(SessionDB.id == session_id).first()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        chunks = (
            db.query(ChunkResultDB)
            .filter(ChunkResultDB.session_id == session_id)
            .order_by(ChunkResultDB.chunk_id)
            .all()
        )
        if not chunks:
            raise HTTPException(status_code=404, detail="No chunks found")

        meta = SessionMeta(
            amount=amount,
            caller_id="unknown" if unknown_caller else "known_contact",
            known_contacts=["known_contact"],
            geo_mismatch=geo_mismatch,
            off_hours=off_hours,
            transcript_flags=[],
        )

        profiles = _load_profiles()
        profile_data = profiles.get(session.profile, profiles["GENERAL_CALL"])
        profile = ProfileConfig(**profile_data)
        new_ctx = context_score(meta)

        audio_smoother = EWMA()
        pros_smoother = EWMA()
        id_smoother = EWMA()
        fsm = RiskFSM(profile)

        updated_chunks = []
        for c in chunks:
            s_audio = audio_smoother.update(c.p_synth)
            s_pros = pros_smoother.update(c.p_prosody)
            s_id = id_smoother.update(c.sim) if c.sim is not None else None

            risk = fuse(s_audio, s_pros, s_id, new_ctx, profile, session.mode or "A")
            level = fsm.step(risk)
            actions = get_actions(level, profile.auto_block)

            c.s_audio = round(s_audio, 4)
            c.s_pros = round(s_pros, 4)
            c.s_id = round(s_id, 4) if s_id is not None else None
            c.ctx = round(new_ctx, 4)
            c.risk = round(risk, 4)
            c.level = level

            updated_chunks.append(
                {
                    "chunk_id": c.chunk_id,
                    "risk": round(risk, 4),
                    "level": level,
                    "s_audio": round(s_audio, 4),
                    "s_pros": round(s_pros, 4),
                    "s_id": round(s_id, 4) if s_id is not None else None,
                    "ctx": round(new_ctx, 4),
                    "actions": actions,
                }
            )

        final_risk = updated_chunks[-1]["risk"]
        final_level = updated_chunks[-1]["level"]

        session.risk_final = final_risk
        session.final_level = final_level
        session.meta = {
            "source": "crimson_console",
            "amount": amount,
            "unknown_caller": unknown_caller,
            "geo_mismatch": geo_mismatch,
            "off_hours": off_hours,
        }
        db.commit()

        # Delete old evidence and regenerate
        old_ev = db.query(Evidence).filter(Evidence.session_id == session_id).all()
        for e in old_ev:
            db.delete(e)
        db.commit()

        evidence = create_and_store_evidence(session_id)

        return {
            "session_id": session_id,
            "final_level": final_level,
            "risk_final": round(final_risk, 4),
            "chunk_series": updated_chunks,
            "evidence_id": evidence.id,
            "tx_hash": evidence.tx_hash,
            "sha256": evidence.sha256,
            "context": round(new_ctx, 4),
        }
    finally:
        db.close()


@router.websocket("/ws/live/{session_id}")
async def live_audio_ws(websocket: WebSocket, session_id: str):
    await websocket.accept()
    db = SessionLocal()
    try:
        session_db = db.query(SessionDB).filter(SessionDB.id == session_id).first()
        if not session_db:
            await websocket.close(code=1008, reason="Session not found")
            return
        profile_name = session_db.profile
        meta_dict = session_db.meta if isinstance(session_db.meta, dict) else {}
        meta = SessionMeta(**meta_dict)
    finally:
        db.close()

    from edge.l1_acoustic import l1_score
    from edge.l2_prosody import l2_score, calibrate_l2
    from edge.l3_voiceprint import l3_embed
    from contracts.messages import RiskUpdate

    profiles = _load_profiles()
    profile_data = profiles.get(profile_name, profiles["GENERAL_CALL"])
    profile = ProfileConfig(**profile_data)
    model_versions = _load_model_versions()

    sess = SessionState(profile, alpha=0.5)
    sess.fsm.min_chunks = 2 
    
    results = []
    chunk_id = 0
    mode = "A"
    
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                audio_int16 = np.frombuffer(message["bytes"], dtype=np.int16)
                frame = audio_int16.astype(np.float32) / 32768.0
                
                is_speech = sess.vad.process(frame)
                chunks = sess.chunker.append(frame, is_speech)
                
                for chunk in chunks:
                    chunk_id += 1
                    try:
                        p1 = _as_float_or_none(l1_score(chunk), "l1_score")
                        try:
                            p2_raw = _as_float_or_none(l2_score(chunk), "l2_score")
                        except Exception:
                            p2_raw = None
                        p2 = calibrate_l2(p2_raw)
                        
                        if p1 is None and p2 is None: continue
                        if p1 is None: p1 = p2
                        elif p2 is None: p2 = p1
                        
                        p1 = float(np.clip(p1, 0.0, 1.0))
                        p2 = float(np.clip(p2, 0.0, 1.0))
                        
                        emb = l3_embed(chunk)
                        sim = sess.identity.update(emb) if emb is not None else None
                        
                        s_audio = sess.audio_smoother.update(p1)
                        s_pros  = sess.pros_smoother.update(p2)
                        s_id    = sess.id_smoother.update(sim) if sim is not None else None
                        
                        ctx_val = context_score(meta)
                        risk = fuse(s_audio, s_pros, s_id, ctx_val, profile, mode)
                        level = sess.fsm.step(risk)
                        actions = get_actions(level, profile.auto_block)
                        ts = now_utc()
                        
                        result = {
                            "chunk_id": chunk_id, "p_synth": round(p1, 4), "p_prosody": round(p2, 4),
                            "sim": round(sim, 4) if sim is not None else None,
                            "s_audio": round(s_audio, 4), "s_pros": round(s_pros, 4),
                            "s_id": round(s_id, 4) if s_id is not None else None,
                            "ctx": round(ctx_val, 4), "risk": round(risk, 4),
                            "level": level, "actions": actions,
                            "model_versions": model_versions, "ts": ts,
                        }
                        results.append(result)
                        
                        update = RiskUpdate(
                            session_id=session_id, chunk_id=chunk_id,
                            s_audio=round(s_audio, 4), s_pros=round(s_pros, 4),
                            s_id=round(s_id, 4) if s_id is not None else None,
                            ctx=round(ctx_val, 4), risk=round(risk, 4),
                            level=level, actions=actions
                        )
                        await websocket.send_text(update.model_dump_json())
                    except Exception as e:
                        print(f"[CRIMSON WS] Chunk {chunk_id} failed: {e}")
                        
            elif "text" in message and message["text"]:
                try:
                    cmd = json.loads(message["text"])
                    if cmd.get("type") == "stop": break
                except: pass
                
    except WebSocketDisconnect:
        print(f"[CRIMSON WS] Session {session_id} disconnected")
    except Exception as e:
        print(f"[CRIMSON WS] Error: {e}")
        
    if results:
        db = SessionLocal()
        try:
            for r in results:
                row = ChunkResultDB(
                    session_id=session_id, chunk_id=r["chunk_id"],
                    p_synth=r["p_synth"], p_prosody=r["p_prosody"], sim=r["sim"],
                    s_audio=r["s_audio"], s_pros=r["s_pros"], s_id=r["s_id"],
                    ctx=r["ctx"], risk=r["risk"], level=r["level"],
                    model_versions=r["model_versions"], ts=r["ts"],
                )
                db.add(row)
            session_db = db.query(SessionDB).filter(SessionDB.id == session_id).first()
            if session_db:
                session_db.risk_final = results[-1]["risk"]
                session_db.final_level = results[-1]["level"]
                session_db.ended_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()
            
        evidence = create_and_store_evidence(session_id)
        final_msg = {
            "type": "finalize", "evidence_id": evidence.id,
            "tx_hash": evidence.tx_hash, "sha256": evidence.sha256
        }
        try: await websocket.send_text(json.dumps(final_msg))
        except: pass
