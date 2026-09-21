import uuid
from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, LargeBinary, JSON
from sqlalchemy.orm import declarative_base

Base = declarative_base()

def new_id():
    return uuid.uuid4().hex

class Session(Base):
    __tablename__ = "sessions"
    id = Column(String, primary_key=True, default=new_id)
    org_id = Column(String, nullable=False)
    profile = Column(String, nullable=False)
    mode = Column(String, nullable=False)
    meta = Column(JSON)
    started_at = Column(DateTime, default=datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)
    final_level = Column(String, nullable=True)
    risk_final = Column(Float, nullable=True)

class ChunkResultDB(Base):
    __tablename__ = "chunk_results"
    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    chunk_id = Column(Integer, nullable=False)
    p_synth = Column(Float)
    p_prosody = Column(Float)
    sim = Column(Float, nullable=True)
    s_audio = Column(Float)
    s_pros = Column(Float)
    s_id = Column(Float, nullable=True)
    ctx = Column(Float)
    risk = Column(Float)
    level = Column(String)
    model_versions = Column(JSON)
    ts = Column(String, nullable=False)

class Enrollment(Base):
    __tablename__ = "enrollments"
    id = Column(String, primary_key=True, default=new_id)
    org_id = Column(String, nullable=False)
    user_id = Column(String, nullable=False)
    embedding = Column(LargeBinary)
    consent_ref = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

class Evidence(Base):
    __tablename__ = "evidence"
    id = Column(String, primary_key=True, default=new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    bundle_uri = Column(String, nullable=False)
    sha256 = Column(String, nullable=False)
    tx_hash = Column(String, nullable=True)
    anchored_at = Column(DateTime, nullable=True)

class ModelRegistry(Base):
    __tablename__ = "model_registry"
    id = Column(String, primary_key=True, default=new_id)
    layer = Column(String, nullable=False)
    version = Column(String, nullable=False)
    source_id = Column(String)
    eer = Column(Float)
    onnx_path = Column(String)
    status = Column(String)

class AuditEvent(Base):
    __tablename__ = "audit_events"
    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=True)
    actor = Column(String, nullable=False)
    action = Column(String, nullable=False)
    detail = Column(JSON)
    ts = Column(DateTime, default=datetime.utcnow)
