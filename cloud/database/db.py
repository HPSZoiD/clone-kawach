import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import OperationalError
from .models import Base

POSTGRES_URL = os.getenv("DATABASE_URL", "postgresql://sih_user:sih_pass@localhost:5432/sih_voice")
SQLITE_URL = "sqlite:///./sih_voice_local.db"

try:
    engine = create_engine(POSTGRES_URL)
    with engine.connect() as conn:
        pass
    print("DB: Connected to Postgres.")
except OperationalError:
    print("DB: Postgres unavailable. Falling back to local SQLite.")
    engine = create_engine(SQLITE_URL, connect_args={"check_same_thread": False})

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
