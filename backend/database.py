from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

SQLALCHEMY_DATABASE_URL = "sqlite:///./dtsr.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ── 1. Officers ───────────────────────────────────────────────────────────────
class Officer(Base):
    __tablename__ = "officers"

    id           = Column(Integer, primary_key=True, index=True)
    name         = Column(String, nullable=True)
    badge_number = Column(String, unique=True, index=True)
    lat          = Column(Float, default=0.0)
    lon          = Column(Float, default=0.0)
    socket_id    = Column(String, nullable=True)
    is_active    = Column(Boolean, default=True)
    created_at   = Column(DateTime, default=datetime.utcnow)


# ── 2. Cameras / Junctions ────────────────────────────────────────────────────
class Camera(Base):
    __tablename__ = "cameras"

    id          = Column(Integer, primary_key=True, index=True)
    name        = Column(String)               # e.g. "Junction A - Hitech City"
    location    = Column(String)               # Human readable address
    lat         = Column(Float)
    lon         = Column(Float)
    is_active   = Column(Boolean, default=True)
    created_at  = Column(DateTime, default=datetime.utcnow)


# ── 3. Traffic Signals ────────────────────────────────────────────────────────
class TrafficSignal(Base):
    __tablename__ = "traffic_signals"

    id          = Column(Integer, primary_key=True, index=True)
    camera_id   = Column(Integer)              # Which camera/junction
    junction    = Column(String)               # Junction name
    status      = Column(String, default="normal")   # normal / priority / manual
    green_for   = Column(String, nullable=True)      # direction getting green
    changed_at  = Column(DateTime, default=datetime.utcnow)
    changed_by  = Column(String, default="system")   # system / admin badge


# ── 4. Alert History ──────────────────────────────────────────────────────────
class AlertHistory(Base):
    __tablename__ = "alert_history"

    id               = Column(Integer, primary_key=True, index=True)
    vehicle_type     = Column(String)          # Ambulance / Fire Truck / Police
    camera_lat       = Column(Float)
    camera_lon       = Column(Float)
    camera_name      = Column(String, nullable=True)
    officers_notified = Column(Integer, default=0)
    signal_changed   = Column(Boolean, default=False)
    detected_at      = Column(DateTime, default=datetime.utcnow)


# ── 5. Admin Logs ─────────────────────────────────────────────────────────────
class AdminLog(Base):
    __tablename__ = "admin_logs"

    id          = Column(Integer, primary_key=True, index=True)
    action      = Column(String)               # e.g. "signal_override", "officer_added"
    performed_by = Column(String)              # badge number or "system"
    details     = Column(String, nullable=True)
    timestamp   = Column(DateTime, default=datetime.utcnow)


# ── Create all tables ─────────────────────────────────────────────────────────
Base.metadata.create_all(bind=engine)