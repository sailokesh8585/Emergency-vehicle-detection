"""
DTSR Alert Backend v4.0 (Robust & Mobile-Ready)
==============================================
"""

import asyncio
import os
import time
import uuid
import base64
import json
from datetime import datetime

import uvicorn
import socketio
from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional

from database import SessionLocal, Officer, AlertHistory

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
JUNCTION_NAME = "Zone-7 Junction Alpha"
JUNCTION_LAT  = 16.5062       
JUNCTION_LNG  = 80.6480
SNAPSHOT_DIR  = "snapshots"   
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
CLEAR_GRACE   = 6.0

MAX_CAMS = 4
detection = {
    i: {"vehicle_count": 0, "ambulance_detected": False, "ambulance_last_seen": 0.0, "last_alerted": 0.0}
    for i in range(MAX_CAMS)
}

active_sources = {"count": 1, "names": ["NORTH BOUND"]}
stats = {"total_alerts": 0, "alerts_today": 0, "last_reset_date": datetime.utcnow().date()}

# ─────────────────────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────────────────────
class AmbulanceAlert(BaseModel):
    cam_id: int
    cam_name: Optional[str] = None
    vehicle_count: int = 0
    ambulance_detected: bool = False
    confidence: float = 0.0
    snapshot_b64: Optional[str] = None  

class DetectionUpdate(BaseModel):
    cam_id: int
    vehicle_count: int = 0
    ambulance_detected: bool = False

class SourcesUpdate(BaseModel):
    count: int
    names: list

class OfficerCreate(BaseModel):
    name: str
    badge_number: str
    phone: Optional[str] = None

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ─────────────────────────────────────────────────────────────
# FASTAPI + SOCKET.IO + NATIVE WS
# ─────────────────────────────────────────────────────────────
sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
fastapi_app = FastAPI(title="DTSR Alert Backend", version="4.0")

fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WS] Mobile App connected: {websocket.client}")
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"[WS] Mobile App disconnected")
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_text(json.dumps(message))
            except Exception as e:
                print(f"[WS] Broadcast error: {e}")

ws_manager = ConnectionManager()
app = socketio.ASGIApp(sio, other_asgi_app=fastapi_app)

@fastapi_app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def save_snapshot(b64_data: str) -> Optional[str]:
    try:
        jpg_bytes = base64.b64decode(b64_data)
        snap_id = str(uuid.uuid4())
        path = os.path.join(SNAPSHOT_DIR, f"{snap_id}.jpg")
        with open(path, "wb") as f:
            f.write(jpg_bytes)
        return snap_id
    except Exception as e:
        print(f"[SNAPSHOT] Error: {e}")
        return None

# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────
@fastapi_app.post("/alert/ambulance")
async def ambulance_alert(data: AmbulanceAlert, db: Session = Depends(get_db)):
    cam_id = data.cam_id
    cam_name = data.cam_name or (active_sources["names"][cam_id] if cam_id < len(active_sources["names"]) else f"CAM-{cam_id+1}")
    now = time.time()

    det = detection[cam_id]
    det["vehicle_count"] = data.vehicle_count
    det["ambulance_detected"] = data.ambulance_detected

    if data.ambulance_detected:
        det["ambulance_last_seen"] = now
        if now - det["last_alerted"] < 5.0:
            return {"status": "throttled"}
        det["last_alerted"] = now

        # ──  DB LOGGING ──
        snap_id = None
        try:
            if data.snapshot_b64:
                snap_id = save_snapshot(data.snapshot_b64)
            alert_record = AlertHistory(
                camera_id=cam_id, camera_name=cam_name, vehicle_type="ambulance",
                confidence=data.confidence, signal_changed=False, detected_at=datetime.utcnow()
            )
            db.add(alert_record)
            db.commit()
            stats["total_alerts"] += 1
            stats["alerts_today"] += 1
        except Exception as e:
            print(f"[DB ERROR] Log failed but continuing alert: {e}")

        # ── 🚨 BROADCAST TO PHONE ──
        payload = {
            "cam_id": cam_id, "cam_name": cam_name, "confidence": round(data.confidence * 100, 1),
            "timestamp": datetime.utcnow().isoformat() + "Z", "junction_name": JUNCTION_NAME,
            "junction_lat": JUNCTION_LAT, "junction_lng": JUNCTION_LNG,
            "snapshot_id": snap_id, "vehicle_count": data.vehicle_count,
        }
        await sio.emit("ambulance_alert", payload)
        await ws_manager.broadcast({"type": "ambulance_alert", "data": payload})
        
        print(f"[ALERT] 🚨 Sent to Phone! cam={cam_name}")
        return {"status": "alerted", "snapshot_id": snap_id}
    else:
        if now - det["ambulance_last_seen"] > CLEAR_GRACE and det["ambulance_last_seen"] > 0:
            det["ambulance_last_seen"] = 0.0
            clear_payload = {"cam_id": cam_id, "cam_name": cam_name, "timestamp": datetime.utcnow().isoformat() + "Z"}
            await sio.emit("ambulance_cleared", clear_payload)
            await ws_manager.broadcast({"type": "ambulance_cleared", "data": clear_payload})
        return {"status": "ok"}

@fastapi_app.post("/detection/update")
async def detection_update(data: DetectionUpdate):
    update_payload = {"cam_id": data.cam_id, "vehicle_count": data.vehicle_count, "ambulance_detected": data.ambulance_detected}
    await sio.emit("detection_update", update_payload)
    await ws_manager.broadcast({"type": "detection_update", "data": update_payload})
    return {"status": "ok"}

@fastapi_app.post("/detection/sources")
async def set_sources(data: SourcesUpdate):
    active_sources["count"], active_sources["names"] = data.count, data.names
    payload = {"count": data.count, "names": data.names}
    await sio.emit("sources_update", payload)
    await ws_manager.broadcast({"type": "sources_update", "data": payload})
    return {"status": "ok"}

@fastapi_app.get("/detection/sources")
def get_sources(): return active_sources

@fastapi_app.get("/")
def root(): return {"status": "DTSR Alert Backend v4.0 Online"}

# ─────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=False, log_level="warning")