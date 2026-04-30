"""
DTSR — Multi-Camera Detection Engine v3 (Event-Based Tracker + 80% Gatekeeper)
=======================================================================
"""

import cv2
import base64
import torch
import threading
import time
import requests
import sys
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ultralytics import YOLO

# =========================
# ====================================================
# CONFIG
# =============================================================================
EXPERT_MODEL = r"C:\Users\sailo\DTSR\backend\runs\detect\ambulance_v1\weights\best.pt"
BACKEND_URL  = "http://localhost:8000"
MJPEG_PORT   = 8001

DEVICE          = 0 if torch.cuda.is_available() else 'cpu'
GENERAL_CONF    = 0.55    
EXPERT_CONF     = 0.25    
EXPERT_STRICT   = 0.45    
AMBULANCE_GRACE = 6.0     
ALERT_COOLDOWN  = 2.0    
MIN_ASPECT      = 0.3
MAX_ASPECT      = 4.0
OVERLAP_THRESH  = 0.30    

# 🚨 THE GATEKEEPER: Strict minimum confidence required to send a Backend Alert
ALERT_MIN_CONF  = 0.65

MIN_BOX_AREA_FRAC  = 0.003   
SMALL_BOX_THRESH   = 0.005   
SMALL_BOX_CONF     = 0.55    

CONFIRM_FRAMES     = 2       
DENY_FRAMES        = 4       

LANE_NAMES = ["NORTH BOUND", "EAST BOUND", "SOUTH BOUND", "WEST BOUND"]

# =============================================================================
# SOURCE SELECTION
# =============================================================================
def select_sources():
    print("\n" + "="*55)
    print("  DTSR DETECTION ENGINE v3 — Source Setup")
    print("="*55)
    print("\n  1. Webcam / USB Camera")
    print("  2. Video Files\n")

    while True:
        choice = input("  Select mode [1/2]: ").strip()
        if choice in ("1", "2"): break
        print("  Please enter 1 or 2.")

    sources = []

    if choice == "1":
        print("\n  Enter webcam indices (e.g. 0 1 2)")
        while True:
            raw   = input("  Camera indices: ").strip()
            parts = raw.split()
            if not parts:
                print("  Please enter at least one index."); continue
            if len(parts) > 4:
                print("  Maximum 4 cameras."); continue
            try:
                indices = [int(p) for p in parts]
            except ValueError:
                print("  Numbers only (e.g. 0 1 2)."); continue

            valid = []
            for idx in indices:
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    cap.release()
                    valid.append(idx)
                    print(f"  ✅ Camera {idx} — OK")
                else:
                    print(f"  ⚠️  Camera {idx} — failed (skipping)")

            if not valid:
                print("  No valid cameras. Try different indices."); continue

            sources = [{"id": i, "name": LANE_NAMES[i], "source": idx} for i, idx in enumerate(valid)]
            break
    else:
        print("\n  Enter 1–4 video file paths. Press Enter on empty to finish.\n")
        file_inputs = []
        for i in range(1, 5):
            raw = input(f"  File {i} path (or Enter to finish): ").strip().strip('"').strip("'")
            if not raw:
                if i == 1:
                    print("  Please provide at least one file."); continue
                break
            if not os.path.exists(raw):
                print(f"  ⚠️  Not found: {raw} — skipping"); continue
            cap = cv2.VideoCapture(raw)
            if cap.isOpened():
                cap.release()
                file_inputs.append(raw)
                print(f"  ✅ File {i} accepted")
            else:
                print(f"  ⚠️  Cannot open: {raw} — skipping")

        if not file_inputs:
            print("  No valid files. Exiting."); sys.exit()

        sources = [{"id": i, "name": LANE_NAMES[i], "source": path} for i, path in enumerate(file_inputs)]

    print(f"\n  ✅ {len(sources)} source(s) configured:")
    for s in sources:
        print(f"     [{s['id']}] {s['name']} → {s['source']}")

    try:
        requests.post(f"{BACKEND_URL}/detection/sources",
                      json={"count": len(sources), "names": [s["name"] for s in sources]},
                      timeout=2)
    except Exception:
        pass

    return sources

# =============================================================================
# SHARED STATE
# =============================================================================
frame_buffer    = {}
frame_lock      = threading.Lock()
detection_state = {}
state_lock      = threading.Lock()

def init_state(sources):
    global frame_buffer, detection_state
    for s in sources:
        frame_buffer[s["id"]] = b""
        detection_state[s["id"]] = {
            "vehicle_count":       0,
            "ambulance_detected":  False,
            "ambulance_last_seen": 0.0,
            "last_decrease":       0.0,
            "last_alert_sent":     0.0,
            "confirm_counter":     0,
            "deny_counter":        0,
            "conf_history":        [],
            "ambulances_alerted":  0,  # 🚨 NEW: Tracks the number of alerts sent during an active event
        }

# =============================================================================
# MJPEG STREAM SERVER
# =============================================================================
class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            cam_id = int(self.path.strip("/").split("/")[-1])
        except Exception:
            self.send_error(404); return

        self.send_response(200)
        self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        try:
            while True:
                with frame_lock:
                    jpg = frame_buffer.get(cam_id, b"")
                if jpg:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                time.sleep(0.04)
        except Exception:
            pass

    def log_message(self, *args):
        pass

def start_mjpeg_server():
    server = ThreadingHTTPServer(("0.0.0.0", MJPEG_PORT), MJPEGHandler)
    print(f"📡 MJPEG stream  → http://localhost:{MJPEG_PORT}/cam/<id>")
    server.serve_forever()

# =============================================================================
# HELPER: THE MATH FIX (Intersection over Minimum Area)
# =============================================================================
def get_overlap_ratio(a, b):
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb-xa) * max(0, yb-ya)
    if inter == 0: return 0.0
    
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    return inter / float(min(area_a, area_b) + 1e-6)

# =============================================================================
# API REQUESTS
# =============================================================================
def frame_to_b64(frame: "cv2.Mat") -> str:
    _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(jpg.tobytes()).decode("utf-8")

def post_ambulance_alert(cam_id, cam_name, vehicle_count, confidence, snapshot_b64):
    try:
        requests.post(
            f"{BACKEND_URL}/alert/ambulance",
            json={
                "cam_id": cam_id, "cam_name": cam_name, "vehicle_count": vehicle_count,
                "ambulance_detected": True, "confidence": confidence, "snapshot_b64": snapshot_b64,
            },
            timeout=3.0
        )
    except Exception as e:
        print(f"  [POST] Alert failed cam {cam_id}: {e}")

def post_cleared(cam_id):
    try:
        requests.post(
            f"{BACKEND_URL}/alert/ambulance",
            json={"cam_id": cam_id, "ambulance_detected": False,
                  "vehicle_count": detection_state[cam_id]["vehicle_count"], "confidence": 0.0},
            timeout=2.0
        )
    except Exception:
        pass

def post_detection_update(cam_id, vehicle_count, ambulance_detected):
    try:
        requests.post(
            f"{BACKEND_URL}/detection/update",
            json={"cam_id": cam_id, "vehicle_count": vehicle_count, "ambulance_detected": ambulance_detected},
            timeout=1.0
        )
    except Exception:
        pass

# =============================================================================
# MAIN DETECTION LOOP
# =============================================================================
def run_detection(sources, general_net, expert_net, ambulance_ids):
    caps = []
    for s in sources:
        cap = cv2.VideoCapture(s["source"])
        caps.append(cap if cap.isOpened() else None)
        if not cap.isOpened():
            print(f"⚠️  Could not open source {s['id']}: {s['source']}")

    last_light_post = {s["id"]: 0.0 for s in sources}

    COLORS = {
        "ambulance": (0, 0, 255),
        "vehicle":   (0, 200, 0),
        "bar_idle":  (20, 20, 20),
        "bar_alert": (0, 0, 180),
    }

    while True:
        for idx, s in enumerate(sources):
            cap = caps[idx]
            if cap is None: continue

            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue

            cam_id   = s["id"]
            cam_name = s["name"]
            now      = time.time()
            h, w     = frame.shape[:2]
            
            # --- 1. GENERAL MODEL ---
            general_results = general_net(frame, conf=GENERAL_CONF, device=DEVICE, verbose=False, iou=0.40)
            raw_general_boxes = []
            
            for box in general_results[0].boxes:
                cls   = int(box.cls[0])
                label = general_net.names.get(cls, "")
                conf  = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0])

                if label in ("car","truck","bus","motorcycle","person","vehicle"):
                    raw_general_boxes.append({"box":(x1,y1,x2,y2), "label":label, "conf":conf})

            general_boxes = []
            for b in sorted(raw_general_boxes, key=lambda x: -x["conf"]):
                if not any(get_overlap_ratio(b["box"], kept["box"]) > 0.45 for kept in general_boxes):
                    general_boxes.append(b)

            vehicle_count = sum(1 for g in general_boxes if g["label"] != "person")

            with state_lock:
                prev = detection_state[cam_id]["vehicle_count"]
                if vehicle_count < prev:
                    if now - detection_state[cam_id]["last_decrease"] >= 3.0:
                        vehicle_count = max(vehicle_count, prev - 1)
                        detection_state[cam_id]["last_decrease"] = now
                    else:
                        vehicle_count = prev

            # --- 2. EXPERT MODEL ---
            expert_results = expert_net(frame, conf=EXPERT_CONF, device=DEVICE, verbose=False, iou=0.35)
            
            valid_ambulances = []
            amb_found = False
            best_conf = 0.0

            for box in expert_results[0].boxes:
                det_cls  = int(box.cls[0])
                det_conf = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0])

                bw, bh = x2-x1, y2-y1
                if bh == 0 or not (MIN_ASPECT <= bw/bh <= MAX_ASPECT): continue

                box_frac = (bw * bh) / max(w * h, 1)
                if box_frac < 0.0005: continue

                exp_box  = (x1,y1,x2,y2)
                vetoed   = False
                req_conf = SMALL_BOX_CONF if box_frac < SMALL_BOX_THRESH else EXPERT_CONF

                for g in general_boxes:
                    if get_overlap_ratio(exp_box, g["box"]) > OVERLAP_THRESH:
                        if g["label"] == "person":
                            vetoed = True; break
                        elif g["label"] in ("bus","truck"):
                            req_conf = EXPERT_STRICT

                if vetoed or det_conf < req_conf: continue

                if det_cls in ambulance_ids or "ambulance" in expert_net.names.get(det_cls,"").lower():
                    amb_found = True
                    valid_ambulances.append({"box": exp_box, "conf": det_conf})
                    best_conf = max(best_conf, det_conf)

            # --- 3. DRAWING & SUPPRESSION ---
            draw_items = []
            
            for g in general_boxes:
                if g["label"] == "person": continue 
                
                is_suppressed = False
                for amb in valid_ambulances:
                    if get_overlap_ratio(g["box"], amb["box"]) > 0.40:
                        is_suppressed = True
                        break
                        
                if not is_suppressed:
                    bx1, by1, bx2, by2 = g["box"]
                    draw_items.append((bx1, by1, bx2, by2, f"{g['label']} {int(g['conf']*100)}%", COLORS["vehicle"], 2))

            for amb in valid_ambulances:
                bx1, by1, bx2, by2 = amb["box"]
                draw_items.append((bx1, by1, bx2, by2, f"AMBULANCE {int(amb['conf']*100)}%", COLORS["ambulance"], 4))
                
            draw_items.sort(key=lambda d: 1 if "AMBULANCE" in d[4] else 0)

            # --- 4. STATE TRACKING ---
            with state_lock:
                ds       = detection_state[cam_id]
                prev_amb = ds["ambulance_detected"]

                if amb_found:
                    ds["confirm_counter"] += 1
                    ds["deny_counter"]     = 0
                    ds["ambulance_last_seen"] = now
                    ds["conf_history"].append(best_conf)
                    if len(ds["conf_history"]) > 5: ds["conf_history"].pop(0)
                    if ds["confirm_counter"] >= CONFIRM_FRAMES:
                        ds["ambulance_detected"] = True
                else:
                    ds["confirm_counter"]  = 0
                    ds["deny_counter"]    += 1
                    if ds["deny_counter"] >= DENY_FRAMES:
                        ds["ambulance_detected"] = False
                        ds["conf_history"]       = []

                ds["vehicle_count"] = vehicle_count
                is_ambulance    = ds["ambulance_detected"]

            # --- 5. ALERTS & UI (THE NEW EVENT MEMORY TRACKER) ---
            
            # Find ambulances breaking the strict 80% mark
            ready_to_alert = [a for a in valid_ambulances if a["conf"] > ALERT_MIN_CONF]
            current_high_conf_count = len(ready_to_alert)

            with state_lock:
                already_alerted_count = detection_state[cam_id].get("ambulances_alerted", 0)

                # 🚨 Only trigger an alert if we see MORE high-confidence ambulances than we already alerted for!
                if is_ambulance and current_high_conf_count > already_alerted_count:
                    new_alerts_needed = current_high_conf_count - already_alerted_count
                    snap_b64 = frame_to_b64(frame)
                    
                    for i in range(new_alerts_needed):
                        # Grab the confidence of the new ambulance
                        conf = ready_to_alert[already_alerted_count + i]["conf"] if (already_alerted_count + i) < len(ready_to_alert) else best_conf
                        threading.Thread(target=post_ambulance_alert, args=(cam_id, cam_name, vehicle_count, conf, snap_b64), daemon=True).start()
                        time.sleep(0.1)

                    # Update memory so we don't spam alerts for the exact same vehicle
                    detection_state[cam_id]["ambulances_alerted"] = current_high_conf_count
                    detection_state[cam_id]["last_alert_sent"] = now
                    print(f"  [ALERT] Fired {new_alerts_needed} NEW alert(s) for {cam_name}! (Total tracked this event: {current_high_conf_count})")

            # 🚨 RESET EVENT MEMORY: Once the road clears, reset the counter for the next emergency
            if not is_ambulance and prev_amb:
                with state_lock:
                    detection_state[cam_id]["ambulances_alerted"] = 0
                threading.Thread(target=post_cleared, args=(cam_id,), daemon=True).start()
                print(f"  [CLEAR] All ambulances left {cam_name}. Resetting memory.")

            if now - last_light_post[cam_id] > 0.5:
                threading.Thread(target=post_detection_update, args=(cam_id, vehicle_count, is_ambulance), daemon=True).start()
                last_light_post[cam_id] = now

            for (x1,y1,x2,y2,label,color,thick) in draw_items:
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, thick)
                font_scale = 0.5
                (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                lx, ly = max(0, min(x1, w - tw - 6)), max(th+6, y1)
                cv2.rectangle(frame, (lx, ly-th-6), (lx+tw+4, ly), (0,0,0), -1)
                cv2.putText(frame, label, (lx+2, ly-3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)

            # 🚨 UI STATUS UPDATE
            bar_color = COLORS["bar_alert"] if is_ambulance else COLORS["bar_idle"]
            cv2.rectangle(frame, (0,0), (w,48), bar_color, -1)
            
            with state_lock:
                cc, dc = detection_state[cam_id]["confirm_counter"], detection_state[cam_id]["deny_counter"]
                alerts_sent = detection_state[cam_id].get("ambulances_alerted", 0)
            
            if is_ambulance:
                if alerts_sent > 0:
                    status = f"!! ALERT FIRED: {alerts_sent} AMBULANCE(S) !!"
                else:
                    status = f"{len(valid_ambulances)} DETECTED (Needs >80% to Alert)"
            else:
                status = f"DETECTING... {cc}/{CONFIRM_FRAMES}" if cc > 0 else "SCANNING"
            
            cv2.putText(frame, f"CAM {cam_id+1} | {cam_name} | {status}", (10,32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
            cv2.putText(frame, f"VEH: {vehicle_count}", (w-110,32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,255,180), 2)

            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            with frame_lock: frame_buffer[cam_id] = jpg.tobytes()

            cv2.imshow(f"DTSR - {cam_name}", cv2.resize(frame, (1280, 720)))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for cap in caps:
        if cap: cap.release()

if __name__ == "__main__":
    print("\n  Checking backend...", end=" ")
    for attempt in range(10):
        try:
            r = requests.get(f"{BACKEND_URL}/", timeout=2)
            if r.status_code == 200:
                print("✅ Connected"); break
        except Exception: pass
        if attempt == 9:
            print(f"\n❌ Backend not responding at {BACKEND_URL}"); sys.exit(1)
        time.sleep(1); print(".", end="", flush=True)

    print("\n  Loading models...")
    general_net = YOLO("yolov8s.pt")
    
    if not os.path.exists(EXPERT_MODEL):
        print(f"  ⚠️  Expert model not found: {EXPERT_MODEL}")
        expert_net = general_net
    else:
        expert_net = YOLO(EXPERT_MODEL)

    ambulance_ids = {k for k, v in expert_net.names.items() if "ambulance" in v.lower()}

    sources = select_sources()
    init_state(sources)

    threading.Thread(target=start_mjpeg_server, daemon=True).start()

    print(f"\n{'='*55}\n  DTSR Detection Engine v3 — Running\n{'='*55}")
    print(f"  Ctrl+C / Press 'q' on video window : stop\n")

    run_detection(sources, general_net, expert_net, ambulance_ids)