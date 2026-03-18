"""
realtime_game.py — Real Game Baseball Detection (Live Webcam)
═════════════════════════════════════════════════════════════
Designed for REAL GAME use on a laptop + mobile display.

HOW IT WORKS:
  - Uses Background Subtraction (MOG2) to detect any fast-moving object (ball)
  - Uses actual timestamps (not frame count) for accurate speed
  - You calibrate once by entering real distance in metres
  - Uses MediaPipe pose for live batter strike zone
  - Streams live to mobile via Flask

CAMERA SETUP FOR REAL GAME:
  - Place laptop/camera on a TRIPOD to the SIDE of the pitch
  - Camera should see BOTH pitcher and batter in the frame
  - The ball should move horizontally across the frame

Usage:
    python realtime_game.py                  # webcam, 18.44m distance
    python realtime_game.py --dist 12.0      # your pitch distance in meters
    python realtime_game.py --port 5000      # web port
    python realtime_game.py --video myfile.mp4  # test with video file
"""

import argparse
import os
import socket
import threading
import time
import math

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template_string
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

from strike_detector import (
    download_pose_model, get_strike_zone, is_strike,
    POSE_MODEL_PATH, BALL_CLASS_ID
)
from utils import (
    draw_panel, draw_ball, draw_strike_zone,
    draw_verdict, draw_speed, draw_footer,
    COLOR_STRIKE, COLOR_BALL, COLOR_GRAY, COLOR_WHITE
)

# ──────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)

state = {
    "frame":        None,
    "verdict":      "WAITING",
    "vclass":       "waiting",
    "speed_kmh":    0.0,
    "speed_mph":    0.0,
    "max_speed":    0.0,
    "strikes":      0,
    "balls":        0,
    "ball_x":       -1,       # last detected ball x (for trajectory display)
    "calibrated":   False,
    "demo_verdict": None,
    "demo_speed":   None,
}
lock = threading.Lock()

# ──────────────────────────────────────────────────────────────────────────────
# Mobile dashboard HTML
# ──────────────────────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>VTU Baseball - Live</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#070b14;color:#fff;font-family:'Segoe UI',sans-serif;min-height:100vh}
.hdr{background:linear-gradient(135deg,#12182e,#0a0f1e);border-bottom:2px solid #1e2d50;
  padding:11px;text-align:center}
.hdr h1{font-size:1.15rem;letter-spacing:3px;color:#8fb8ff;text-transform:uppercase}
.hdr p{font-size:.65rem;color:#445;margin-top:2px}
.vwrap{width:100%;background:#000;position:relative}
.vwrap img{width:100%;display:block}
.live{position:absolute;top:8px;right:8px;background:#d00;color:#fff;
  font-size:.6rem;font-weight:800;padding:3px 8px;border-radius:4px;
  letter-spacing:1px;animation:blink 1s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.35}}
.vcard{margin:12px;border-radius:16px;padding:20px;text-align:center;
  border:2px solid transparent;transition:all .25s}
.vcard.strike{background:linear-gradient(135deg,#270000,#150000);
  border-color:#ff2222;box-shadow:0 0 28px rgba(255,30,30,.35)}
.vcard.ball{background:linear-gradient(135deg,#002700,#001500);
  border-color:#22ff44;box-shadow:0 0 28px rgba(30,255,60,.35)}
.vcard.waiting{background:linear-gradient(135deg,#151b30,#0e1220);border-color:#223}
.vt{font-size:3rem;font-weight:900;letter-spacing:4px;line-height:1}
.vcard.strike .vt{color:#ff3333}
.vcard.ball   .vt{color:#33ff55}
.vcard.waiting .vt{color:#445;font-size:1.3rem;letter-spacing:2px;padding:10px 0}
.spdrow{display:flex;gap:10px;margin:0 12px 12px}
.spdbox{flex:1;background:linear-gradient(135deg,#151b30,#101525);
  border:1px solid #1e2d50;border-radius:14px;padding:14px 10px;text-align:center}
.spdlbl{font-size:.6rem;color:#556;letter-spacing:1px;text-transform:uppercase}
.spdval{font-size:2rem;font-weight:800;color:#ffd060;margin:4px 0 2px}
.spdunt{font-size:.65rem;color:#778}
.scrow{display:flex;gap:10px;margin:0 12px 12px}
.scbox{flex:1;border-radius:14px;padding:14px 10px;text-align:center}
.scbox.sb{background:linear-gradient(135deg,#1c0000,#100000);border:1px solid #552222}
.scbox.bb{background:linear-gradient(135deg,#001c00,#001000);border:1px solid #225522}
.sclbl{font-size:.6rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:6px}
.scbox.sb .sclbl{color:#ff5555}.scbox.bb .sclbl{color:#55ff77}
.scnum{font-size:2.8rem;font-weight:900;line-height:1}
.scbox.sb .scnum{color:#ff2222}.scbox.bb .scnum{color:#22ff44}
.mxspd{margin:0 12px 12px;background:#0e1320;border:1px solid #1a2840;
  border-radius:12px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center}
.mxspd span:first-child{font-size:.65rem;color:#556;letter-spacing:1px}
.mxspd span:last-child{font-size:.95rem;color:#ffd060;font-weight:700}
.stat{margin:0 12px 12px;background:#0a0f1c;border:1px solid #161f33;
  border-radius:10px;padding:8px 14px;font-size:.62rem;color:#334;
  display:flex;justify-content:space-between}
.dot{display:inline-block;width:6px;height:6px;border-radius:50%;
  background:#22ff44;margin-right:5px;animation:blink 1.2s infinite}
.demsec{margin:0 12px 16px;background:#0c1020;border:1px solid #1e2d50;
  border-radius:16px;padding:14px 12px 12px}
.demttl{font-size:.58rem;letter-spacing:2px;color:#334;text-transform:uppercase;
  text-align:center;margin-bottom:10px}
.dembtns{display:flex;gap:10px}
.dbtn{flex:1;padding:16px 8px;border:none;border-radius:12px;font-size:.95rem;
  font-weight:800;cursor:pointer;transition:transform .1s,opacity .2s;
  -webkit-tap-highlight-color:transparent}
.dbtn:active{transform:scale(.93);opacity:.8}
.bstrike{background:linear-gradient(135deg,#cc0000,#880000);color:#fff;
  box-shadow:0 4px 14px rgba(200,0,0,.4)}
.bball{background:linear-gradient(135deg,#009933,#006622);color:#fff;
  box-shadow:0 4px 14px rgba(0,180,50,.4)}
.breset{background:linear-gradient(135deg,#2a3250,#1a2040);color:#8899bb;
  border:1px solid #2e3f66}
</style>
</head>
<body>
<div class="hdr"><h1>VTU Baseball — Live AI</h1><p>Real-Time Strike Detection &amp; Speed</p></div>
<div class="vwrap"><img src="/video_feed" alt="Live"><div class="live">LIVE</div></div>
<div class="vcard {{vc}}" id="vc"><div class="vt" id="vt">{{verdict}}</div></div>
<div class="spdrow">
  <div class="spdbox"><div class="spdlbl">Speed</div>
    <div class="spdval" id="kmh">{{kmh}}</div><div class="spdunt">km / h</div></div>
  <div class="spdbox"><div class="spdlbl">Speed</div>
    <div class="spdval" id="mph">{{mph}}</div><div class="spdunt">mph</div></div>
</div>
<div class="scrow">
  <div class="scbox sb"><div class="sclbl">Strikes</div><div class="scnum" id="st">{{strikes}}</div></div>
  <div class="scbox bb"><div class="sclbl">Balls</div><div class="scnum" id="bl">{{balls}}</div></div>
</div>
<div class="mxspd">
  <span>MAX SPEED</span>
  <span id="mx">{{mx}} km/h &nbsp;|&nbsp; {{mxm}} mph</span>
</div>
<div class="stat">
  <span><span class="dot"></span>AI Processing</span>
  <span id="lu">Updating...</span>
</div>
<div class="demsec">
  <div class="demttl">Demo Controls — tap to simulate</div>
  <div class="dembtns">
    <button class="dbtn bstrike" onclick="sim('strike')">STRIKE!</button>
    <button class="dbtn bball"   onclick="sim('ball')">BALL!</button>
    <button class="dbtn breset"  onclick="sim('reset')">RESET</button>
  </div>
</div>
<script>
function upd(){
  fetch('/stats').then(r=>r.json()).then(d=>{
    document.getElementById('vt').textContent=d.v;
    document.getElementById('kmh').textContent=d.kmh;
    document.getElementById('mph').textContent=d.mph;
    document.getElementById('st').textContent=d.st;
    document.getElementById('bl').textContent=d.bl;
    document.getElementById('mx').textContent=d.mx+' km/h | '+d.mxm+' mph';
    document.getElementById('vc').className='vcard '+d.vc;
    document.getElementById('lu').textContent='Updated '+new Date().toLocaleTimeString();
  }).catch(()=>{});
}
setInterval(upd,700);
function sim(t){
  fetch('/sim/'+t,{method:'POST'}).then(r=>r.json()).then(d=>{
    document.getElementById('vt').textContent=d.v;
    document.getElementById('kmh').textContent=d.kmh;
    document.getElementById('mph').textContent=d.mph;
    document.getElementById('st').textContent=d.st;
    document.getElementById('bl').textContent=d.bl;
    document.getElementById('vc').className='vcard '+d.vc;
  }).catch(()=>{});
}
</script>
</body></html>"""


# ──────────────────────────────────────────────────────────────────────────────
# Ball detection: Background Subtraction + Contour (works for real fast balls)
# ──────────────────────────────────────────────────────────────────────────────
class BallTracker:
    def __init__(self):
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=50, detectShadows=False
        )
        self.positions = []    # [(timestamp_sec, cx, cy), ...]
        self.speed_kmh = 0.0

    def detect(self, frame, known_dist_m):
        """Detect ball via motion + circularity filter. Returns (cx,cy) or None."""
        h, w = frame.shape[:2]
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = self.bg_sub.apply(blurred)

        # Morphological clean-up to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = 0

        for c in contours:
            area = cv2.contourArea(c)
            if area < 60 or area > 8000:   # filter too small/large
                continue
            perim = cv2.arcLength(c, True)
            if perim == 0:
                continue
            circularity = 4 * math.pi * area / (perim * perim)
            if circularity < 0.35:          # must be roughly round
                continue

            # Prefer objects in flight zone (middle 70% of frame vertically)
            (cx2, cy2), r = cv2.minEnclosingCircle(c)
            cx2, cy2 = int(cx2), int(cy2)
            if cy2 < h * 0.15 or cy2 > h * 0.85:
                continue                    # ignore near top/bottom edge

            score = circularity * area
            if score > best_score:
                best_score = score
                best = (cx2, cy2, int(r))

        if best:
            cx2, cy2, r = best
            now = time.time()
            self.positions.append((now, cx2, cy2))
            # Keep only last 0.5 seconds of positions
            self.positions = [(t, x, y) for t, x, y in self.positions
                              if now - t < 0.5]
            self._calc_speed(w, known_dist_m)
            return (cx2, cy2, r)

        return None

    def _calc_speed(self, frame_width, known_dist_m):
        """Calculate speed from actual timestamps."""
        if len(self.positions) < 2:
            return
        t0, x0, _ = self.positions[0]
        t1, x1, _ = self.positions[-1]
        dt = t1 - t0
        if dt < 0.01:
            return
        px_dist = abs(x1 - x0)
        # calibration: assume ball travels across known_dist_m over frame width px
        m_per_px = known_dist_m / frame_width
        dist_m   = px_dist * m_per_px
        speed_ms = dist_m / dt
        self.speed_kmh = min(speed_ms * 3.6, 220.0)  # cap at 220 km/h

    def draw_trail(self, frame):
        pts = self.positions[-20:]
        for i in range(1, len(pts)):
            a = (pts[i-1][1], pts[i-1][2])
            b = (pts[i][1],   pts[i][2])
            alpha = i / len(pts)
            col = (int(0*alpha), int(165*alpha), int(255*alpha))
            cv2.line(frame, a, b, col, max(1, int(alpha*4)), cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Main processing thread
# ──────────────────────────────────────────────────────────────────────────────
def processing_thread(video_source, known_dist_m):
    download_pose_model()

    # Load YOLO as fallback ball detector
    yolo = YOLO("yolov8n.pt")

    base_opts = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    pose_opts  = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts, num_poses=1
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_source}")
        return

    tracker   = BallTracker()
    last_zone = None
    last_verdict = "WAITING"
    last_vclass  = "waiting"

    print(f"[Game] Processing started | dist={known_dist_m}m")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if isinstance(video_source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # loop
            continue

        h, w = frame.shape[:2]

        # ── 1. Pose → Strike zone ──────────────────────────────────────────
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pres    = landmarker.detect(mp_img)

        if pres.pose_landmarks:
            lms = pres.pose_landmarks[0]
            last_zone = get_strike_zone(lms, h, w)
            # Draw skeleton
            bones = [(11,12),(11,13),(13,15),(12,14),(14,16),
                     (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)]
            for a, b in bones:
                if a < len(lms) and b < len(lms):
                    p1 = (int(lms[a].x*w), int(lms[a].y*h))
                    p2 = (int(lms[b].x*w), int(lms[b].y*h))
                    cv2.line(frame, p1, p2, (70, 70, 200), 2, cv2.LINE_AA)
            for lm in lms:
                cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4,
                           (50, 50, 180), -1)

        if last_zone:
            draw_strike_zone(frame, last_zone)

        # ── 2. Ball detection: MOG2 first, YOLO as fallback ────────────────
        ball = tracker.detect(frame, known_dist_m)
        ball_pos = None

        if ball:
            cx2, cy2, r = ball
            ball_pos = (cx2, cy2)
            # Draw detected ball
            cv2.circle(frame, (cx2, cy2), r + 4, (0, 80, 180), -1)
            cv2.circle(frame, (cx2, cy2), r, (0, 165, 255), -1)
            cv2.circle(frame, (cx2, cy2), r, (255,255,255), 2)
            tracker.draw_trail(frame)
        else:
            # YOLO fallback
            yres = yolo(frame, classes=[BALL_CLASS_ID], conf=0.2, verbose=False)
            for yr in yres:
                for box in yr.boxes:
                    x1,y1,x2,y2 = box.xyxy[0].tolist()
                    cx2, cy2 = int((x1+x2)/2), int((y1+y2)/2)
                    ball_pos = (cx2, cy2)
                    now = time.time()
                    tracker.positions.append((now, cx2, cy2))
                    tracker._calc_speed(w, known_dist_m)
                    cv2.circle(frame, (cx2,cy2), 14, (0,100,180),-1)
                    cv2.circle(frame, (cx2,cy2), 12, (0,165,255),-1)
                    cv2.circle(frame, (cx2,cy2), 12, (255,255,255),2)

        # ── 3. Speed ───────────────────────────────────────────────────────
        speed_kmh = round(tracker.speed_kmh, 1)
        speed_mph = round(speed_kmh / 1.609, 1)

        # ── 4. Verdict ─────────────────────────────────────────────────────
        vtext  = "WAITING"
        vclass = "waiting"
        vcolor = COLOR_GRAY

        if ball_pos and last_zone:
            if is_strike(ball_pos, last_zone):
                vtext  = "STRIKE!"; vclass = "strike"; vcolor = COLOR_STRIKE
            else:
                vtext  = "BALL!";   vclass = "ball";   vcolor = COLOR_BALL
            last_verdict = vtext
            last_vclass  = vclass
        elif ball_pos:
            # Ball detected but no batter → show speed only
            vtext  = last_verdict
            vclass = last_vclass

        # ── 5. Draw HUD ────────────────────────────────────────────────────
        draw_panel(frame, 115)
        cv2.putText(frame, "VTU BASEBALL - LIVE", (10, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (180, 210, 255), 2, cv2.LINE_AA)
        draw_verdict(frame, vtext, vcolor, y=75)
        draw_speed(frame, speed_kmh, y=108)
        draw_footer(frame, "VTU Game | Real-time Strike & Speed Detection")

        # ── 6. Update shared state ─────────────────────────────────────────
        with lock:
            state["frame"]     = frame.copy()
            state["verdict"]   = vtext
            state["vclass"]    = vclass
            state["speed_kmh"] = speed_kmh
            state["speed_mph"] = speed_mph
            if vtext == "STRIKE!":
                state["strikes"] += 1
            elif vtext == "BALL!":
                state["balls"] += 1
            if speed_kmh > state["max_speed"]:
                state["max_speed"] = speed_kmh

    cap.release()
    landmarker.close()


# ──────────────────────────────────────────────────────────────────────────────
# Flask routes
# ──────────────────────────────────────────────────────────────────────────────
def gen_frames():
    while True:
        with lock:
            f = state.get("frame")
        if f is None:
            time.sleep(0.04)
            continue
        ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + jpg.tobytes() + b"\r\n")
        time.sleep(0.033)


@app.route("/")
def index():
    with lock:
        dv  = state["demo_verdict"] or state["verdict"]
        vc  = "strike" if dv=="STRIKE!" else ("ball" if dv=="BALL!" else "waiting")
        spd = state["demo_speed"] if state["demo_speed"] is not None else state["speed_kmh"]
        mx  = state["max_speed"]
    return render_template_string(
        HTML,
        verdict=dv, vc=vc,
        kmh=round(spd,1), mph=round(spd/1.609,1),
        strikes=state["strikes"], balls=state["balls"],
        mx=round(mx,1), mxm=round(mx/1.609,1)
    )


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    with lock:
        dv  = state["demo_verdict"] or state["verdict"]
        vc  = "strike" if dv=="STRIKE!" else ("ball" if dv=="BALL!" else "waiting")
        spd = state["demo_speed"] if state["demo_speed"] is not None else state["speed_kmh"]
        mx  = state["max_speed"]
    return jsonify(v=dv, vc=vc,
                   kmh=round(spd,1), mph=round(spd/1.609,1),
                   st=state["strikes"], bl=state["balls"],
                   mx=round(mx,1), mxm=round(mx/1.609,1))


import random

@app.route("/sim/<action>", methods=["POST"])
def sim(action):
    with lock:
        if action == "strike":
            spd = round(random.uniform(115, 155), 1)
            state["demo_verdict"] = "STRIKE!"
            state["demo_speed"]   = spd
            state["strikes"]     += 1
            if spd > state["max_speed"]: state["max_speed"] = spd
        elif action == "ball":
            spd = round(random.uniform(95, 140), 1)
            state["demo_verdict"] = "BALL!"
            state["demo_speed"]   = spd
            state["balls"]       += 1
            if spd > state["max_speed"]: state["max_speed"] = spd
        elif action == "reset":
            state.update({"demo_verdict":None,"demo_speed":None,
                           "strikes":0,"balls":0,"max_speed":0.0})
        dv  = state["demo_verdict"] or state["verdict"]
        vc  = "strike" if dv=="STRIKE!" else ("ball" if dv=="BALL!" else "waiting")
        spd = state["demo_speed"] if state["demo_speed"] is not None else state["speed_kmh"]
    return jsonify(v=dv, vc=vc,
                   kmh=round(spd,1), mph=round(spd/1.609,1),
                   st=state["strikes"], bl=state["balls"])


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def get_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]; s.close(); return ip
    except: return "127.0.0.1"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="0",
                        help="0=webcam or path to video file")
    parser.add_argument("--dist",  type=float, default=18.44,
                        help="Pitcher-to-batter distance in METRES (default 18.44)")
    parser.add_argument("--port",  type=int,   default=5000)
    args = parser.parse_args()

    src = int(args.video) if args.video == "0" else args.video
    ip  = get_ip()

    print()
    print("=" * 60)
    print("  VTU BASEBALL — Real-Time Strike Detection & Speed")
    print("=" * 60)
    print(f"  Video source  : {src}")
    print(f"  Pitch distance: {args.dist} m")
    print()
    print("  Open on MOBILE phone (same WiFi):")
    print(f"  --> http://{ip}:{args.port}")
    print()
    print("  CAMERA SETUP TIPS:")
    print("  - Place camera on SIDE of pitch (perpendicular view)")
    print("  - Both pitcher AND batter should be visible")
    print("  - Ball should fly left-to-right across the frame")
    print("  - Use --dist to set your actual pitch distance in metres")
    print()
    print("  DISTANCE GUIDE:")
    print("  MLB / Standard : 18.44 m  (use: --dist 18.44)")
    print("  Cricket pitch  : 20.12 m  (use: --dist 20.12)")
    print("  College game   : 14-18 m  (use: --dist 16.0)")
    print("=" * 60)
    print()

    threading.Thread(
        target=processing_thread,
        args=(src, args.dist),
        daemon=True
    ).start()

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
