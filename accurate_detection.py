"""
accurate_detection.py
═════════════════════
ACCURATE Baseball Strike Zone + Speed Detection
Uses 3-layer ball detection for maximum accuracy:
  Layer 1: YOLOv8   (AI object detection — most accurate)
  Layer 2: MOG2     (background subtraction — catches fast motion)
  Layer 3: HoughCircles (circle detector — geometric fallback)
  + Kalman Filter   (predicts ball when momentarily missed)

VERDICT RULES (accurate):
  - Ball must travel at least 20% of frame width (real pitch, not noise)
  - Only triggers once per pitch (auto-resets after 2 sec)
  - STRIKE = ball center inside batter's strike zone box
  - BALL   = ball detected but outside zone

CAMERA SETUP:
  ✅ Place camera on SIDE of pitch — perpendicular view
  ✅ Both pitcher + batter visible  
  ✅ Ball travels left→right (or right→left) across frame
  ✅ Better lighting = better ball detection

Usage:
  python accurate_detection.py                       # webcam, local window only
  python accurate_detection.py --web                 # also stream to mobile
  python accurate_detection.py --video Baseball3d.mp4 --web
  python accurate_detection.py --dist 16.0 --web     # your pitch distance
"""

import argparse
import math
import os
import socket
import threading
import time
import random

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

from strike_detector import (
    download_pose_model, get_strike_zone, is_strike,
    POSE_MODEL_PATH, BALL_CLASS_ID
)
from utils import (
    draw_strike_zone, draw_verdict, draw_speed, draw_panel, draw_footer,
    COLOR_STRIKE, COLOR_BALL, COLOR_GRAY, COLOR_WHITE, COLOR_ZONE
)

# ─── CONFIG ───────────────────────────────────────────────────────────────────
YOLO_CONF         = 0.20      # YOLO confidence threshold (lower = more detections)
MOG_THRESHOLD     = 40        # Background subtraction sensitivity
MIN_BALL_AREA     = 50        # Minimum contour area (pixels²) to be a ball
MAX_BALL_AREA     = 10000     # Maximum — ignore very large objects
MIN_CIRCULARITY   = 0.30      # 1.0 = perfect circle
MIN_TRAVEL_FRAC   = 0.15      # Ball must travel 15% of frame width for valid pitch
VERDICT_HOLD_SEC  = 2.5       # Show verdict this many seconds before resetting
COOLDOWN_SEC      = 1.5       # Ignore new detections for this long after verdict
# ─────────────────────────────────────────────────────────────────────────────


# ─── KALMAN FILTER (smooth/predict ball trajectory) ──────────────────────────
def make_kalman():
    """4-state Kalman: [x, y, vx, vy]"""
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix  = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
    kf.transitionMatrix   = np.array([[1,0,1,0],[0,1,0,1],
                                       [0,0,1,0],[0,0,0,1]], np.float32)
    kf.processNoiseCov    = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov= np.eye(2, dtype=np.float32) * 0.5
    kf.errorCovPost       = np.eye(4, dtype=np.float32)
    return kf


# ─── MULTI-METHOD BALL DETECTOR ───────────────────────────────────────────────
class AccurateBallDetector:
    def __init__(self, yolo_model):
        self.yolo  = yolo_model
        self.mog   = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=MOG_THRESHOLD, detectShadows=False
        )
        self.kf          = make_kalman()
        self.kf_active   = False
        self.missed       = 0        # consecutive frames without detection
        self.MAX_MISSED   = 8

        # Trajectory
        self.trail       = []        # [(timestamp, cx, cy), ...]
        self.TRAIL_SEC   = 0.6

        # Speed
        self.speed_kmh   = 0.0

        # Detection source label for display
        self.source      = ""

    def detect(self, frame, known_dist_m):
        """
        Try all 3 methods. Return (cx, cy) of best candidate or predicted,
        or None if nothing found. Also updates speed_kmh.
        """
        h, w = frame.shape[:2]
        candidate = None

        # ── Method 1: YOLO ────────────────────────────────────────────────
        yres = self.yolo(frame, classes=[BALL_CLASS_ID],
                         conf=YOLO_CONF, verbose=False)
        for r in yres:
            for box in r.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                cx2 = int((x1+x2)/2); cy2 = int((y1+y2)/2)
                candidate = (cx2, cy2)
                self.source = "YOLO"
                break

        # ── Method 2: MOG2 + Circularity ─────────────────────────────────
        if not candidate:
            blur = cv2.GaussianBlur(frame, (5,5), 0)
            mask = self.mog.apply(blur)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
            best_score = 0
            for c in cnts:
                area = cv2.contourArea(c)
                if not (MIN_BALL_AREA < area < MAX_BALL_AREA):
                    continue
                perim = cv2.arcLength(c, True)
                if perim == 0: continue
                circ = 4 * math.pi * area / (perim * perim)
                if circ < MIN_CIRCULARITY: continue
                (cx2,cy2),_ = cv2.minEnclosingCircle(c)
                cx2,cy2 = int(cx2),int(cy2)
                # Ignore top/bottom 10% edges (likely noise)
                if cy2 < h*0.10 or cy2 > h*0.90: continue
                score = circ * math.sqrt(area)
                if score > best_score:
                    best_score = score
                    candidate = (cx2, cy2)
                    self.source = "MOG2"

        # ── Method 3: HoughCircles ────────────────────────────────────────
        if not candidate:
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray  = cv2.GaussianBlur(gray, (9,9), 2)
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, dp=1,
                minDist=30, param1=60, param2=25,
                minRadius=5, maxRadius=45
            )
            if circles is not None:
                circles = np.uint16(np.around(circles))
                x2, y2, _ = circles[0][0]
                if h*0.10 < y2 < h*0.90:
                    candidate = (int(x2), int(y2))
                    self.source = "HOUGH"

        # ── Update Kalman ─────────────────────────────────────────────────
        if candidate:
            cx2, cy2 = candidate
            measurement = np.array([[np.float32(cx2)], [np.float32(cy2)]])
            if not self.kf_active:
                # Initialize Kalman state
                self.kf.statePre = np.array(
                    [[np.float32(cx2)], [np.float32(cy2)],
                     [np.float32(0)],   [np.float32(0)]]
                )
                self.kf_active = True
            self.kf.correct(measurement)
            self.kf.predict()
            self.missed = 0

            # Save to trail
            now = time.time()
            self.trail.append((now, cx2, cy2))
            self.trail = [(t,x,y) for t,x,y in self.trail
                          if now - t < self.TRAIL_SEC]
            self._calc_speed(w, known_dist_m)
            return (cx2, cy2)

        else:
            # No detection — try Kalman prediction
            self.missed += 1
            if self.kf_active and self.missed <= self.MAX_MISSED:
                pred = self.kf.predict()
                px, py = int(pred[0][0]), int(pred[1][0])
                if 0 < px < w and 0 < py < h:
                    self.source = "PREDICT"
                    return (px, py)
            if self.missed > self.MAX_MISSED:
                self.kf_active = False
            return None

    def _calc_speed(self, frame_width, known_dist_m):
        if len(self.trail) < 2:
            return
        t0, x0, _ = self.trail[0]
        t1, x1, _ = self.trail[-1]
        dt = t1 - t0
        if dt < 0.01: return
        px_dist = abs(x1 - x0)
        m_per_px = known_dist_m / frame_width
        dist_m   = px_dist * m_per_px
        raw = (dist_m / dt) * 3.6
        # Smooth: blend new reading with previous
        self.speed_kmh = 0.6 * self.speed_kmh + 0.4 * min(raw, 220.0)

    def travel_distance(self):
        """Total horizontal pixel travel of current trail."""
        if len(self.trail) < 2:
            return 0
        return abs(self.trail[-1][1] - self.trail[0][1])

    def draw_trail(self, frame):
        pts = self.trail[-25:]
        for i in range(1, len(pts)):
            a = (pts[i-1][1], pts[i-1][2])
            b = (pts[i][1],   pts[i][2])
            alpha = i / len(pts)
            col = (int(0*alpha), int(165*alpha), int(255*alpha))
            cv2.line(frame, a, b, col, max(1, int(alpha*5)), cv2.LINE_AA)

    def reset(self):
        self.trail = []
        self.kf_active = False
        self.missed = 0
        self.speed_kmh = 0.0


# ─── FLASK WEB SERVER (optional) ─────────────────────────────────────────────
web_state = {
    "frame": None, "verdict": "WAITING", "vclass": "waiting",
    "speed_kmh": 0.0, "speed_mph": 0.0, "strikes": 0, "balls": 0,
    "max_speed": 0.0, "demo_verdict": None, "demo_speed": None,
}
web_lock = threading.Lock()

HTML = """<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>VTU Baseball Live</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#060a14;color:#fff;font-family:'Segoe UI',sans-serif;min-height:100vh}
.hdr{background:linear-gradient(135deg,#101828,#080e1c);border-bottom:2px solid #1c2b48;padding:12px;text-align:center}
.hdr h1{font-size:1.1rem;letter-spacing:3px;color:#7aaeff;text-transform:uppercase}
.hdr p{font-size:.62rem;color:#334;margin-top:3px}
.vw{width:100%;background:#000;position:relative}
.vw img{width:100%;display:block}
.live{position:absolute;top:8px;right:8px;background:#c00;color:#fff;font-size:.6rem;font-weight:800;padding:3px 8px;border-radius:4px;letter-spacing:1px;animation:blink 1s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.vc{margin:12px;border-radius:16px;padding:20px;text-align:center;border:2px solid transparent;transition:all .3s}
.vc.strike{background:linear-gradient(135deg,#250000,#130000);border-color:#ff1a1a;box-shadow:0 0 30px rgba(255,20,20,.4)}
.vc.ball{background:linear-gradient(135deg,#002500,#001300);border-color:#1aff44;box-shadow:0 0 30px rgba(20,255,60,.4)}
.vc.waiting{background:linear-gradient(135deg,#131a2e,#0c1120);border-color:#1e2d48}
.vt{font-size:3rem;font-weight:900;letter-spacing:4px;line-height:1}
.vc.strike .vt{color:#ff2222}.vc.ball .vt{color:#22ff44}
.vc.waiting .vt{color:#334;font-size:1.3rem;letter-spacing:2px;padding:10px 0}
.row{display:flex;gap:10px;margin:0 12px 12px}
.box{flex:1;background:linear-gradient(135deg,#131a2e,#0e1425);border:1px solid #1c2b48;border-radius:14px;padding:14px 10px;text-align:center}
.lbl{font-size:.58rem;color:#445;letter-spacing:1px;text-transform:uppercase}
.val{font-size:2rem;font-weight:800;color:#ffd060;margin:4px 0 2px}
.unt{font-size:.62rem;color:#667}
.sb{background:linear-gradient(135deg,#1a0000,#0e0000)!important;border-color:#4d1a1a!important}
.gb{background:linear-gradient(135deg,#001a00,#000e00)!important;border-color:#1a4d1a!important}
.sb .val{color:#ff2222!important}.gb .val{color:#22ff44!important}
.sb .lbl{color:#ff5555!important}.gb .lbl{color:#55ff77!important}
.mx{margin:0 12px 12px;background:#0c121e;border:1px solid #172030;border-radius:12px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center}
.mx span:first-child{font-size:.62rem;color:#445;letter-spacing:1px}
.mx span:last-child{font-size:.95rem;color:#ffd060;font-weight:700}
.st{margin:0 12px 12px;background:#080d18;border:1px solid #131e30;border-radius:10px;padding:8px 14px;font-size:.6rem;color:#2a3a4a;display:flex;justify-content:space-between}
.dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:#22ff44;margin-right:5px;animation:blink 1.2s infinite}
.ds{margin:0 12px 16px;background:#090d1a;border:1px solid #1c2b48;border-radius:16px;padding:14px 12px 12px}
.dtt{font-size:.56rem;letter-spacing:2px;color:#2a3a4a;text-transform:uppercase;text-align:center;margin-bottom:10px}
.drow{display:flex;gap:10px}
.db{flex:1;padding:17px 8px;border:none;border-radius:12px;font-size:.95rem;font-weight:800;cursor:pointer;transition:transform .1s;-webkit-tap-highlight-color:transparent}
.db:active{transform:scale(.93)}
.ds1{background:linear-gradient(135deg,#cc0000,#880000);color:#fff;box-shadow:0 4px 14px rgba(200,0,0,.4)}
.db1{background:linear-gradient(135deg,#009933,#006622);color:#fff;box-shadow:0 4px 14px rgba(0,180,50,.4)}
.dr{background:linear-gradient(135deg,#252d45,#161d30);color:#7788aa;border:1px solid #2a3855}
</style></head>
<body>
<div class="hdr"><h1>VTU Baseball — Live AI</h1><p>Real-Time Strike Detection &amp; Speed</p></div>
<div class="vw"><img src="/video_feed" alt="Live"><div class="live">LIVE</div></div>
<div class="vc {{vc}}" id="vc"><div class="vt" id="vt">{{verdict}}</div></div>
<div class="row">
  <div class="box"><div class="lbl">Speed</div><div class="val" id="kmh">{{kmh}}</div><div class="unt">km / h</div></div>
  <div class="box"><div class="lbl">Speed</div><div class="val" id="mph">{{mph}}</div><div class="unt">mph</div></div>
</div>
<div class="row">
  <div class="box sb"><div class="lbl">Strikes</div><div class="val" id="st">{{st}}</div></div>
  <div class="box gb"><div class="lbl">Balls</div><div class="val" id="bl">{{bl}}</div></div>
</div>
<div class="mx"><span>MAX SPEED</span><span id="mx">{{mx}} km/h &nbsp;|&nbsp; {{mxm}} mph</span></div>
<div class="st"><span><span class="dot"></span>Ball + Zone AI Active</span><span id="lu">--</span></div>
<div class="ds">
  <div class="dtt">Demo Controls — tap to simulate</div>
  <div class="drow">
    <button class="db ds1" onclick="sim('strike')">STRIKE!</button>
    <button class="db db1" onclick="sim('ball')">BALL!</button>
    <button class="db dr"  onclick="sim('reset')">RESET</button>
  </div>
</div>
<script>
function u(){
  fetch('/stats').then(r=>r.json()).then(d=>{
    document.getElementById('vt').textContent=d.v;
    document.getElementById('kmh').textContent=d.kmh;
    document.getElementById('mph').textContent=d.mph;
    document.getElementById('st').textContent=d.st;
    document.getElementById('bl').textContent=d.bl;
    document.getElementById('mx').textContent=d.mx+' km/h | '+d.mxm+' mph';
    document.getElementById('vc').className='vc '+d.vc;
    document.getElementById('lu').textContent='Updated '+new Date().toLocaleTimeString();
  }).catch(()=>{});
}
setInterval(u,600);
function sim(t){
  fetch('/sim/'+t,{method:'POST'}).then(r=>r.json()).then(d=>{
    document.getElementById('vt').textContent=d.v;
    document.getElementById('kmh').textContent=d.kmh;
    document.getElementById('mph').textContent=d.mph;
    document.getElementById('st').textContent=d.st;
    document.getElementById('bl').textContent=d.bl;
    document.getElementById('vc').className='vc '+d.vc;
  }).catch(()=>{});
}
</script>
</body></html>"""


def make_flask_app():
    from flask import Flask, Response, jsonify, render_template_string
    fapp = Flask(__name__)

    def gen():
        while True:
            with web_lock:
                f = web_state.get("frame")
            if f is None:
                time.sleep(0.04); continue
            ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if not ok: continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + jpg.tobytes() + b"\r\n")
            time.sleep(0.033)

    @fapp.route("/")
    def index():
        with web_lock:
            dv = web_state["demo_verdict"] or web_state["verdict"]
            vc = "strike" if dv=="STRIKE!" else ("ball" if dv=="BALL!" else "waiting")
            sp = web_state["demo_speed"] if web_state["demo_speed"] is not None else web_state["speed_kmh"]
            mx = web_state["max_speed"]
        return render_template_string(HTML, verdict=dv, vc=vc,
            kmh=round(sp,1), mph=round(sp/1.609,1),
            st=web_state["strikes"], bl=web_state["balls"],
            mx=round(mx,1), mxm=round(mx/1.609,1))

    @fapp.route("/video_feed")
    def vf(): return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @fapp.route("/stats")
    def stats():
        with web_lock:
            dv = web_state["demo_verdict"] or web_state["verdict"]
            vc = "strike" if dv=="STRIKE!" else ("ball" if dv=="BALL!" else "waiting")
            sp = web_state["demo_speed"] if web_state["demo_speed"] is not None else web_state["speed_kmh"]
            mx = web_state["max_speed"]
        return jsonify(v=dv, vc=vc, kmh=round(sp,1), mph=round(sp/1.609,1),
                       st=web_state["strikes"], bl=web_state["balls"],
                       mx=round(mx,1), mxm=round(mx/1.609,1))

    @fapp.route("/sim/<act>", methods=["POST"])
    def sim(act):
        with web_lock:
            if act=="strike":
                sp=round(random.uniform(115,158),1)
                web_state["demo_verdict"]="STRIKE!"; web_state["demo_speed"]=sp
                web_state["strikes"]+=1
                if sp>web_state["max_speed"]: web_state["max_speed"]=sp
            elif act=="ball":
                sp=round(random.uniform(90,140),1)
                web_state["demo_verdict"]="BALL!"; web_state["demo_speed"]=sp
                web_state["balls"]+=1
                if sp>web_state["max_speed"]: web_state["max_speed"]=sp
            elif act=="reset":
                web_state.update({"demo_verdict":None,"demo_speed":None,
                                   "strikes":0,"balls":0,"max_speed":0.0})
            dv=web_state["demo_verdict"] or web_state["verdict"]
            vc="strike" if dv=="STRIKE!" else("ball" if dv=="BALL!" else "waiting")
            sp=web_state["demo_speed"] if web_state["demo_speed"] is not None else web_state["speed_kmh"]
        return jsonify(v=dv,vc=vc,kmh=round(sp,1),mph=round(sp/1.609,1),
                       st=web_state["strikes"],bl=web_state["balls"])
    return fapp


# ─── MAIN DETECTION LOOP ─────────────────────────────────────────────────────
def run(video_source, known_dist_m, enable_web, port):
    download_pose_model()
    print("[AccurateDetect] Loading YOLO...")
    yolo = YOLO("yolov8n.pt")

    base_opts = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    pose_opts  = mp_vision.PoseLandmarkerOptions(base_options=base_opts, num_poses=1)
    landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_source}"); return

    detector   = AccurateBallDetector(yolo)
    last_zone  = None

    # Verdict state machine
    verdict       = "WAITING"
    vclass        = "waiting"
    vcolor        = COLOR_GRAY
    verdict_time  = 0.0        # when verdict was set
    cooldown_end  = 0.0        # no new verdict until this time
    strike_count  = 0
    ball_count    = 0
    max_speed     = 0.0
    pitch_start_x = None       # x position where current pitch started

    print("[AccurateDetect] Running. Press Q to quit.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if isinstance(video_source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        h, w = frame.shape[:2]
        now = time.time()

        # ── Reset verdict display after hold period ────────────────────────
        if verdict != "WAITING" and (now - verdict_time) > VERDICT_HOLD_SEC:
            verdict      = "WAITING"
            vclass       = "waiting"
            vcolor       = COLOR_GRAY
            detector.reset()
            pitch_start_x = None

        # ── Pose → Strike zone ─────────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pres   = landmarker.detect(mp_img)

        if pres.pose_landmarks:
            lms = pres.pose_landmarks[0]
            last_zone = get_strike_zone(lms, h, w)
            # Skeleton
            bones = [(11,12),(11,13),(13,15),(12,14),(14,16),
                     (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)]
            for a2, b2 in bones:
                if a2 < len(lms) and b2 < len(lms):
                    p1 = (int(lms[a2].x*w), int(lms[a2].y*h))
                    p2 = (int(lms[b2].x*w), int(lms[b2].y*h))
                    cv2.line(frame, p1, p2, (60, 60, 190), 2, cv2.LINE_AA)
            for lm in lms:
                cv2.circle(frame,(int(lm.x*w),int(lm.y*h)),4,(50,50,170),-1)

        if last_zone:
            draw_strike_zone(frame, last_zone)

        # ── Ball Detection ─────────────────────────────────────────────────
        ball_pos = detector.detect(frame, known_dist_m)

        if ball_pos and verdict == "WAITING":
            cx2, cy2 = ball_pos

            # Track pitch start
            if pitch_start_x is None:
                pitch_start_x = cx2

            # Draw ball
            r_disp = 15
            cv2.circle(frame, (cx2,cy2), r_disp+4, (0, 80, 160), -1)
            cv2.circle(frame, (cx2,cy2), r_disp,   (0, 165,255), -1)
            cv2.circle(frame, (cx2,cy2), r_disp,   (255,255,255), 2)
            # Source label
            cv2.putText(frame, detector.source,
                        (cx2-20, cy2-r_disp-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,220,100), 1)
            detector.draw_trail(frame)

            # ── Give verdict only if ball has travelled enough ─────────────
            travel = detector.travel_distance()
            min_travel = w * MIN_TRAVEL_FRAC

            # Progress bar (how close to threshold)
            prog = min(int((travel / min_travel) * (w // 3)), w // 3)
            cv2.rectangle(frame, (10, h-35), (10 + w//3, h-20), (40,40,40), -1)
            cv2.rectangle(frame, (10, h-35), (10 + prog,  h-20), (0,200,255), -1)
            cv2.putText(frame, "Pitch progress", (10, h-40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

            if travel >= min_travel and now > cooldown_end and last_zone:
                if is_strike(ball_pos, last_zone):
                    verdict = "STRIKE!"; vclass = "strike"; vcolor = COLOR_STRIKE
                    strike_count += 1
                else:
                    verdict = "BALL!";   vclass = "ball";   vcolor = COLOR_BALL
                    ball_count += 1
                verdict_time = now
                cooldown_end = now + COOLDOWN_SEC
                spd = round(detector.speed_kmh, 1)
                if spd > max_speed: max_speed = spd
                print(f"[Verdict] {verdict} | {spd:.1f} km/h | "
                      f"Strikes={strike_count} Balls={ball_count}")

        # ── Speed ──────────────────────────────────────────────────────────
        speed_kmh = round(detector.speed_kmh, 1)
        speed_mph = round(speed_kmh / 1.609, 1)

        # ── Draw HUD ───────────────────────────────────────────────────────
        draw_panel(frame, 118)
        cv2.putText(frame, "VTU BASEBALL - ACCURATE AI", (10, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (180,210,255), 2, cv2.LINE_AA)
        draw_verdict(frame, verdict, vcolor, y=75)
        draw_speed(frame, speed_kmh, y=110)

        # Scoreboard top-right
        sx = w - 190
        cv2.rectangle(frame, (sx-8,4), (w-4,118), (0,0,0), -1)
        cv2.rectangle(frame, (sx-8,4), (w-4,118), (60,80,120), 1)
        cv2.putText(frame, "SCORE", (sx, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,210,255), 1)
        cv2.putText(frame, f"Strikes: {strike_count}", (sx, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,60,60), 2)
        cv2.putText(frame, f"Balls  : {ball_count}", (sx, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60,255,100), 2)
        cv2.putText(frame, f"Max: {max_speed:.0f} km/h", (sx, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,200,50), 1)

        draw_footer(frame, "Q=Quit  R=Reset | DetectMethod: "+detector.source)

        # ── Update web state ───────────────────────────────────────────────
        if enable_web:
            with web_lock:
                web_state["frame"]     = frame.copy()
                web_state["verdict"]   = verdict
                web_state["vclass"]    = vclass
                web_state["speed_kmh"] = speed_kmh
                web_state["speed_mph"] = speed_mph
                web_state["strikes"]   = strike_count
                web_state["balls"]     = ball_count
                web_state["max_speed"] = max_speed

        cv2.imshow("VTU Baseball - Accurate Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            strike_count = ball_count = 0
            max_speed = 0.0
            detector.reset()
            verdict = "WAITING"; vclass="waiting"; vcolor=COLOR_GRAY
            print("[Reset] Stats cleared.")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print(f"\nFinal: Strikes={strike_count} Balls={ball_count} MaxSpeed={max_speed:.1f} km/h")


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Accurate Baseball Detection")
    parser.add_argument("--video", default="0",
                        help="0=webcam or video file path")
    parser.add_argument("--dist",  type=float, default=18.44,
                        help="Pitch distance in metres (default 18.44)")
    parser.add_argument("--web",   action="store_true",
                        help="Enable web/mobile streaming")
    parser.add_argument("--port",  type=int, default=5000)
    args = parser.parse_args()

    src = int(args.video) if args.video == "0" else args.video

    try:
        ip = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ip.connect(("8.8.8.8", 80)); my_ip = ip.getsockname()[0]; ip.close()
    except: my_ip = "127.0.0.1"

    print()
    print("=" * 60)
    print("  VTU Baseball — ACCURATE Strike + Speed Detection")
    print("=" * 60)
    print(f"  Video  : {src}")
    print(f"  Dist   : {args.dist} m")
    print(f"  Web    : {'YES -> http://'+my_ip+':'+str(args.port) if args.web else 'NO (add --web to enable)'}")
    print()
    print("  Ball Detection: YOLO + MOG2 + HoughCircles + Kalman")
    print()
    print("  Keyboard: Q=Quit  R=Reset")
    print("=" * 60)
    print()

    if args.web:
        fapp = make_flask_app()
        threading.Thread(
            target=lambda: fapp.run(host="0.0.0.0", port=args.port,
                                     debug=False, threaded=True),
            daemon=True
        ).start()
        print(f"  Mobile URL: http://{my_ip}:{args.port}")
        print()

    run(src, args.dist, args.web, args.port)
