"""
final_tracker.py
════════════════
The FINAL cleanly-filtered tracker for Baseball Speed & Strike Zone.
- Relies STRICTLY on YOLOv8 "Sports Ball" class (ID 32).
- Filters YOLO false positives by checking Aspect Ratio (must be a circle).
- Uses MediaPipe Pose for accurate Strike Zone mapping.
- NO motion detection, meaning it won't pick up random background movement!

Usage:
  python final_tracker.py --video c.mp4
  python final_tracker.py --video c.mp4 --web   # to stream to mobile
"""

import argparse
import time
import math
import socket
import threading

import cv2
import mediapipe as mp
import numpy as np

from ultralytics import YOLO
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from strike_detector import download_pose_model, get_strike_zone, is_strike, POSE_MODEL_PATH, BALL_CLASS_ID
from utils import draw_strike_zone, draw_verdict, draw_speed, draw_panel, draw_footer, COLOR_STRIKE, COLOR_BALL, COLOR_GRAY

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
YOLO_CONF         = 0.15     # Confidence threshold for ball detection
ASPECT_RATIO_MIN  = 0.7      # Ball must be roughly square (circle bounding box)
ASPECT_RATIO_MAX  = 1.4      
MIN_TRAVEL_FRAC   = 0.15     # Minimum travel across screen to be considered a pitch
VERDICT_HOLD_SEC  = 2.5      # Time to hold STRIKE/BALL verdict
COOLDOWN_SEC      = 1.5      # Time between pitches

class FinalBallTracker:
    def __init__(self, yolo_model, known_px=0):
        self.yolo = yolo_model
        self.trail = []
        self.speed_kmh = 0.0
        self.known_px = known_px

    def detect(self, frame, known_dist_m):
        """Detect exactly one proper ball using strict YOLO filtering."""
        h, w = frame.shape[:2]
        res = self.yolo(frame, classes=[BALL_CLASS_ID], conf=YOLO_CONF, verbose=False)

        best_ball = None
        highest_conf = 0.0

        for r in res:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                bw = x2 - x1
                bh = y2 - y1

                # 1. Filter out physically impossible aspect ratios
                if bw == 0 or bh == 0:
                    continue
                ratio = bw / bh
                if not (ASPECT_RATIO_MIN <= ratio <= ASPECT_RATIO_MAX):
                    continue  # not a circle

                # 2. Filter out objects too small or too massive
                if bw < 5 or bw > (w * 0.15):
                    continue

                if conf > highest_conf:
                    highest_conf = conf
                    best_ball = (int((x1+x2)/2), int((y1+y2)/2), int(bw), int(bh))

        if best_ball:
            cx, cy, _, _ = best_ball
            now = time.time()
            self.trail.append((now, cx, cy))
            
            # Keep trail to recent 1 second
            self.trail = [(t, x, y) for t, x, y in self.trail if now - t < 1.0]
            self._calc_speed(w, known_dist_m)
            return (cx, cy)
            
        return None

    def _calc_speed(self, frame_width, known_dist_m):
        if len(self.trail) < 2:
            return
        t0, x0, _ = self.trail[0]
        t1, x1, _ = self.trail[-1]
        dt = t1 - t0
        if dt < 0.01: return
        
        px_dist = abs(x1 - x0)
        
        # known_px allows you to calibrate "14 meters = exactly 800 pixels on my screen"
        if self.known_px > 0:
            m_per_px = known_dist_m / self.known_px
        else:
            m_per_px = known_dist_m / frame_width
            
        dist_m   = px_dist * m_per_px
        raw = (dist_m / dt) * 3.6
        # Blend speed for smoothness
        self.speed_kmh = 0.6 * self.speed_kmh + 0.4 * min(raw, 220.0)

    def travel_distance(self):
        if len(self.trail) < 2: return 0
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
        self.speed_kmh = 0.0


# ─── WEB SERVER & SHARED STATE ────────────────────────────────────────────────
web_state = {
    "frame": None, "verdict": "WAITING", "vclass": "waiting",
    "speed_kmh": 0.0, "speed_mph": 0.0, "strikes": 0, "balls": 0
}
web_lock = threading.Lock()

HTML = """<!DOCTYPE html>
<html><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>VTU Final Tracker</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#060a14;color:#fff;font-family:'Segoe UI',sans-serif;min-height:100vh}
.hdr{background:linear-gradient(135deg,#101828,#080e1c);border-bottom:2px solid #1c2b48;padding:12px;text-align:center}
.hdr h1{font-size:1.1rem;letter-spacing:3px;color:#7aaeff;text-transform:uppercase}
.vw{width:100%;background:#000;position:relative}
.vw img{width:100%;display:block}
.live{position:absolute;top:8px;right:8px;background:#c00;color:#fff;font-size:.6rem;font-weight:800;padding:3px 8px;border-radius:4px;animation:blink 1s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.vc{margin:12px;border-radius:16px;padding:20px;text-align:center;border:2px solid transparent;transition:all .3s}
.vc.strike{background:linear-gradient(135deg,#250000,#130000);border-color:#ff1a1a;box-shadow:0 0 30px rgba(255,20,20,.4)}
.vc.ball{background:linear-gradient(135deg,#002500,#001300);border-color:#1aff44;box-shadow:0 0 30px rgba(20,255,60,.4)}
.vc.waiting{background:linear-gradient(135deg,#131a2e,#0c1120);border-color:#1e2d48}
.vt{font-size:3rem;font-weight:900;letter-spacing:4px;line-height:1}
.vc.strike .vt{color:#ff2222}.vc.ball .vt{color:#22ff44}
.vc.waiting .vt{color:#334;font-size:1.3rem;padding:10px 0}
.row{display:flex;gap:10px;margin:0 12px 12px}
.box{flex:1;background:linear-gradient(135deg,#131a2e,#0e1425);border:1px solid #1c2b48;border-radius:14px;padding:14px 10px;text-align:center}
.lbl{font-size:.58rem;color:#445;letter-spacing:1px;text-transform:uppercase}
.val{font-size:2rem;font-weight:800;color:#ffd060;margin:4px 0 2px}
.unt{font-size:.62rem;color:#667}
.sb{background:linear-gradient(135deg,#1a0000,#0e0000);border-color:#4d1a1a}
.gb{background:linear-gradient(135deg,#001a00,#000e00);border-color:#1a4d1a}
.sb .val{color:#ff2222}.gb .val{color:#22ff44}
.st{margin:0 12px 12px;background:#080d18;border:1px solid #131e30;border-radius:10px;padding:8px 14px;font-size:.6rem;color:#2a3a4a;display:flex;justify-content:space-between}
.dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:#22ff44;margin-right:5px;animation:blink 1.2s infinite}
</style>
</head>
<body>
<div class="hdr"><h1>VTU Baseball Tracker</h1></div>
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
<div class="st"><span><span class="dot"></span>YOLO Tracker Active</span><span id="lu">--</span></div>
<script>
function u(){
  fetch('/stats').then(r=>r.json()).then(d=>{
    document.getElementById('vt').textContent=d.v;
    document.getElementById('kmh').textContent=d.kmh;
    document.getElementById('mph').textContent=d.mph;
    document.getElementById('st').textContent=d.st;
    document.getElementById('bl').textContent=d.bl;
    document.getElementById('vc').className='vc '+d.vc;
    document.getElementById('lu').textContent='Updated '+new Date().toLocaleTimeString();
  }).catch(()=>{});
}
setInterval(u,600);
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
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
            time.sleep(0.033)
    @fapp.route("/")
    def index():
        with web_lock:
            return render_template_string(HTML, verdict=web_state["verdict"], vc=web_state["vclass"],
                kmh=web_state["speed_kmh"], mph=web_state["speed_mph"],
                st=web_state["strikes"], bl=web_state["balls"])
    @fapp.route("/video_feed")
    def vf(): return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")
    @fapp.route("/stats")
    def stats():
        with web_lock:
            return jsonify(v=web_state["verdict"], vc=web_state["vclass"],
                kmh=web_state["speed_kmh"], mph=web_state["speed_mph"],
                st=web_state["strikes"], bl=web_state["balls"])
    return fapp


# ─── MAIN APP LOOP ────────────────────────────────────────────────────────────
def run(video_source, known_dist_m, known_px, enable_web, port):
    download_pose_model()
    
    print("[FinalTracker] Loading standard YOLO model...")
    yolo = YOLO("yolov8n.pt")

    base_opts = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    pose_opts = mp_vision.PoseLandmarkerOptions(base_options=base_opts, num_poses=1)
    landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)

    tracker = FinalBallTracker(yolo, known_px)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_source}")
        return

    verdict = "WAITING"
    vclass = "waiting"
    vcolor = COLOR_GRAY
    verdict_time = 0.0
    cooldown_end = 0.0
    strike_count = 0
    ball_count = 0
    last_zone = None

    print("[FinalTracker] Ready!")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if isinstance(video_source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
            
        h, w = frame.shape[:2]
        now = time.time()

        if verdict != "WAITING" and (now - verdict_time) > VERDICT_HOLD_SEC:
            verdict = "WAITING"
            vclass = "waiting"
            vcolor = COLOR_GRAY
            tracker.reset()

        # 1. Pose Zone
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pres = landmarker.detect(mp_img)

        if pres.pose_landmarks:
            lms = pres.pose_landmarks[0]
            last_zone = get_strike_zone(lms, h, w)
            draw_strike_zone(frame, last_zone)
            
            # Debug: Draw skeleton so we can see what the AI sees in WhatsApp video
            bones = [(11,12),(11,13),(13,15),(12,14),(14,16),
                     (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)]
            for a2, b2 in bones:
                if a2 < len(lms) and b2 < len(lms):
                    p1 = (int(lms[a2].x*w), int(lms[a2].y*h))
                    p2 = (int(lms[b2].x*w), int(lms[b2].y*h))
                    cv2.line(frame, p1, p2, (60, 60, 190), 2, cv2.LINE_AA)
            for lm in lms:
                cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (50,50,170), -1)

        # 2. Track Ball
        ball_pos = tracker.detect(frame, known_dist_m)
        if ball_pos:
            cx, cy = ball_pos
            cv2.circle(frame, (cx, cy), 12, (0, 80, 180), -1)
            cv2.circle(frame, (cx, cy), 10, (0, 165, 255), -1)
            cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2)
            cv2.putText(frame, "BASEBALL", (cx-30, cy-15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,165,255), 1)
            tracker.draw_trail(frame)

            # Check verdict logic
            travel = tracker.travel_distance()
            if travel >= (w * MIN_TRAVEL_FRAC) and now > cooldown_end and verdict == "WAITING":
                if last_zone is not None:
                    if is_strike((cx, cy), last_zone):
                        verdict = "STRIKE!"; vclass = "strike"; vcolor = COLOR_STRIKE
                        strike_count += 1
                    else:
                        verdict = "BALL!";   vclass = "ball";   vcolor = COLOR_BALL
                        ball_count += 1
                else:
                    # If we don't have a strike zone yet, assume ball.
                    verdict = "BALL!";   vclass = "ball";   vcolor = COLOR_BALL
                    ball_count += 1
                    
                verdict_time = now
                cooldown_end = now + COOLDOWN_SEC

        # 3. GUI
        speed_kmh = round(tracker.speed_kmh, 1)
        speed_mph = round(speed_kmh / 1.609, 1)

        draw_panel(frame, 118)
        cv2.putText(frame, "VTU BASEBALL: PRECISION AI", (10, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (180,210,255), 2, cv2.LINE_AA)
        draw_verdict(frame, verdict, vcolor, y=75)
        draw_speed(frame, speed_kmh, y=110)

        # Draw Score
        sx = w - 190
        cv2.rectangle(frame, (sx-8,4), (w-4,90), (0,0,0), -1)
        cv2.rectangle(frame, (sx-8,4), (w-4,90), (60,80,120), 1)
        cv2.putText(frame, f"Strikes: {strike_count}", (sx, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,60,60), 2)
        cv2.putText(frame, f"Balls  : {ball_count}", (sx, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60,255,100), 2)

        # Web State
        if enable_web:
            with web_lock:
                web_state["frame"] = frame.copy()
                web_state["verdict"] = verdict
                web_state["vclass"] = vclass
                web_state["speed_kmh"] = speed_kmh
                web_state["speed_mph"] = speed_mph
                web_state["strikes"] = strike_count
                web_state["balls"] = ball_count

        cv2.imshow("Final Tracking", frame)
        if cv2.waitKey(max(1, 30 - int((time.time() - now) * 1000))) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--dist", type=float, default=18.44, help="Pitch distance in meters")
    parser.add_argument("--px", type=int, default=0, help="Calibration: How many pixels wide is the pitch distance? (0=full width)")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close()
    except: pass

    if args.web:
        print(f"[Web] Starting at http://{ip}:{args.port}")
        fapp = make_flask_app()
        threading.Thread(target=lambda: fapp.run(host="0.0.0.0", port=args.port, debug=False, threaded=True), daemon=True).start()

    run(args.video, args.dist, args.px, args.web, args.port)
