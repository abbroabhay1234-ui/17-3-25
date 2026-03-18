"""
web_server.py — Mobile Web Dashboard for Baseball Strike Detection & Speed
═══════════════════════════════════════════════════════════════════════════
Runs a Flask web server so you can view the baseball detection LIVE
on any mobile phone browser connected to the same WiFi network.

HOW IT WORKS:
  1. Run this script on your laptop: python web_server.py
  2. It prints a URL like: http://192.168.1.5:5000
  3. Open that URL on your phone browser (same WiFi)
  4. See LIVE video feed, STRIKE/BALL verdict, speed on your phone!

Usage:
    python web_server.py --video 0                     # webcam
    python web_server.py --video demo_video.mp4        # video file
    python web_server.py --port 5000                   # custom port
"""

import argparse
import os
import socket
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, render_template_string
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

from strike_detector import (
    download_pose_model, get_strike_zone, is_strike,
    POSE_MODEL_PATH, BALL_CLASS_ID, CONF_THRESHOLD
)
from utils import (
    draw_panel, draw_ball, draw_strike_zone, draw_trajectory,
    draw_verdict, draw_speed, draw_footer, calc_speed_kmh,
    COLOR_STRIKE, COLOR_BALL, COLOR_GRAY
)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Shared state (updated by processing thread, read by Flask) ────────────────
state = {
    "frame":         None,
    "verdict":       "WAITING",
    "verdict_color": "waiting",
    "speed_kmh":     0.0,
    "speed_mph":     0.0,
    "strikes":       0,
    "balls":         0,
    "max_speed":     0.0,
    "zone_detected": False,
    # demo override — set via /simulate/* routes
    "demo_verdict":  None,   # None = use AI result
    "demo_speed":    None,
}
state_lock = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# HTML template — mobile-first, dark theme, auto-refreshing scoreboard
# ─────────────────────────────────────────────────────────────────────────────
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0">
  <title>Baseball Strike Detection</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
      background: #0a0e1a;
      color: #fff;
      font-family: 'Segoe UI', sans-serif;
      min-height: 100vh;
    }

    /* Header */
    .header {
      background: linear-gradient(135deg, #1a1f35, #0d1226);
      border-bottom: 2px solid #2a3555;
      padding: 12px 16px;
      text-align: center;
    }
    .header h1 {
      font-size: 1.2rem;
      letter-spacing: 2px;
      color: #a8c4ff;
      text-transform: uppercase;
    }
    .header p { font-size: 0.7rem; color: #556; margin-top: 2px; }

    /* Live video */
    .video-wrap {
      width: 100%;
      background: #000;
      position: relative;
    }
    .video-wrap img {
      width: 100%;
      display: block;
    }
    .live-badge {
      position: absolute;
      top: 10px; right: 10px;
      background: #e00;
      color: #fff;
      font-size: 0.65rem;
      font-weight: bold;
      padding: 3px 8px;
      border-radius: 4px;
      letter-spacing: 1px;
      animation: blink 1.2s ease-in-out infinite;
    }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.4} }

    /* Verdict card */
    .verdict-card {
      margin: 14px 12px 0;
      border-radius: 16px;
      padding: 18px;
      text-align: center;
      border: 2px solid transparent;
      transition: all 0.3s ease;
    }
    .verdict-card.strike {
      background: linear-gradient(135deg, #2a0000, #1a0000);
      border-color: #ff3333;
      box-shadow: 0 0 24px rgba(255,50,50,0.3);
    }
    .verdict-card.ball {
      background: linear-gradient(135deg, #002a00, #001a00);
      border-color: #33ff55;
      box-shadow: 0 0 24px rgba(50,255,80,0.3);
    }
    .verdict-card.waiting {
      background: linear-gradient(135deg, #1a1f35, #111827);
      border-color: #334;
    }
    .verdict-text {
      font-size: 3rem;
      font-weight: 900;
      letter-spacing: 4px;
      line-height: 1;
    }
    .verdict-card.strike .verdict-text { color: #ff4444; }
    .verdict-card.ball   .verdict-text { color: #44ff66; }
    .verdict-card.waiting .verdict-text { color: #556; font-size: 1.4rem; letter-spacing: 2px; padding: 10px 0; }

    /* Speed */
    .speed-row {
      display: flex;
      gap: 10px;
      margin: 12px 12px 0;
    }
    .speed-box {
      flex: 1;
      background: linear-gradient(135deg, #1a1f35, #131828);
      border: 1px solid #2a3555;
      border-radius: 14px;
      padding: 14px 10px;
      text-align: center;
    }
    .speed-label { font-size: 0.62rem; color: #667; letter-spacing: 1px; text-transform: uppercase; }
    .speed-value { font-size: 2rem; font-weight: 800; color: #ffd060; margin: 4px 0 2px; }
    .speed-unit  { font-size: 0.7rem; color: #889; }

    /* Scoreboard */
    .score-row {
      display: flex;
      gap: 10px;
      margin: 12px 12px 0;
    }
    .score-box {
      flex: 1;
      border-radius: 14px;
      padding: 14px 10px;
      text-align: center;
    }
    .score-box.s-box {
      background: linear-gradient(135deg, #1e0000, #120000);
      border: 1px solid #662222;
    }
    .score-box.b-box {
      background: linear-gradient(135deg, #001e00, #001200);
      border: 1px solid #226622;
    }
    .score-label { font-size: 0.65rem; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 6px; }
    .s-box .score-label { color: #ff6666; }
    .b-box .score-label { color: #66ff88; }
    .score-num { font-size: 2.8rem; font-weight: 900; line-height: 1; }
    .s-box .score-num { color: #ff3333; }
    .b-box .score-num { color: #33ff55; }

    /* Max speed */
    .max-speed {
      margin: 12px 12px 0;
      background: #111827;
      border: 1px solid #222f45;
      border-radius: 12px;
      padding: 10px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .max-speed span:first-child { font-size: 0.7rem; color: #667; letter-spacing: 1px; }
    .max-speed span:last-child  { font-size: 1rem; color: #ffd060; font-weight: 700; }

    /* Status pill */
    .status-pill {
      margin: 12px 12px 0;
      background: #0f1524;
      border: 1px solid #1e2a40;
      border-radius: 10px;
      padding: 8px 14px;
      font-size: 0.65rem;
      color: #445;
      display: flex;
      justify-content: space-between;
    }
    .status-dot {
      display: inline-block;
      width: 6px; height: 6px;
      border-radius: 50%;
      background: #33ff55;
      margin-right: 5px;
      animation: blink 1.2s infinite;
    }

    /* Demo buttons */
    .demo-section {
      margin: 14px 12px 20px;
      border: 1px solid #2a3555;
      border-radius: 16px;
      padding: 14px 12px 12px;
      background: #0d1120;
    }
    .demo-title {
      font-size: 0.6rem;
      letter-spacing: 2px;
      color: #445;
      text-transform: uppercase;
      text-align: center;
      margin-bottom: 10px;
    }
    .demo-btns {
      display: flex;
      gap: 10px;
    }
    .demo-btn {
      flex: 1;
      padding: 16px 8px;
      border: none;
      border-radius: 12px;
      font-size: 1rem;
      font-weight: 800;
      letter-spacing: 1px;
      cursor: pointer;
      transition: transform 0.1s, opacity 0.2s;
      -webkit-tap-highlight-color: transparent;
    }
    .demo-btn:active { transform: scale(0.94); opacity: 0.8; }
    .btn-strike {
      background: linear-gradient(135deg, #cc0000, #880000);
      color: #fff;
      box-shadow: 0 4px 16px rgba(200,0,0,0.4);
    }
    .btn-ball {
      background: linear-gradient(135deg, #00aa33, #006622);
      color: #fff;
      box-shadow: 0 4px 16px rgba(0,180,60,0.4);
    }
    .btn-reset {
      background: linear-gradient(135deg, #333a55, #1e2438);
      color: #aab;
      border: 1px solid #3a4466;
    }
  </style>
</head>
<body>

  <div class="header">
    <h1>Baseball Strike Detection</h1>
    <p>Live AI Analysis &nbsp;|&nbsp; VTU Game</p>
  </div>

  <!-- Live video stream -->
  <div class="video-wrap">
    <img src="/video_feed" alt="Live Feed">
    <div class="live-badge">LIVE</div>
  </div>

  <!-- Verdict -->
  <div class="verdict-card {{ verdict_class }}" id="verdict-card">
    <div class="verdict-text" id="verdict-text">{{ verdict }}</div>
  </div>

  <!-- Speed -->
  <div class="speed-row">
    <div class="speed-box">
      <div class="speed-label">Speed</div>
      <div class="speed-value" id="speed-kmh">{{ speed_kmh }}</div>
      <div class="speed-unit">km / h</div>
    </div>
    <div class="speed-box">
      <div class="speed-label">Speed</div>
      <div class="speed-value" id="speed-mph">{{ speed_mph }}</div>
      <div class="speed-unit">mph</div>
    </div>
  </div>

  <!-- Scoreboard -->
  <div class="score-row">
    <div class="score-box s-box">
      <div class="score-label">Strikes</div>
      <div class="score-num" id="strikes">{{ strikes }}</div>
    </div>
    <div class="score-box b-box">
      <div class="score-label">Balls</div>
      <div class="score-num" id="balls">{{ balls }}</div>
    </div>
  </div>

  <!-- Max speed -->
  <div class="max-speed">
    <span>MAX SPEED</span>
    <span id="max-speed">{{ max_speed }} km/h &nbsp;|&nbsp; {{ max_mph }} mph</span>
  </div>

  <!-- Status -->
  <div class="status-pill">
    <span><span class="status-dot"></span>AI Processing Active</span>
    <span id="last-update">Updating...</span>
  </div>

  <!-- Demo Buttons -->
  <div class="demo-section">
    <div class="demo-title">Demo Controls (tap to simulate)</div>
    <div class="demo-btns">
      <button class="demo-btn btn-strike" onclick="simulate('strike')">STRIKE!</button>
      <button class="demo-btn btn-ball"   onclick="simulate('ball')">BALL!</button>
      <button class="demo-btn btn-reset"  onclick="simulate('reset')">RESET</button>
    </div>
  </div>

<script>
  function updateStats() {
    fetch('/stats')
      .then(r => r.json())
      .then(data => {
        document.getElementById('verdict-text').textContent = data.verdict;
        document.getElementById('speed-kmh').textContent   = data.speed_kmh;
        document.getElementById('speed-mph').textContent   = data.speed_mph;
        document.getElementById('strikes').textContent     = data.strikes;
        document.getElementById('balls').textContent       = data.balls;
        document.getElementById('max-speed').textContent   =
          data.max_speed + ' km/h  |  ' + data.max_mph + ' mph';
        const card = document.getElementById('verdict-card');
        card.className = 'verdict-card ' + data.verdict_class;
        document.getElementById('last-update').textContent =
          'Updated ' + new Date().toLocaleTimeString();
      })
      .catch(() => {});
  }
  setInterval(updateStats, 800);

  // Simulate strike/ball/reset by tapping demo buttons
  function simulate(type) {
    fetch('/simulate/' + type, {method: 'POST'})
      .then(r => r.json())
      .then(data => {
        // Immediately reflect on screen without waiting for next poll
        document.getElementById('verdict-text').textContent = data.verdict;
        document.getElementById('speed-kmh').textContent   = data.speed_kmh;
        document.getElementById('speed-mph').textContent   = data.speed_mph;
        document.getElementById('strikes').textContent     = data.strikes;
        document.getElementById('balls').textContent       = data.balls;
        const card = document.getElementById('verdict-card');
        card.className = 'verdict-card ' + data.verdict_class;
      })
      .catch(() => {});
  }
</script>

</body>
</html>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Processing thread — runs detection in background, updates `state`
# ─────────────────────────────────────────────────────────────────────────────
def processing_thread(video_source, known_distance_m):
    download_pose_model()
    print("[Server] Loading YOLO model...")
    yolo_model = YOLO("yolov8n.pt")

    base_options = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    options      = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        num_poses=1,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print(f"[Server] Capture opened at {fps:.0f} fps, width={w}px")

    ball_history  = []
    frame_num     = 0
    current_zone  = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop video
            continue

        h, fw = frame.shape[:2]

        # ── Pose ────────────────────────────────────────────────────────
        rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pose_res   = landmarker.detect(mp_image)

        if pose_res.pose_landmarks:
            lms          = pose_res.pose_landmarks[0]
            current_zone = get_strike_zone(lms, h, fw)
            connections  = [
                (11,12),(11,13),(13,15),(12,14),(14,16),
                (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)
            ]
            for a, b in connections:
                if a < len(lms) and b < len(lms):
                    ax, ay = int(lms[a].x*fw), int(lms[a].y*h)
                    bx2,by2= int(lms[b].x*fw), int(lms[b].y*h)
                    cv2.line(frame, (ax,ay), (bx2,by2), (80,80,200), 2)
            for lm in lms:
                cv2.circle(frame,(int(lm.x*fw),int(lm.y*h)),4,(60,60,180),-1)

        if current_zone:
            draw_strike_zone(frame, current_zone)

        # ── Ball ─────────────────────────────────────────────────────────
        yolo_res = yolo_model(frame, classes=[BALL_CLASS_ID],
                              conf=CONF_THRESHOLD, verbose=False)
        ball_pos = None
        for r in yolo_res:
            for box in r.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                ball_pos = (cx, cy)
                ball_history.append((frame_num, cx, cy))
                draw_ball(frame, cx, cy)

        draw_trajectory(frame, ball_history, 40)

        # ── Speed ─────────────────────────────────────────────────────────
        speed_kmh = calc_speed_kmh(ball_history, fps, fw, known_distance_m, 8)
        speed_mph = round(speed_kmh / 1.609, 1)
        speed_kmh = round(speed_kmh, 1)

        # ── Verdict ───────────────────────────────────────────────────────
        vtext  = "WAITING"
        vclass = "waiting"
        vcolor = COLOR_GRAY

        if ball_pos and current_zone:
            if is_strike(ball_pos, current_zone):
                vtext = "STRIKE!"; vclass = "strike"; vcolor = COLOR_STRIKE
            else:
                vtext = "BALL!";   vclass = "ball";   vcolor = COLOR_BALL

        # ── Draw panel on frame ───────────────────────────────────────────
        draw_panel(frame, 115)
        cv2.putText(frame, "BASEBALL STRIKE & SPEED", (10, 32),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (200,220,255), 2, cv2.LINE_AA)
        draw_verdict(frame, vtext, vcolor, y=75)
        draw_speed(frame, speed_kmh, y=108)
        draw_footer(frame, "VTU Baseball Game | Live Detection")

        # ── Update shared state ───────────────────────────────────────────
        with state_lock:
            state["frame"]         = frame.copy()
            state["verdict"]       = vtext
            state["verdict_color"] = vclass
            state["speed_kmh"]     = speed_kmh
            state["speed_mph"]     = speed_mph
            state["zone_detected"] = current_zone is not None
            if vtext == "STRIKE!":
                state["strikes"] += 1
            elif vtext == "BALL!":
                state["balls"] += 1
            if speed_kmh > state["max_speed"]:
                state["max_speed"] = speed_kmh

        frame_num += 1

    cap.release()
    landmarker.close()


# ─────────────────────────────────────────────────────────────────────────────
# Flask Routes
# ─────────────────────────────────────────────────────────────────────────────

def generate_frames():
    """Yield MJPEG frames for the /video_feed route."""
    while True:
        with state_lock:
            frame = state.get("frame")
        if frame is None:
            time.sleep(0.05)
            continue
        ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ret:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
        time.sleep(0.03)  # ~30 fps


@app.route("/")
def index():
    with state_lock:
        v      = state["verdict"]
        vc     = state["verdict_color"]
        s_kmh  = state["speed_kmh"]
        s_mph  = state["speed_mph"]
        st     = state["strikes"]
        bl     = state["balls"]
        mx     = state["max_speed"]

    return render_template_string(
        HTML_TEMPLATE,
        verdict       = v,
        verdict_class = vc,
        speed_kmh     = s_kmh,
        speed_mph     = s_mph,
        strikes       = st,
        balls         = bl,
        max_speed     = mx,
        max_mph       = round(mx / 1.609, 1),
    )


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stats")
def stats():
    """JSON endpoint polled every 800ms by the mobile page."""
    from flask import jsonify
    with state_lock:
        # demo overrides take priority for display
        v   = state["demo_verdict"] or state["verdict"]
        vc  = "strike" if v == "STRIKE!" else ("ball" if v == "BALL!" else "waiting")
        spd = state["demo_speed"]   if state["demo_speed"] is not None else state["speed_kmh"]
        mx  = state["max_speed"]
        return jsonify(
            verdict       = v,
            verdict_class = vc,
            speed_kmh     = round(spd, 1),
            speed_mph     = round(spd / 1.609, 1),
            strikes       = state["strikes"],
            balls         = state["balls"],
            max_speed     = round(mx, 1),
            max_mph       = round(mx / 1.609, 1),
        )


import random

@app.route("/simulate/<action>", methods=["POST"])
def simulate(action):
    """Called by demo buttons on mobile. Instantly updates verdict + speed."""
    from flask import jsonify
    with state_lock:
        if action == "strike":
            spd = round(random.uniform(110, 150), 1)  # realistic pitch speed
            state["demo_verdict"] = "STRIKE!"
            state["demo_speed"]   = spd
            state["strikes"]     += 1
            if spd > state["max_speed"]:
                state["max_speed"] = spd
        elif action == "ball":
            spd = round(random.uniform(90, 135), 1)
            state["demo_verdict"] = "BALL!"
            state["demo_speed"]   = spd
            state["balls"]       += 1
            if spd > state["max_speed"]:
                state["max_speed"] = spd
        elif action == "reset":
            state["demo_verdict"] = None
            state["demo_speed"]   = None
            state["strikes"]      = 0
            state["balls"]        = 0
            state["max_speed"]    = 0.0

        v   = state["demo_verdict"] or state["verdict"]
        vc  = "strike" if v=="STRIKE!" else ("ball" if v=="BALL!" else "waiting")
        spd = state["demo_speed"] if state["demo_speed"] is not None else state["speed_kmh"]
        return jsonify(
            verdict       = v,
            verdict_class = vc,
            speed_kmh     = round(spd, 1),
            speed_mph     = round(spd / 1.609, 1),
            strikes       = state["strikes"],
            balls         = state["balls"],
        )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseball Web Server")
    parser.add_argument("--video", default="0",
                        help="Video source (0=webcam or file path)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--dist", type=float, default=18.44)
    args = parser.parse_args()

    src = int(args.video) if args.video == "0" else args.video

    ip = get_local_ip()
    print()
    print("=" * 55)
    print("  BASEBALL STRIKE DETECTION — WEB SERVER")
    print("=" * 55)
    print(f"  Video source : {src}")
    print(f"  Distance     : {args.dist} m")
    print()
    print("  Open on your MOBILE (same WiFi):")
    print(f"  --> http://{ip}:{args.port}")
    print()
    print("  Also works on PC:")
    print(f"  --> http://localhost:{args.port}")
    print("=" * 55)
    print()

    # Start detection in background thread
    t = threading.Thread(
        target=processing_thread,
        args=(src, args.dist),
        daemon=True
    )
    t.start()

    # Start Flask server
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
