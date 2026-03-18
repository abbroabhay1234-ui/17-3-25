"""
template_tracker.py
═══════════════════
DETECTS BASEBALL USING A SPECIFIC IMAGE TEMPLATE + STRIKE ZONE
Instead of tracking all movement, this looks only for the exact
pixel pattern of the baseball template you provide.

HOW TO USE IT:
1. Save a cropped image of the baseball from your video as "template.png"
   in this folder (baseball_project).
   (It should just be the ball, as tightly cropped as possible).
2. Run this script:
   python template_tracker.py --video "C:\\Users\\a4266\\Downloads\\Baseball3d.mp4"
"""

import argparse
import os
import time
import math

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from strike_detector import download_pose_model, get_strike_zone, is_strike, POSE_MODEL_PATH
from utils import draw_strike_zone, draw_panel, draw_verdict, draw_speed, draw_footer, COLOR_STRIKE, COLOR_BALL, COLOR_GRAY

# ─── TEMPLATE CONFIG ──────────────────────────────────────────────────────────
TEMPLATE_IMG_PATH  = "template.png"     # The image of the ball to search for
MATCH_THRESHOLD    = 0.70               # OpenCV match threshold (0.0 to 1.0)
MIN_TRAVEL_FRAC    = 0.15               # Minimum travel % to trigger verdict
VERDICT_HOLD_SEC   = 2.5                # How long to display verdict
COOLDOWN_SEC       = 1.5                # Minimum time between pitches

class TemplateBallDetector:
    def __init__(self, template_path):
        if not os.path.exists(template_path):
            print(f"[ERROR] Template image not found: {template_path}")
            print(f"Please crop an image of the baseball and save it as '{template_path}'.")
            self.template = None
        else:
            self.template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            self.th, self.tw = self.template.shape[:2]
            print(f"[TemplateTracker] Loaded template: {self.tw}x{self.th} pixels")

        self.trail = []
        self.speed_kmh = 0.0

    def detect(self, frame, known_dist_m):
        if self.template is None:
            return None

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Multi-scale template matching to handle balls of different sizes
        best_match = None
        best_val = -1
        best_loc = None
        best_scale = 1.0

        scales = [0.6, 0.8, 1.0, 1.2, 1.4]  # scales to check

        for scale in scales:
            resized_template = cv2.resize(self.template, (0, 0), fx=scale, fy=scale)
            if resized_template.shape[0] > gray_frame.shape[0] or resized_template.shape[1] > gray_frame.shape[1]:
                continue
            
            res = cv2.matchTemplate(gray_frame, resized_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)

            if max_val > best_val:
                best_val = max_val
                best_loc = max_loc
                best_scale = scale

        if best_val >= MATCH_THRESHOLD:
            # Found the ball
            w = int(self.tw * best_scale)
            h = int(self.th * best_scale)
            cx = best_loc[0] + w // 2
            cy = best_loc[1] + h // 2

            now = time.time()
            self.trail.append((now, cx, cy))
            
            # Keep trail for 0.6 seconds
            self.trail = [(t, x, y) for t, x, y in self.trail if now - t < 0.6]
            self._calc_speed(gray_frame.shape[1], known_dist_m)
            
            return (cx, cy, w, h)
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


# ─── MAIN LOOP ───────────────────────────────────────────────────────────────
def run(video_source, known_dist_m):
    download_pose_model()
    
    # Initialize Pose
    base_opts = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    pose_opts = mp_vision.PoseLandmarkerOptions(base_options=base_opts, num_poses=1)
    landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)

    # Initialize Template Detector
    detector = TemplateBallDetector(TEMPLATE_IMG_PATH)
    if detector.template is None:
        print("[ERROR] Cannot run without a template image.")
        return

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_source}")
        return

    last_zone = None
    verdict = "WAITING"
    vclass = "waiting"
    vcolor = COLOR_GRAY
    verdict_time = 0.0
    cooldown_end = 0.0
    strike_count = 0
    ball_count = 0
    max_speed = 0.0

    print("[TemplateTracker] Running...")
    
    frame_skip = 2  # process 1 frame, skip the next N to keep up with real-time speed
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Video ended.")
            break
            
        frame_count += 1
        
        h, w = frame.shape[:2]
        now = time.time()

        if verdict != "WAITING" and (now - verdict_time) > VERDICT_HOLD_SEC:
            verdict = "WAITING"
            vclass = "waiting"
            vcolor = COLOR_GRAY
            detector.reset()

        # 1. Pose Zone
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pres = landmarker.detect(mp_img)

        if pres.pose_landmarks:
            lms = pres.pose_landmarks[0]
            last_zone = get_strike_zone(lms, h, w)
            draw_strike_zone(frame, last_zone)

        # 2. Match Template (skip frames for performance)
        ball_pos = None
        if frame_count % frame_skip == 0:
            ball = detector.detect(frame, known_dist_m)
            if ball and verdict == "WAITING":
                cx, cy, bx_w, bx_h = ball
                ball_pos = (cx, cy)
                
                # Draw detected box
                cv2.rectangle(frame, (cx - bx_w//2, cy - bx_h//2), (cx + bx_w//2, cy + bx_h//2), (0, 255, 255), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(frame, "TEMPLATE MATCH", (cx-40, cy-bx_h//2-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)

                # Check verdict logic
                travel = detector.travel_distance()
                if travel >= (w * MIN_TRAVEL_FRAC) and now > cooldown_end and last_zone:
                    if is_strike(ball_pos, last_zone):
                        verdict = "STRIKE!"; vclass = "strike"; vcolor = COLOR_STRIKE
                        strike_count += 1
                    else:
                        verdict = "BALL!";   vclass = "ball";   vcolor = COLOR_BALL
                        ball_count += 1
                    verdict_time = now
                    cooldown_end = now + COOLDOWN_SEC
                    if detector.speed_kmh > max_speed: max_speed = detector.speed_kmh
        
        # Always draw trail even on skipped frames if recent
        if frame_count % frame_skip != 0:
            if len(detector.trail) > 0 and (now - detector.trail[-1][0]) < 0.6:
               cx, cy = detector.trail[-1][1], detector.trail[-1][2]
               cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
               
        detector.draw_trail(frame)

        # 3. HUD
        draw_panel(frame, 118)
        cv2.putText(frame, "TEMPLATE BASEBALL DETECTION", (10, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (180,210,255), 2, cv2.LINE_AA)
        draw_verdict(frame, verdict, vcolor, y=75)
        draw_speed(frame, detector.speed_kmh, y=110)
        draw_footer(frame, f"Template File: {TEMPLATE_IMG_PATH} | Strikes: {strike_count} Bulls: {ball_count}")

        cv2.imshow("Template Detection", frame)
        
        # Keep real-time playback by waiting ~30ms (if processing is fast) 
        # but don't block for long periods
        key = cv2.waitKey(max(1, 33 - int((time.time() - now) * 1000))) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Video file path")
    parser.add_argument("--dist", type=float, default=18.44)
    args = parser.parse_args()
    
    run(args.video, args.dist)
