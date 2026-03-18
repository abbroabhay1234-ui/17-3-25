"""
strike_detector.py
──────────────────
Standalone strike zone detection module.
Compatible with MediaPipe 0.10.x (new Tasks API).

- Uses MediaPipe Pose Landmarker to detect batter's body landmarks
- Dynamically calculates the strike zone (knees → mid-chest, shoulder width)
- Uses YOLOv8 to detect the baseball
- Determines STRIKE or BALL based on ball position vs strike zone

Usage:
    python strike_detector.py --video demo_video.mp4
    python strike_detector.py --video 0          (webcam)
"""

import argparse
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

from utils import (draw_panel, draw_footer, draw_ball,
                   draw_strike_zone, draw_verdict,
                   COLOR_STRIKE, COLOR_BALL, COLOR_WHITE, COLOR_GRAY)


# ── Configuration ─────────────────────────────────────────────────────────────
YOLO_MODEL        = "yolov8n.pt"
BALL_CLASS_ID     = 32
CONF_THRESHOLD    = 0.25
POSE_MODEL_PATH   = "pose_landmarker_full.task"   # downloaded below
POSE_MODEL_URL    = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)
# ──────────────────────────────────────────────────────────────────────────────

# Landmark indices (MediaPipe Pose)
IDX_LEFT_SHOULDER  = 11
IDX_RIGHT_SHOULDER = 12
IDX_LEFT_HIP       = 23
IDX_RIGHT_HIP      = 24
IDX_LEFT_KNEE      = 25
IDX_RIGHT_KNEE     = 26


def download_pose_model():
    """Download the MediaPipe pose model file if not present."""
    if not os.path.exists(POSE_MODEL_PATH):
        print(f"[Strike Detector] Downloading pose model (~29 MB)...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
        print("[Strike Detector] Pose model downloaded OK.")
    else:
        print("[Strike Detector] Pose model found locally.")


def get_strike_zone(landmarks, frame_h, frame_w):
    """
    Compute strike zone bounding box from MediaPipe Pose landmarks list.
    Each landmark has .x, .y (normalized 0-1).
    Returns (left, top, right, bottom) in pixels, or None if missing.
    """
    def px(idx):
        lm = landmarks[idx]
        return int(lm.x * frame_w), int(lm.y * frame_h)

    try:
        ls = px(IDX_LEFT_SHOULDER)
        rs = px(IDX_RIGHT_SHOULDER)
        lh = px(IDX_LEFT_HIP)
        rh = px(IDX_RIGHT_HIP)
        lk = px(IDX_LEFT_KNEE)
        rk = px(IDX_RIGHT_KNEE)
    except (IndexError, AttributeError):
        return None

    zone_top    = int((ls[1] + rs[1] + lh[1] + rh[1]) / 4)
    zone_bottom = int((lk[1] + rk[1]) / 2)
    zone_left   = min(ls[0], rs[0]) - 25
    zone_right  = max(ls[0], rs[0]) + 25

    if zone_bottom <= zone_top or zone_right <= zone_left:
        return None

    return (zone_left, zone_top, zone_right, zone_bottom)


def is_strike(ball_pos, zone):
    """Return True if ball center is inside the strike zone."""
    bx, by = ball_pos
    zl, zt, zr, zb = zone
    return zl <= bx <= zr and zt <= by <= zb


def run_strike_detection(video_source="demo_video.mp4"):
    """
    Open video/webcam, detect batter pose + ball, display STRIKE / BALL verdict.
    Keyboard:
      S = simulate ball INSIDE zone (demo strike)
      B = simulate ball OUTSIDE zone (demo ball)
      C = clear demo ball
      Q = quit
    """
    download_pose_model()

    print(f"\n[Strike Detector] Loading YOLO model: {YOLO_MODEL}")
    yolo_model = YOLO(YOLO_MODEL)

    # ── Build MediaPipe Pose Landmarker ────────────────────────────────────
    base_options = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        num_poses=1,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {video_source}")
        return

    print("[Strike Detector] Running... Press Q to quit, S=Strike, B=Ball\n")

    verdict       = "WAITING..."
    verdict_color = COLOR_GRAY
    current_zone  = None
    demo_ball_pos = None
    strike_count  = 0
    ball_count    = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[Strike Detector] End of video.")
            break

        h, w = frame.shape[:2]

        # ── Pose Detection ─────────────────────────────────────────────────
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        pose_result = landmarker.detect(mp_image)

        if pose_result.pose_landmarks:
            landmarks    = pose_result.pose_landmarks[0]
            current_zone = get_strike_zone(landmarks, h, w)

            # Draw skeleton manually
            connections = [
                (11,12),(11,13),(13,15),(12,14),(14,16),
                (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)
            ]
            for a, b in connections:
                if a < len(landmarks) and b < len(landmarks):
                    ax, ay = int(landmarks[a].x*w), int(landmarks[a].y*h)
                    bx, by = int(landmarks[b].x*w), int(landmarks[b].y*h)
                    cv2.line(frame, (ax, ay), (bx, by), (100, 100, 230), 2)
            for lm in landmarks:
                cx2, cy2 = int(lm.x*w), int(lm.y*h)
                cv2.circle(frame, (cx2, cy2), 4, (80, 80, 200), -1)

        if current_zone:
            draw_strike_zone(frame, current_zone)

        # ── Ball Detection (YOLO) ──────────────────────────────────────────
        yolo_results = yolo_model(frame, classes=[BALL_CLASS_ID],
                                  conf=CONF_THRESHOLD, verbose=False)
        ball_pos = None
        for r in yolo_results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx2 = int((x1 + x2) / 2)
                cy2 = int((y1 + y2) / 2)
                ball_pos = (cx2, cy2)
                draw_ball(frame, cx2, cy2)

        # ── Verdict Logic ──────────────────────────────────────────────────
        active_ball = ball_pos or demo_ball_pos
        if active_ball and current_zone:
            if is_strike(active_ball, current_zone):
                verdict       = "STRIKE!"
                verdict_color = COLOR_STRIKE
                strike_count  += 1
            else:
                verdict       = "BALL!"
                verdict_color = COLOR_BALL
                ball_count    += 1

        if demo_ball_pos:
            draw_ball(frame, *demo_ball_pos)
            cv2.putText(frame, "[DEMO]",
                        (demo_ball_pos[0]+18, demo_ball_pos[1]-16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,100), 2)

        # ── Draw UI ────────────────────────────────────────────────────────
        draw_panel(frame, top_height=120)
        draw_verdict(frame, verdict, verdict_color, y=70)
        cv2.putText(frame, f"Strikes: {strike_count}  Balls: {ball_count}",
                    (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WHITE, 2)
        draw_footer(frame,
                    "Strike Detector | Q=Quit  S=Strike  B=Ball  C=Clear")
        cv2.imshow("Baseball Strike Detector", frame)

        # ── Keyboard ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and current_zone:
            zl, zt, zr, zb = current_zone
            demo_ball_pos = ((zl+zr)//2, (zt+zb)//2)
        elif key == ord('b') and current_zone:
            zl, zt, zr, zb = current_zone
            demo_ball_pos = (zr+80, (zt+zb)//2)
        elif key == ord('c'):
            demo_ball_pos = None
            verdict       = "WAITING..."
            verdict_color = COLOR_GRAY

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("="*40)
    print(f"  Total Strikes : {strike_count}")
    print(f"  Total Balls   : {ball_count}")
    print("="*40)


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseball Strike Detector")
    parser.add_argument("--video", default="0",
                        help="Path to video file or 0 for webcam (default: webcam)")
    args = parser.parse_args()
    src = int(args.video) if args.video == "0" else args.video
    run_strike_detection(src)
