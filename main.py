"""
main.py — Baseball Strike Detection & Speed Measurement System
══════════════════════════════════════════════════════════════
Major Project — Computer Vision (Python)
Compatible with MediaPipe 0.10.x (new Tasks API)

Features:
  • Real-time ball detection using YOLOv8
  • Batter pose estimation using MediaPipe PoseLandmarker
  • Dynamic strike zone calculation from pose landmarks
  • Ball speed estimation in km/h and mph
  • Ball trajectory trail visualization
  • STRIKE / BALL verdict with live scoreboard
  • Session statistics at end

Usage:
    python main.py                          # webcam
    python main.py --video demo_video.mp4  # video file
    python main.py --video 0               # webcam (explicit)
    python main.py --dist 18.44            # set real-world distance (metres)

Keyboard:
    Q  = Quit
    S  = Simulate STRIKE ball (demo — places ball inside strike zone)
    B  = Simulate BALL  (demo — places ball outside strike zone)
    C  = Clear demo ball
    R  = Reset stats
    P  = Pause / Resume
"""

import argparse
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

from utils import (
    draw_panel, draw_footer, draw_ball, draw_trajectory,
    draw_strike_zone, draw_verdict, draw_speed,
    calc_speed_kmh,
    COLOR_STRIKE, COLOR_BALL, COLOR_WHITE, COLOR_GRAY
)
from strike_detector import get_strike_zone, is_strike, POSE_MODEL_PATH, POSE_MODEL_URL, download_pose_model


# ── Configuration ─────────────────────────────────────────────────────────────
YOLO_MODEL        = "yolov8n.pt"
BALL_CLASS_ID     = 32
CONF_THRESHOLD    = 0.25
SPEED_WINDOW      = 8
MAX_TRAIL         = 40
# ──────────────────────────────────────────────────────────────────────────────


def run(video_source=0, known_distance_m=18.44):
    """
    Main pipeline: open video, detect ball + pose, compute speed & verdict.
    """
    print("\n" + "="*55)
    print("  ⚾  Baseball Strike Detection & Speed System")
    print("="*55)
    print(f"  Source   : {video_source}")
    print(f"  Distance : {known_distance_m} m  (pitcher→batter)")

    # ── Download pose model if needed ──────────────────────────────────────
    download_pose_model()

    print("  Loading YOLO model…")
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
        print(f"\n[ERROR] Cannot open: {video_source}")
        return

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print(f"  FPS      : {fps:.1f}")
    print(f"  Width    : {width} px")
    print("\n  Controls: Q=Quit  S=Simulate Strike  B=Simulate Ball")
    print("            C=Clear demo  R=Reset stats  P=Pause\n")

    # ── State ──────────────────────────────────────────────────────────────
    ball_history   = []
    frame_num      = 0
    speed_kmh      = 0.0
    max_speed      = 0.0
    verdict        = "WAITING..."
    verdict_color  = COLOR_GRAY
    current_zone   = None
    demo_ball_pos  = None
    strike_count   = 0
    ball_count     = 0
    paused         = False
    start_time     = time.time()

    while cap.isOpened():

        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\n[Main] End of video / stream.")
                break

            h, w = frame.shape[:2]

            # ── 1. Pose Detection ─────────────────────────────────────────
            rgb_frame  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image   = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )
            pose_result = landmarker.detect(mp_image)

            if pose_result.pose_landmarks:
                landmarks    = pose_result.pose_landmarks[0]
                current_zone = get_strike_zone(landmarks, h, w)

                # Draw skeleton
                connections = [
                    (11,12),(11,13),(13,15),(12,14),(14,16),
                    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)
                ]
                for a, b in connections:
                    if a < len(landmarks) and b < len(landmarks):
                        ax, ay = int(landmarks[a].x*w), int(landmarks[a].y*h)
                        bx2, by2 = int(landmarks[b].x*w), int(landmarks[b].y*h)
                        cv2.line(frame, (ax, ay), (bx2, by2), (80, 80, 200), 2)
                for lm in landmarks:
                    lx, ly = int(lm.x*w), int(lm.y*h)
                    cv2.circle(frame, (lx, ly), 4, (60, 60, 180), -1)

            if current_zone:
                draw_strike_zone(frame, current_zone)

            # ── 2. Ball Detection (YOLO) ──────────────────────────────────
            yolo_results = yolo_model(
                frame, classes=[BALL_CLASS_ID],
                conf=CONF_THRESHOLD, verbose=False
            )
            ball_pos = None
            for r in yolo_results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    ball_pos = (cx, cy)
                    ball_history.append((frame_num, cx, cy))
                    draw_ball(frame, cx, cy)

            # ── 3. Speed Calculation ──────────────────────────────────────
            speed_kmh = calc_speed_kmh(
                ball_history, fps, w, known_distance_m, SPEED_WINDOW
            )
            if speed_kmh > max_speed:
                max_speed = speed_kmh

            # ── 4. Trajectory Trail ───────────────────────────────────────
            draw_trajectory(frame, ball_history, MAX_TRAIL)

            # ── 5. Verdict ────────────────────────────────────────────────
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

            # ── 6. Draw HUD ───────────────────────────────────────────────
            draw_panel(frame, top_height=130)

            cv2.putText(frame, "BASEBALL  STRIKE & SPEED", (20, 32),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, (200, 220, 255), 2, cv2.LINE_AA)
            draw_verdict(frame, verdict, verdict_color, y=78)
            draw_speed(frame, speed_kmh, y=112)

            # Scoreboard (top-right corner)
            sb_x = w - 200
            cv2.rectangle(frame, (sb_x-10, 5), (w-5, 128), (0, 0, 0), -1)
            cv2.rectangle(frame, (sb_x-10, 5), (w-5, 128), (100,100,100), 1)
            cv2.putText(frame, "SCOREBOARD", (sb_x, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,220,255), 1)
            cv2.putText(frame, f"Strikes : {strike_count}", (sb_x, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_STRIKE, 2)
            cv2.putText(frame, f"Balls   : {ball_count}", (sb_x, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_BALL, 2)
            elapsed = int(time.time() - start_time)
            cv2.putText(frame,
                        f"Time : {elapsed//60:02d}:{elapsed%60:02d}", (sb_x, 112),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GRAY, 1)

            draw_footer(frame,
                "Baseball Strike & Speed | Q=Quit  S=Strike  B=Ball  C=Clear  R=Reset  P=Pause")
            frame_num += 1

        # ── Show Frame ────────────────────────────────────────────────────
        if paused:
            cv2.putText(frame, "  [[ PAUSED ]]  ", (w//2-120, h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (0,220,255), 4)
        cv2.imshow("Baseball Strike Detection & Speed", frame)

        # ── Keyboard ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[Main] User quit.")
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('r'):
            strike_count = ball_count = 0
            ball_history = []
            speed_kmh = max_speed = 0.0
            verdict = "WAITING..."
            verdict_color = COLOR_GRAY
            demo_ball_pos = None
            start_time = time.time()
        elif key == ord('s') and current_zone:
            zl, zt, zr, zb = current_zone
            demo_ball_pos = ((zl+zr)//2, (zt+zb)//2)
            print("[Main] Demo: Simulated STRIKE.")
        elif key == ord('b') and current_zone:
            zl, zt, zr, zb = current_zone
            demo_ball_pos = (zr+80, (zt+zb)//2)
            print("[Main] Demo: Simulated BALL.")
        elif key == ord('c'):
            demo_ball_pos = None
            verdict = "WAITING..."
            verdict_color = COLOR_GRAY

    # ── Session Summary ───────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

    elapsed = int(time.time() - start_time)
    print("\n" + "="*50)
    print("  SESSION SUMMARY")
    print("="*50)
    print(f"  Duration    : {elapsed//60:02d}:{elapsed%60:02d}")
    print(f"  Frames Proc : {frame_num}")
    print(f"  Strikes     : {strike_count}")
    print(f"  Balls       : {ball_count}")
    print(f"  Max Speed   : {max_speed:.1f} km/h  ({max_speed/1.609:.1f} mph)")
    print(f"  Last Speed  : {speed_kmh:.1f} km/h")
    print("="*50 + "\n")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Baseball Strike Detection & Speed System"
    )
    parser.add_argument(
        "--video", default="0",
        help="Video file path or 0 for webcam (default: 0 = webcam)"
    )
    parser.add_argument(
        "--dist", type=float, default=18.44,
        help="Real-world distance in metres for speed calibration (default: 18.44)"
    )
    args = parser.parse_args()
    source = int(args.video) if args.video == "0" else args.video
    run(source, args.dist)
