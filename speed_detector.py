"""
speed_detector.py
─────────────────
Standalone baseball SPEED detection module.
- Detects the ball in each video frame using YOLOv8 (sports ball class)
- Tracks its position across frames
- Calculates speed in km/h and mph using pixel displacement + known distance

Usage:
    python speed_detector.py --video demo_video.mp4
    python speed_detector.py --video 0          (webcam)
"""

import argparse
import cv2
import numpy as np
from ultralytics import YOLO

from utils import (draw_panel, draw_speed, draw_footer,
                   draw_ball, draw_trajectory, calc_speed_kmh)


# ── Configuration ─────────────────────────────────────────────────────────────
YOLO_MODEL       = "yolov8n.pt"     # Downloads automatically first run
BALL_CLASS_ID    = 32               # COCO class 32 = sports ball
CONF_THRESHOLD   = 0.25            # Lower = more detections (may have noise)
KNOWN_DISTANCE_M = 18.44           # Pitcher-to-batter distance in metres (MLB)
# ──────────────────────────────────────────────────────────────────────────────


def run_speed_detection(video_source="e.mp4"):
    """
    Open a video/webcam, detect the baseball, compute and display speed.
    Press Q to quit. At the end, prints final speed to console.
    """
    print(f"\n[Speed Detector] Loading YOLO model: {YOLO_MODEL}")
    model = YOLO(YOLO_MODEL)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {video_source}")
        return

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print(f"[Speed Detector] FPS={fps:.1f}  Width={width}px")

    ball_history = []    # (frame_num, cx, cy)
    frame_num    = 0
    speed_kmh    = 0.0
    max_speed    = 0.0

    print("[Speed Detector] Running... Press Q to quit.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[Speed Detector] End of video.")
            break

        h, w = frame.shape[:2]

        # ── Ball Detection ─────────────────────────────────────────────────
        results = model(frame, classes=[BALL_CLASS_ID],
                        conf=CONF_THRESHOLD, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                conf = float(box.conf[0])

                ball_history.append((frame_num, cx, cy))
                draw_ball(frame, cx, cy)

                # Confidence label near ball
                cv2.putText(frame, f"{conf:.2f}", (cx + 16, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

        # ── Speed Calculation ──────────────────────────────────────────────
        speed_kmh = calc_speed_kmh(ball_history, fps, w, KNOWN_DISTANCE_M)
        if speed_kmh > max_speed:
            max_speed = speed_kmh

        # ── Draw Trajectory ────────────────────────────────────────────────
        draw_trajectory(frame, ball_history)

        # ── Draw UI ────────────────────────────────────────────────────────
        draw_panel(frame, top_height=115)

        cv2.putText(frame, "BASEBALL SPEED DETECTOR", (20, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (200, 220, 255), 2, cv2.LINE_AA)
        draw_speed(frame, speed_kmh, y=80)

        # Max speed
        cv2.putText(frame, f"Max: {max_speed:.1f} km/h  ({max_speed/1.609:.1f} mph)",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (200, 200, 200), 1, cv2.LINE_AA)

        # Frame counter
        cv2.putText(frame, f"Frame: {frame_num}", (w - 130, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        draw_footer(frame, "Speed Detector | Press Q to quit")
        cv2.imshow("Baseball Speed Detector", frame)

        frame_num += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("=" * 45)
    print(f"  Final Speed : {speed_kmh:.1f} km/h  ({speed_kmh/1.609:.1f} mph)")
    print(f"  Max Speed   : {max_speed:.1f} km/h  ({max_speed/1.609:.1f} mph)")
    print(f"  Frames Proc : {frame_num}")
    print("=" * 45)


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseball Speed Detector")
    parser.add_argument("--video", default="e.mp4",
                        help="Path to video file, or 0 for webcam")
    args = parser.parse_args()

    src = int(args.video) if args.video == "0" else args.video
    run_speed_detection(src)
