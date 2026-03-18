"""
utils.py — Shared utilities for Baseball Strike Detection & Speed Project
"""
import cv2
import numpy as np


# ─── Color Palette ────────────────────────────────────────────────────────────
COLOR_STRIKE    = (0,   0,   255)   # Red    → Strike
COLOR_BALL      = (0,   255,  0)   # Green  → Ball
COLOR_ZONE      = (0,   220, 255)  # Yellow → Strike zone box
COLOR_BALL_DOT  = (0,   165, 255)  # Orange → Ball circle
COLOR_SPEED     = (255, 200,   0)  # Gold   → Speed text
COLOR_WHITE     = (255, 255, 255)
COLOR_BLACK     = (0,     0,   0)
COLOR_GRAY      = (180, 180, 180)


# ─── Drawing Helpers ──────────────────────────────────────────────────────────
def draw_panel(frame, top_height=120):
    """Draw a semi-transparent dark header panel."""
    overlay = frame.copy()
    h, w = frame.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, top_height), (10, 10, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)


def draw_verdict(frame, verdict, color, y=65):
    """Draw the large verdict text (STRIKE! / BALL! / WAITING...)."""
    text = f"  {verdict}  "
    cv2.putText(frame, text, (20, y),
                cv2.FONT_HERSHEY_DUPLEX, 1.8, color, 5, cv2.LINE_AA)
    cv2.putText(frame, text, (20, y),
                cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 2, cv2.LINE_AA)


def draw_speed(frame, speed_kmh, y=105):
    """Draw speed info."""
    speed_mph = speed_kmh / 1.60934
    text = f"Speed: {speed_kmh:.1f} km/h  ({speed_mph:.1f} mph)"
    cv2.putText(frame, text, (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_SPEED, 2, cv2.LINE_AA)


def draw_footer(frame, text="Baseball Strike & Speed System | Press Q to quit"):
    h, w = frame.shape[:2]
    cv2.putText(frame, text, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GRAY, 1, cv2.LINE_AA)


def draw_ball(frame, cx, cy, radius=14):
    """Draw detected ball with glow effect."""
    cv2.circle(frame, (cx, cy), radius + 4, (0, 100, 200), -1)  # glow
    cv2.circle(frame, (cx, cy), radius, COLOR_BALL_DOT, -1)
    cv2.circle(frame, (cx, cy), radius, COLOR_WHITE, 2)


def draw_strike_zone(frame, zone, label=True):
    """Draw the strike zone rectangle."""
    if not zone: return
    zl, zt, zr, zb = zone
    cv2.rectangle(frame, (zl, zt), (zr, zb), COLOR_ZONE, 3)
    # Corner accents
    size = 12
    corners = [(zl, zt), (zr, zt), (zl, zb), (zr, zb)]
    for cx, cy in corners:
        cv2.circle(frame, (cx, cy), 5, COLOR_WHITE, -1)
    if label:
        cv2.putText(frame, "STRIKE ZONE", (zl, zt - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_ZONE, 2, cv2.LINE_AA)


def draw_trajectory(frame, history, max_points=30):
    """Draw ball trajectory trail."""
    pts = history[-max_points:]
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        thickness = max(1, int(alpha * 4))
        color = (int(0 * alpha), int(165 * alpha), int(255 * alpha))
        cv2.line(frame, (pts[i-1][1], pts[i-1][2]),
                        (pts[i][1],   pts[i][2]),
                 color, thickness, cv2.LINE_AA)


# ─── Math Helpers ─────────────────────────────────────────────────────────────
def pixel_distance(p1, p2):
    return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)


def calc_speed_kmh(ball_history, fps, frame_width,
                   known_distance_m=18.44, window=8):
    """
    Estimate ball speed in km/h from recent ball positions.
    ball_history: list of (frame_num, cx, cy)
    fps: video frames per second
    frame_width: frame width in pixels (used for pixel→meter calibration)
    known_distance_m: real-world distance the ball travels (default: pitcher dist)
    window: number of frames to average over
    """
    if len(ball_history) < window:
        return 0.0

    first = ball_history[-window]
    last  = ball_history[-1]

    px_dist = pixel_distance((first[1], first[2]), (last[1], last[2]))
    frame_diff = last[0] - first[0]
    if frame_diff <= 0:
        return 0.0

    time_s = frame_diff / fps
    m_per_px = known_distance_m / frame_width
    dist_m = px_dist * m_per_px
    speed_ms = dist_m / time_s
    return speed_ms * 3.6  # → km/h
