"""
create_test_video.py
────────────────────
Creates a synthetic baseball test video with:
- A batter silhouette (stick figure) with a strike zone box
- A white ball flying from left to right across the frame
- Realistic ball trajectory (slight arc)

Run: python create_test_video.py
Output: test_baseball.mp4
"""

import cv2
import numpy as np
import math

OUTPUT    = "a.mp4"
WIDTH     = 1280
HEIGHT    = 720
FPS       = 30
DURATION  = 8   # seconds
FRAMES    = FPS * DURATION

def draw_batter(frame, w, h):
    """Draw a simple batter stick figure on the right side."""
    cx = int(w * 0.75)   # batter at 75% from left

    # Body proportions
    head_y  = int(h * 0.28)
    chest_y = int(h * 0.45)
    hip_y   = int(h * 0.58)
    knee_y  = int(h * 0.72)
    foot_y  = int(h * 0.85)

    color  = (60, 180, 60)
    thick  = 4

    # Head
    cv2.circle(frame, (cx, head_y), 28, color, thick)
    # Neck → chest
    cv2.line(frame, (cx, head_y+28), (cx, chest_y), color, thick)
    # Chest → hips
    cv2.line(frame, (cx, chest_y), (cx, hip_y), color, thick)
    # Shoulders → arms (bat swing pose)
    cv2.line(frame, (cx-45, int(h*0.40)), (cx+45, int(h*0.38)), color, thick)
    # Bat
    cv2.line(frame, (cx+45, int(h*0.38)), (cx-30, int(h*0.25)), (200,200,100), 5)
    # Legs
    cv2.line(frame, (cx, hip_y), (cx-25, knee_y), color, thick)
    cv2.line(frame, (cx, hip_y), (cx+25, knee_y), color, thick)
    cv2.line(frame, (cx-25, knee_y), (cx-30, foot_y), color, thick)
    cv2.line(frame, (cx+25, knee_y), (cx+30, foot_y), color, thick)

    # Strike zone box
    zone_l = cx - 55
    zone_r = cx + 55
    zone_t = int(h * 0.38)
    zone_b = int(h * 0.68)
    cv2.rectangle(frame, (zone_l, zone_t), (zone_r, zone_b), (0, 220, 255), 3)
    cv2.putText(frame, "STRIKE ZONE", (zone_l - 10, zone_t - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,255), 2)

    return (zone_l, zone_t, zone_r, zone_b)

def draw_field(frame, w, h):
    """Draw simple baseball field background."""
    # Sky gradient
    for y in range(h//2):
        alpha = y / (h//2)
        col = (int(100 + 50*alpha), int(140 + 50*alpha), int(200 + 40*alpha))
        cv2.line(frame, (0, y), (w, y), col, 1)
    # Ground
    cv2.rectangle(frame, (0, h//2), (w, h), (30, 100, 30), -1)
    # Pitcher mound line
    cv2.line(frame, (int(w*0.25), h//2), (int(w*0.25), h),
             (200, 180, 140), 2)
    cv2.putText(frame, "PITCHER", (int(w*0.20), h//2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,200,160), 1)

def create_test_video():
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT, fourcc, FPS, (WIDTH, HEIGHT))

    # Ball trajectory: from left (~25%) to right (~75%)
    START_X = int(WIDTH * 0.22)
    END_X   = int(WIDTH * 0.76)
    START_Y = int(HEIGHT * 0.52)   # pitching height
    END_Y   = int(HEIGHT * 0.53)   # batter chest height

    # Zone box for the batter (matches draw_batter)
    ZONE_L = int(WIDTH * 0.75) - 55
    ZONE_R = int(WIDTH * 0.75) + 55
    ZONE_T = int(HEIGHT * 0.38)
    ZONE_B = int(HEIGHT * 0.68)

    pitch_frames = int(FPS * 0.5)     # ball travels in 0.5 second
    rest_frames  = int(FPS * 1.0)     # pause 1 sec between pitches

    strikes = 0
    balls   = 0

    frame_idx   = 0
    pitch_num   = 0
    # Pitches: True=strike, False=ball (ball above zone)
    pitch_plan  = [True, False, True, True, False, True, False, True]

    while frame_idx < FRAMES:
        if pitch_num >= len(pitch_plan):
            pitch_num = 0

        is_strike_pitch = pitch_plan[pitch_num]

        # Ball heights for strike vs ball
        if is_strike_pitch:
            ball_end_y = int((ZONE_T + ZONE_B) / 2)   # mid-zone
        else:
            ball_end_y = ZONE_T - 30                   # above zone = ball

        # Animate pitch
        for i in range(pitch_frames + rest_frames):
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            draw_field(frame, WIDTH, HEIGHT)
            draw_batter(frame, WIDTH, HEIGHT)

            # Ball position
            if i < pitch_frames:
                t = i / pitch_frames
                bx = int(START_X + t * (END_X - START_X))
                # Slight arc
                arc = math.sin(t * math.pi) * -15
                by = int(START_Y + t * (ball_end_y - START_Y) + arc)

                # Draw ball (white circle with shadow)
                cv2.circle(frame, (bx, by), 16, (50, 50, 50), -1)
                cv2.circle(frame, (bx-2, by-2), 14, (255, 255, 255), -1)
                cv2.circle(frame, (bx-4, by-4), 6,  (220, 220, 220), -1)

            elif i == pitch_frames:
                # Show verdict
                in_zone = (ZONE_L <= END_X <= ZONE_R and ZONE_T <= ball_end_y <= ZONE_B)
                if in_zone:
                    strikes += 1
                else:
                    balls += 1

            # HUD
            cv2.rectangle(frame, (0, 0), (WIDTH, 90), (10, 10, 25), -1)
            cv2.putText(frame, "BASEBALL STRIKE DETECTION TEST",
                        (30, 35), cv2.FONT_HERSHEY_DUPLEX, 0.9,
                        (180, 210, 255), 2, cv2.LINE_AA)

            # Verdict on rest frames
            if i >= pitch_frames:
                in_zone = (ZONE_L <= END_X <= ZONE_R and ZONE_T <= ball_end_y <= ZONE_B)
                if in_zone:
                    v_text, v_col = "STRIKE!", (0, 0, 255)
                else:
                    v_text, v_col = "BALL!",   (0, 200, 50)
                cv2.putText(frame, v_text, (30, 75),
                            cv2.FONT_HERSHEY_DUPLEX, 1.5, v_col, 4, cv2.LINE_AA)

            # Speed simulation
            spd = round(120 + pitch_num * 3.5 + (7 if is_strike_pitch else 0), 1)
            cv2.putText(frame, f"Speed: {spd} km/h  ({spd/1.609:.1f} mph)",
                        (WIDTH//2 + 100, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,200,50), 2)

            # Scoreboard
            cv2.rectangle(frame, (WIDTH-200, 0), (WIDTH, 90), (5, 5, 20), -1)
            cv2.putText(frame, f"Strikes: {strikes}", (WIDTH-185, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 60, 60), 2)
            cv2.putText(frame, f"Balls  : {balls}", (WIDTH-185, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 255, 80), 2)

            cv2.putText(frame, "TEST VIDEO | Baseball Strike Detection",
                        (10, HEIGHT-15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (150,150,150), 1)

            out.write(frame)
            frame_idx += 1
            if frame_idx >= FRAMES:
                break

        pitch_num += 1

    out.release()
    print(f"[OK] Test video created: {OUTPUT}")
    print(f"     Duration: {FRAMES/FPS:.1f} sec | {FPS} fps | {WIDTH}x{HEIGHT}")


if __name__ == "__main__":
    print("Creating test baseball video...")
    create_test_video()
    print("Done! Run: python accurate_detection.py --video test_baseball.mp4 --web")
