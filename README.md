# ⚾ Baseball Strike Detection & Speed Measurement System

**Major Project | Computer Vision | Python | VTU**

---

## 📌 What Is This Project?

This is a **real-time baseball strike zone detection and pitch speed measurement system** built with computer vision and machine learning.

You point a camera (webcam, laptop camera, or mobile phone via IP) at a baseball pitch, and the system:
- **Detects the baseball** in every frame using YOLOv8 (a deep learning object detector)
- **Tracks the batter's body** with MediaPipe pose estimation (33 body keypoints)
- **Draws the strike zone** dynamically over the batter based on MLB rules (shoulder to knee height, shoulder width)
- **Decides STRIKE or BALL** in real time and displays it on screen
- **Calculates pitch speed** in both km/h and mph
- **Streams a live dashboard** to any mobile phone on the same Wi-Fi network

This was developed as a **VTU (Visvesvaraya Technological University) Major Project** in Computer Science / Electronics, March 2026.

---

## ⚙️ Technologies Used

| Library | Version | Purpose |
|---|---|---|
| Python | 3.9+ | Core language |
| OpenCV (`cv2`) | 4.8+ | Video capture, drawing, background subtraction |
| YOLOv8 (Ultralytics) | 8.0+ | Real-time ball detection (sports ball = class 32) |
| MediaPipe | 0.10+ | Full-body pose landmark estimation |
| Flask | 2.0+ | Mobile web dashboard (live video + stats) |
| NumPy | 1.24+ | Math and array operations |

---

## 🗂️ Project Files Explained

```
baseball_project/
│
├── main.py                 # Full integrated system (YOLOv8 + MediaPipe, local window)
├── final_tracker.py        # ★ Best tracker — strict YOLO + aspect ratio filtering + optional web stream
├── realtime_game.py        # Real-game mode: MOG2 background subtraction + YOLO fallback + Flask stream
├── web_server.py           # Standalone Flask web server for mobile viewing
├── accurate_detection.py   # Advanced / experimental high-accuracy detection
├── template_tracker.py     # Template matching-based ball tracker
│
├── strike_detector.py      # Shared module: strike zone logic (get_strike_zone, is_strike)
├── speed_detector.py       # Standalone speed calculation module
├── utils.py                # Shared drawing helpers (draw_verdict, draw_speed, etc.)
│
├── create_test_video.py    # Utility to generate a synthetic test video
├── pose_landmarker_full.task  # MediaPipe full pose model (downloaded automatically)
├── yolov8n.pt              # YOLOv8 nano model weights
├── template.png            # Baseball template image for template_tracker.py
├── requirements.txt        # Python dependencies
│
├── a.mp4 – h.mp4           # Sample / test video clips
└── README.md               # This file
```

---

## 🧠 How It Works (Step by Step)

### 1. Ball Detection — YOLOv8
YOLOv8 is a state-of-the-art object detection model. The system uses it to detect **sports balls (class ID 32)** in each video frame. An aspect ratio filter is also applied to reject false positives (only roughly circular objects pass).

### 2. Pose Estimation — MediaPipe
MediaPipe detects **33 body landmarks** on the batter. Key joints used:
- **Shoulders** → top of the strike zone
- **Hips** → reference midpoint
- **Knees** → bottom of the strike zone

### 3. Strike Zone Calculation
Based on MLB rules (simplified):
```
Top    = midpoint between shoulders and hips
Bottom = hollow of the knees
Width  = shoulder width ± padding
```

### 4. Speed Calculation
```
pixel_distance = sqrt((x2-x1)² + (y2-y1)²)
real_distance  = pixel_distance × (known_metres / frame_width)
speed (m/s)    = real_distance / time_elapsed
speed (km/h)   = speed × 3.6
```
You specify the real-world pitch distance using `--dist` (default 18.44 m for MLB).

### 5. Verdict
- Ball center **inside** the strike zone rectangle → **STRIKE** 🔴
- Ball center **outside** → **BALL** 🟢

---

## 🚀 Installation & Setup

### Step 1 — Install Python 3.9+
Download from [python.org](https://python.org) if not already installed.

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — (Optional) Add a video file
Place a baseball pitch video (e.g. `demo_video.mp4`) in the project folder.  
Otherwise, the system defaults to your webcam (`--video 0`).

---

## ▶️ How to Run

### ★ Recommended: Final Tracker (Best Accuracy)
```bash
python final_tracker.py --video a.mp4
python final_tracker.py --video 0              # webcam
python final_tracker.py --video a.mp4 --web    # + stream to mobile browser
python final_tracker.py --video a.mp4 --dist 14.0 --px 800  # calibrated speed
```

### Full System (Original)
```bash
python main.py                            # webcam
python main.py --video demo_video.mp4     # video file
python main.py --dist 15.0               # custom pitch distance (metres)
```

### Real-Game Mode (MOG2 + YOLO + Mobile Stream)
```bash
python realtime_game.py                   # webcam, default 18.44 m
python realtime_game.py --video a.mp4 --dist 14.0
```

### Mobile Web Dashboard Only
```bash
python web_server.py --video 0            # webcam
python web_server.py --video a.mp4 --port 5000
```
Then open `http://<your-laptop-IP>:5000` on your phone (same Wi-Fi).

### Speed Detection Only
```bash
python speed_detector.py --video a.mp4
```

---

## 📱 Mobile Dashboard

When running `web_server.py`, `realtime_game.py`, or `final_tracker.py --web`:

1. The script prints a URL like `http://192.168.1.5:5000`
2. Open that URL on any phone connected to the **same Wi-Fi**
3. You see the **live video feed**, STRIKE/BALL verdict, speed, and scoreboard
4. Demo buttons let you simulate a STRIKE or BALL manually

---

## ⌨️ Keyboard Controls (Local Window)

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `S` | Simulate a STRIKE (demo mode) |
| `B` | Simulate a BALL (outside zone) |
| `C` | Clear demo ball |
| `R` | Reset statistics |
| `P` | Pause / Resume |

---

## 📷 Camera Setup Tips (Real Game)

- Mount the laptop/camera **on a tripod to the SIDE** of the pitch (perpendicular view)
- Both **pitcher and batter** should be visible in the same frame
- The ball should fly **horizontally** (left → right) across the frame
- Use `--dist` to set the actual pitcher-to-batter distance in metres

**Distance Reference:**
| Game Type | Distance |
|---|---|
| MLB / Standard | 18.44 m |
| Cricket pitch | 20.12 m |
| College / Custom | 14–18 m |

---

## 📊 Output Display

Each running script shows:
- **STRIKE / BALL** verdict with colour coding (Red = Strike, Green = Ball)
- **Real-time pitch speed** in km/h and mph
- **Max speed** recorded in the session
- **Scoreboard** showing total strikes and balls counted
- **Ball trajectory trail** on the video frame
- **Dynamic strike zone box** overlaid on the batter

---

## ⚠️ Known Limitations

- Speed accuracy depends on camera angle and the `--dist` calibration value
- Ball detection requires reasonable lighting and contrast
- A single camera gives 2D information only — 3D tracking needs multiple cameras
- Background subtraction (MOG2) mode may pick up non-ball motion in busy scenes

---

## 👨‍💻 Author

**Major Project — Baseball Strike Detection & Speed Measurement**  
Department of Computer Science / Electronics  
Visvesvaraya Technological University (VTU)  
March 2026
