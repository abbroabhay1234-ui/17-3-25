
import os
import sys
import argparse
import subprocess
import time

def print_banner():
    print("\n" + "="*60)
    print("  ⚾  BASEBALL ANALYTICS SYSTEM - UNIFIED LAUNCHER")
    print("      VTU MAJOR PROJECT | COMPUTER VISION AI")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description="Baseball System Launcher")
    parser.add_argument("--mode", type=str, choices=["tracker", "game", "main", "web", "speed"], 
                        default="tracker", help="Which mode to run (default: tracker)")
    parser.add_argument("--video", type=str, default="a.mp4", help="Video source (file path or 0 for webcam)")
    parser.add_argument("--dist", type=float, default=18.44, help="Pitch distance in meters")
    parser.add_argument("--web", action="store_true", help="Enable mobile web dashboard")
    
    # If no arguments provided, show help and custom menu
    if len(sys.argv) == 1:
        print_banner()
        print("\n  [1]  Best Accuracy (YOLO Tracker + Optional Web)")
        print("  [2]  Real Game Mode (MOG2 + YOLO + Web Dashboard)")
        print("  [3]  Integrated System (Original Main)")
        print("  [4]  Web Dashboard Only (Remote Viewing)")
        print("  [5]  Speed Only Mode")
        print("\n  [Q]  Quit")
        
        choice = input("\n  Select an option (1-5): ").strip().lower()
        if choice == '1': mode, web = "final_tracker.py", True
        elif choice == '2': mode, web = "realtime_game.py", True
        elif choice == '3': mode, web = "main.py", False
        elif choice == '4': mode, web = "web_server.py", True
        elif choice == '5': mode, web = "speed_detector.py", False
        else: sys.exit()
    else:
        args = parser.parse_args()
        mode_map = {
            "tracker": "final_tracker.py",
            "game": "realtime_game.py",
            "main": "main.py",
            "web": "web_server.py",
            "speed": "speed_detector.py"
        }
        mode = mode_map[args.mode]
        web = args.web

    # Get input video from user if they didn't specify
    if len(sys.argv) == 1:
        vid = input(f"  Enter video file path or '0' for webcam [default: a.mp4]: ").strip()
        video = vid if vid else "a.mp4"
    else:
        video = args.video

    # Build the command
    cmd = ["python", mode, "--video", video]
    
    # Add distance for scripts that support it
    if mode in ["final_tracker.py", "realtime_game.py", "main.py", "speed_detector.py"]:
        dist = input(f"  Enter pitch distance (m) [default: 18.44]: ").strip() if len(sys.argv)==1 else ""
        final_dist = dist if dist else "18.44"
        cmd.extend(["--dist", final_dist])

    # Add web flag if selected
    if web and mode == "final_tracker.py":
        cmd.append("--web")

    print(f"\n[Launcher] Starting system: {mode}...")
    print(f"[Launcher] Command: {' '.join(cmd)}\n")
    
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n[Launcher] System stopped by user.")

if __name__ == "__main__":
    main()
