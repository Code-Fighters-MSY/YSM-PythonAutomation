import cv2
import numpy as np
import math
import time
import threading
import queue
from tracking_module import HandDetector, FaceDetector, MotionDetector
from material_control import Material
from agent import ChatAgent

import os

def save_snapshot(img):
    filename = f"snapshot_{int(time.time())}.jpg"
    cv2.imwrite(filename, img)
    print(f"\r[SYSTEM] Snapshot saved: {filename}")

def main():
    # Setup Camera
    cap = cv2.VideoCapture(0)
    w_cam, h_cam = 1280, 720
    cap.set(3, w_cam)
    cap.set(4, h_cam)

    # Threaded input for terminal chat
    input_queue = queue.Queue()
    def get_input():
        while True:
            text = input("\n[CHAT] >>> ")
            input_queue.put(text)
    
    input_thread = threading.Thread(target=get_input, daemon=True)
    input_thread.start()

    # Initialize Detectors
    hand_detector = HandDetector(detection_con=0.4, max_hands=1)
    face_detector = FaceDetector(detection_con=0.4, max_faces=5)
    motion_detector = MotionDetector(threshold=20)

    # Initialize Material
    material = Material(pos=(w_cam//2, h_cam//2), size=(200, 200), color=(150, 50, 255))

    # Initialize AI Agent (Ask for API key if not in Env)
    env_key = os.environ.get("GEMINI_API_KEY")
    if not env_key:
        print("\n[AI SETUP] No Gemini API Key found in environment variables.")
        env_key = input("[AI SETUP] Please enter your Gemini API Key (or press Enter to skip): ").strip()
        if not env_key:
            env_key = None
            print("[AI SETUP] Running in OFFLINE mode.")
        else:
            print("[AI SETUP] API Key set for this session.")
    
    agent = ChatAgent(api_key=env_key)
    show_window = False
    last_status_time = 0
    last_face_count = -1
    last_motion_level = 0
    idle_start_time = time.time()
    last_motion_active = False

    print("\n" + "="*50)
    print("   AI TRACKING AGENT - TERMINAL INTERFACE")
    print("="*50)
    print("Commands:")
    print(" - snap / picture  : Take a snapshot")
    print(" - status          : Check tracking status")
    print(" - show image      : Toggle visual window")
    print(" - hide image      : Close visual window")
    print(" - q               : Quit")
    print("-" * 50)
    print("Type your message below to chat with the agent!")
    print("="*50 + "\n")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to grab frame")
            break
        
        # Flip image for a mirror effect
        img = cv2.flip(img, 1)
        timestamp = int(time.time() * 1000)

        # 1. Motion Detection
        hotspots, img = motion_detector.detect(img)

        # 2. Hand Tracking
        img = hand_detector.find_hands(img, timestamp, draw=True)
        lm_list = hand_detector.find_position(img)

        # 3. Face Tracking
        img = face_detector.find_faces(img, timestamp, draw=True)
        tilts = face_detector.get_tilts()

        # Control Logic
        if len(lm_list) != 0:
            # Hand Position & Scale
            x_idx, y_idx = lm_list[8][1], lm_list[8][2]
            x_thumb, y_thumb = lm_list[4][1], lm_list[4][2]
            
            dist = math.hypot(x_idx - x_thumb, y_idx - y_thumb)
            new_size = np.interp(dist, [30, 250], [100, 500])
            
            # Hand Rotation
            x_wrist, y_wrist = lm_list[0][1], lm_list[0][2]
            x_mid, y_mid = lm_list[12][1], lm_list[12][2]
            hand_rotation = math.degrees(math.atan2(y_mid - y_wrist, x_mid - x_wrist)) + 90
            
            # Update Material with multiple tilts and hotspots
            material.update(pos=(x_idx, y_idx), size=(new_size, new_size), 
                           rotation=hand_rotation, tilts=tilts, hotspots=hotspots)

            # Visual cues for hand scaling
            cv2.line(img, (x_thumb, y_thumb), (x_idx, y_idx), (255, 100, 0), 2)

        # Draw Material
        img = material.draw(img)

        # UI Info
        cv2.putText(img, f"Motions: {len(hotspots)} | Faces: {len(tilts)}", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if tilts:
            cv2.putText(img, f"Avg Tilt: {int(sum(tilts)/len(tilts))} deg", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        # --- Terminal Interface & Status Reporting ---
        current_time = time.time()
        motion_active = len(hotspots) > 0
        
        # Idle Snapshot Logic: Trigger if no motion for 5s while someone is in view
        if motion_active != last_motion_active:
            idle_start_time = current_time # Reset on motion state change
            last_motion_active = motion_active
        
        if not motion_active and (len(tilts) > 0 or len(lm_list) > 0):
            if current_time - idle_start_time > 5.0:
                print("\r[SYSTEM] 5s Idle detected. Auto-snapshot...")
                save_snapshot(img)
                idle_start_time = current_time # Reset after snapshot
        
        # No automatic status printing to keep the terminal stable for input.
        # User can type 'status' to get current info.

        # Handle Terminal Input
        if not input_queue.empty():
            msg = input_queue.get().strip().lower()
            if msg == "show image":
                show_window = True
                print("[SYSTEM] Showing image window...")
            elif msg == "hide image":
                show_window = False
                cv2.destroyAllWindows()
                print("[SYSTEM] Hiding image window. Processing in background...")
            elif msg in ["take picture", "snap", "snapshot", "picture"]:
                save_snapshot(img)
            elif "take a picture" in msg or "snap" in msg:
                save_snapshot(img)
            elif msg == "status":
                print(f"\n[STATUS] Faces: {len(tilts)} | Motion: {'Active' if motion_active else 'Quiet'}")
            elif msg == "q":
                break
            elif msg:
                # Chat with Agent
                context = {
                    "faces": len(tilts),
                    "hands": 1 if len(lm_list) > 0 else 0,
                    "hotspots": hotspots if hotspots else []
                }
                # Use image for 'describe' command
                use_img = img if "describe" in msg else None
                agent_response, cmd = agent.get_response(msg, context, image=use_img)
                print(f"Agent: {agent_response}")
                if cmd:
                    material.apply_command(cmd)
                    if cmd.get("snap"):
                        save_snapshot(img)

        if show_window:
            # Draw Material and show
            img = material.draw(img)
            cv2.imshow("AI Assistant View", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            # Just wait a bit to prevent 100% CPU usage if no window
            time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
