import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import csv
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_TASK_PATH = os.path.join(SCRIPT_DIR, '..', 'backend', 'hand_landmarker.task')
DATASET_PATH = os.path.join(SCRIPT_DIR, 'tkinter_dataset.csv')

def calc_landmark_list(image_width, image_height, landmarks):
    landmark_point = []
    base_x, base_y = 0, 0
    for index, landmark in enumerate(landmarks):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        if index == 0:
            base_x, base_y = landmark_x, landmark_y
        landmark_point.append(landmark_x - base_x)
        landmark_point.append(landmark_y - base_y)
    temp_landmark_list = np.array(landmark_point, dtype=float)
    max_value = np.max(np.abs(temp_landmark_list))
    if max_value > 0:
        temp_landmark_list /= max_value
    return temp_landmark_list.tolist()

def main():
    if not os.path.exists(MODEL_TASK_PATH):
        print(f"Error: MediaPipe task file not found at {MODEL_TASK_PATH}")
        return

    base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    hand_landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    
    print("--- Tkinter App Data Collector ---")
    print("Commands: Press 'q' to quit, 'c' to record a new class.")
    
    current_class = ""
    is_recording = False
    frames_recorded = 0
    max_frames = 150
    
    if not os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ["label"] + [f"p_{i}" for i in range(42)]
            writer.writerow(header)

    while True:
        ret, frame = cap.read()
        if not ret: break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = hand_landmarker.detect(mp_img)
        
        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            for lm in landmarks:
                cv2.circle(frame, (int(lm.x*frame.shape[1]), int(lm.y*frame.shape[0])), 3, (255, 0, 0), -1)
            
            if is_recording:
                processed_landmarks = calc_landmark_list(frame.shape[1], frame.shape[0], landmarks)
                with open(DATASET_PATH, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([current_class] + processed_landmarks)
                
                frames_recorded += 1
                cv2.putText(frame, f"Recording '{current_class}': {frames_recorded}/{max_frames}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                if frames_recorded >= max_frames:
                    is_recording = False
                    print(f"Finished recording {current_class}.")
        
        cv2.imshow('Tkinter Data Collector', frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c') and not is_recording:
            current_class = input("\nEnter letter (A-Z) or word (Hello, Yes, No, Thank You): ").strip()
            if current_class:
                is_recording = True
                frames_recorded = 0
                print(f"Recording starts in 2 seconds...")
                time.sleep(2)
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
