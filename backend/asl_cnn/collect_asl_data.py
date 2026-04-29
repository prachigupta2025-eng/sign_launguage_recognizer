import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import csv
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# The model is one directory up
MODEL_PATH = os.path.join(SCRIPT_DIR, '..', 'hand_landmarker.task')
DATASET_PATH = os.path.join(SCRIPT_DIR, 'asl_dataset.csv')

# Initialize MediaPipe
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
hand_landmarker = vision.HandLandmarker.create_from_options(options)

def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    
    # Keypoint 0 is the wrist
    base_x, base_y = 0, 0
    
    for index, landmark in enumerate(landmarks):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        
        if index == 0:
            base_x, base_y = landmark_x, landmark_y
            
        # Store relative coordinates
        landmark_point.append(landmark_x - base_x)
        landmark_point.append(landmark_y - base_y)
        
    # Normalize 1D array
    temp_landmark_list = np.array(landmark_point, dtype=float)
    max_value = np.max(np.abs(temp_landmark_list))
    
    if max_value > 0:
        temp_landmark_list /= max_value
        
    return temp_landmark_list.tolist()

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("--- ASL Data Collector ---")
    print("Commands:")
    print("Press 'q' to quit")
    print("Press 'c' to start recording a new letter (A-Z)")
    
    current_class = ""
    is_recording = False
    frames_recorded = 0
    max_frames = 150 # increased for CNN
    
    # Create file and header if it doesn't exist
    if not os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ["label"] + [f"p_{i}" for i in range(42)]
            writer.writerow(header)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        try:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        except AttributeError:
            from mediapipe.tasks.python.vision.core import image as mp_image
            mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb_frame)
            
        result = hand_landmarker.detect(mp_img)
        
        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            
            # Draw simple bounding box/text
            cv2.putText(frame, "Hand Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if is_recording:
                processed_landmarks = calc_landmark_list(frame, landmarks)
                
                # Save to CSV
                with open(DATASET_PATH, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([current_class] + processed_landmarks)
                
                frames_recorded += 1
                cv2.putText(frame, f"Recording '{current_class}': {frames_recorded}/{max_frames}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                if frames_recorded >= max_frames:
                    is_recording = False
                    print(f"\nFinished recording {max_frames} frames for '{current_class}'.")
        else:
            if is_recording:
                cv2.putText(frame, "No hand detected! Paused.", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if not is_recording:
            cv2.putText(frame, "Press 'c' to record a new letter", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('ASL Data Collector', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and not is_recording:
            # Simple terminal prompt
            current_class = input("\nEnter the letter to record (A-Z): ").strip().upper()
            if current_class and current_class.isalpha() and len(current_class) == 1:
                is_recording = True
                frames_recorded = 0
                print(f"Recording started. Please hold the sign for '{current_class}' in front of the camera...")
                # Give user 2 seconds to prepare
                time.sleep(2)
            else:
                print("Invalid input. Please enter a single letter from A to Z.")
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
