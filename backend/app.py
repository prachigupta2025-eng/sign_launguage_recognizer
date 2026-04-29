import asyncio
import websockets
import cv2
import base64
import json
import os
import numpy as np
import pickle
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
import mediapipe as mp

# Try to import TensorFlow for the CNN model
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow is not installed. CNN model will not work.")

# Get path relative to this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'hand_landmarker.task')

# Path to our new ASL CNN model
CNN_MODEL_PATH = os.path.join(SCRIPT_DIR, 'asl_cnn', 'asl_cnn_model.h5')
ENCODER_PATH = os.path.join(SCRIPT_DIR, 'asl_cnn', 'label_encoder.pkl')

cnn_model = None
label_encoder = None

if TF_AVAILABLE and os.path.exists(CNN_MODEL_PATH) and os.path.exists(ENCODER_PATH):
    try:
        cnn_model = load_model(CNN_MODEL_PATH)
        with open(ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        print(f"Successfully loaded ASL CNN model from {CNN_MODEL_PATH}")
    except Exception as e:
        print(f"Error loading CNN model: {e}")
else:
    print("ASL CNN model not found. Please train it first using the scripts in backend/asl_cnn/.")
    print("Will fall back to basic heuristics.")

# Initialize MediaPipe Hands
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = HandLandmarkerOptions(base_options=base_options, num_hands=2)
hand_landmarker = HandLandmarker.create_from_options(options)

# Hand connections for drawing
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),      # Thumb
    (0,5),(5,6),(6,7),(7,8),      # Index
    (0,9),(9,10),(10,11),(11,12), # Middle  
    (0,13),(13,14),(14,15),(15,16), # Ring
    (0,17),(17,18),(18,19),(19,20), # Pinky
    (5,9),(9,13),(13,17),          # Palm
]


def draw_hand_landmarks(frame, hand_landmarks_list):
    """Draw hand landmarks and connections on frame."""
    h, w, _ = frame.shape
    
    for landmarks in hand_landmarks_list:
        # Draw connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            start = landmarks[start_idx]
            end = landmarks[end_idx]
            x1, y1 = int(start.x * w), int(start.y * h)
            x2, y2 = int(end.x * w), int(end.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 170), 2, cv2.LINE_AA)

        # Draw landmarks
        for i, lm in enumerate(landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            # Fingertips get bigger circles
            if i in [4, 8, 12, 16, 20]:
                cv2.circle(frame, (cx, cy), 7, (0, 230, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 9, (0, 180, 200), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (cx, cy), 4, (170, 0, 255), -1, cv2.LINE_AA)

    return frame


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

def get_gesture(hand_landmarks, frame=None):
    """Determine gesture from hand landmarks using CNN."""
    if not hand_landmarks:
        return "Unknown", 0

    if cnn_model is not None and label_encoder is not None and frame is not None:
        h, w, _ = frame.shape
        processed_landmarks = calc_landmark_list(w, h, hand_landmarks)
        
        # Reshape for Conv1D: (1 sample, 42 features, 1 channel)
        input_data = np.array(processed_landmarks).reshape(1, 42, 1)
        
        # Predict
        predictions = cnn_model.predict(input_data, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx]) * 100
        
        # Decode label
        prediction = label_encoder.inverse_transform([class_idx])[0]
        
        # If confidence is too low, return Unknown
        if confidence < 60:
            return "Unknown", int(confidence)
            
        return prediction, int(confidence)

    # --- Fallback to basic heuristics if no CNN model ---
    fingers_up = 0
    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]
    thumb_mcp = hand_landmarks[2]
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]
    
    if wrist.x < middle_mcp.x:  # Right hand (mirrored)
        if thumb_tip.x < thumb_ip.x:
            fingers_up += 1
    else:  # Left hand (mirrored)
        if thumb_tip.x > thumb_ip.x:
            fingers_up += 1
        
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    
    for tip_idx, pip_idx in zip(finger_tips, finger_pips):
        if hand_landmarks[tip_idx].y < hand_landmarks[pip_idx].y:
            fingers_up += 1

    gestures = {0: "Fist", 1: "One", 2: "Victory", 3: "Three", 4: "Four", 5: "Open Palm"}
    prediction = gestures.get(fingers_up, "Model Missing")
    confidence = 85 if prediction != "Unknown" else 0
    
    return prediction, confidence


async def video_stream(websocket):
    print("Client connected")
    
    try:
        async for message in websocket:
            # Handle binary frame (JPEG) from client
            if isinstance(message, bytes):
                nparr = np.frombuffer(message, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue

                # Process with hand landmarker
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                except AttributeError:
                    from mediapipe.tasks.python.vision.core import image as mp_image
                    mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb_frame)
                
                result = hand_landmarker.detect(mp_img)

                prediction = ""
                confidence = 0

                if result.hand_landmarks:
                    prediction, confidence = get_gesture(result.hand_landmarks[0], frame)

                # Send prediction back to client
                payload = {
                    "prediction": prediction,
                    "confidence": confidence
                }
                await websocket.send(json.dumps(payload))
            
    except (websockets.exceptions.ConnectionClosed, websockets.ConnectionClosed):
        print("Client disconnected")
    except Exception as e:
        print(f"Error in video stream: {e}")
    finally:
        print("Connection closed")


async def main():
    print("Starting WebSocket Server on ws://0.0.0.0:8765 ...")
    server = await websockets.serve(video_stream, "0.0.0.0", 8765)
    print("WebSocket Server started. Use your computer's IP address to connect from your phone.")
    await asyncio.Future()  # run forever


if __name__ == "__main__":
    asyncio.run(main())
