import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import pickle

try:
    from tensorflow.keras.models import load_model
except ImportError:
    print("Error: TensorFlow is not installed. Please run: pip install tensorflow")
    exit()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_TASK_PATH = os.path.join(SCRIPT_DIR, '..', 'hand_landmarker.task')
CNN_MODEL_PATH = os.path.join(SCRIPT_DIR, 'asl_cnn_model.h5')
ENCODER_PATH = os.path.join(SCRIPT_DIR, 'label_encoder.pkl')

# Initialize MediaPipe
base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
hand_landmarker = vision.HandLandmarker.create_from_options(options)

def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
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
    if not os.path.exists(CNN_MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        print("Model or Label Encoder not found!")
        print("Please run train_cnn.py first to generate the model.")
        return

    # Load Model and Encoder
    print("Loading CNN Model...")
    model = load_model(CNN_MODEL_PATH)
    with open(ENCODER_PATH, 'rb') as f:
        le = pickle.load(f)
    print("Model loaded successfully!")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n--- ASL Live Inference ---")
    print("Press 'q' to quit.")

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
            
            # Process landmarks
            processed_landmarks = calc_landmark_list(frame, landmarks)
            
            # Reshape for CNN: (1 sample, 42 features, 1 channel)
            input_data = np.array(processed_landmarks).reshape(1, 42, 1)
            
            # Predict
            predictions = model.predict(input_data, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]
            
            # Only show if confidence is reasonably high
            if confidence > 0.6:
                predicted_letter = le.inverse_transform([class_idx])[0]
                text = f"Letter: {predicted_letter} ({confidence*100:.1f}%)"
                cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            else:
                cv2.putText(frame, "Uncertain", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)

            # Draw minimal hand landmarks for visual feedback
            for lm in landmarks:
                x = int(lm.x * frame.shape[1])
                y = int(lm.y * frame.shape[0])
                cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)

        cv2.imshow('ASL CNN Live Inference', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
