import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import pickle
import pyttsx3
import threading

try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not found. CNN model will not work.")

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Assumes hand_landmarker.task is copied here or exists in the parent backend dir
MODEL_TASK_PATH = os.path.join(SCRIPT_DIR, '..', 'backend', 'hand_landmarker.task')
CNN_MODEL_PATH = os.path.join(SCRIPT_DIR, 'tkinter_cnn_model.h5')
ENCODER_PATH = os.path.join(SCRIPT_DIR, 'tkinter_label_encoder.pkl')

class SignLanguageApp:
    def __init__(self, root, window_title):
        self.root = root
        self.root.title(window_title)
        self.root.geometry("1000x650")
        self.root.configure(bg="#1E1E2E")
        self.root.resizable(False, False)

        # Variables
        self.is_camera_on = False
        self.vid = None
        self.sentence = ""
        self.current_word = ""
        self.consecutive_frames = 0
        self.last_appended = ""
        self.confidence = 0

        # Load CNN Model
        self.cnn_model = None
        self.label_encoder = None
        self.load_model()

        # Initialize TTS
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.is_speaking = False

        # Initialize MediaPipe
        if os.path.exists(MODEL_TASK_PATH):
            base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
            options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
            self.hand_landmarker = vision.HandLandmarker.create_from_options(options)
        else:
            print(f"ERROR: MediaPipe task model not found at {MODEL_TASK_PATH}")
            self.hand_landmarker = None

        self.setup_ui()

    def load_model(self):
        if TF_AVAILABLE and os.path.exists(CNN_MODEL_PATH) and os.path.exists(ENCODER_PATH):
            try:
                self.cnn_model = load_model(CNN_MODEL_PATH)
                with open(ENCODER_PATH, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                print("CNN Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")

    def setup_ui(self):
        # Top Header
        header = tk.Label(self.root, text="Sign Language Recognizer", font=("Helvetica", 24, "bold"), bg="#1E1E2E", fg="#00E5FF")
        header.pack(pady=10)

        # Main Layout Frame
        main_frame = tk.Frame(self.root, bg="#1E1E2E")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Left side: Video
        self.video_panel = tk.Label(main_frame, bg="#0D1137")
        self.video_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right side: Controls and Output
        right_frame = tk.Frame(main_frame, bg="#1E1E2E", width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))

        # Output Box
        output_lbl = tk.Label(right_frame, text="Current Prediction:", font=("Helvetica", 14), bg="#1E1E2E", fg="#A6ACCD")
        output_lbl.pack(anchor="w")

        self.prediction_var = tk.StringVar(value="Waiting...")
        pred_box = tk.Label(right_frame, textvariable=self.prediction_var, font=("Helvetica", 28, "bold"), bg="#1E1E2E", fg="#00E5FF")
        pred_box.pack(pady=(0, 20))

        # Sentence Box
        sentence_lbl = tk.Label(right_frame, text="Recognized Sentence:", font=("Helvetica", 14), bg="#1E1E2E", fg="#A6ACCD")
        sentence_lbl.pack(anchor="w")

        self.sentence_box = tk.Text(right_frame, height=5, width=25, font=("Helvetica", 14), bg="#0D1137", fg="white", wrap=tk.WORD, borderwidth=0)
        self.sentence_box.pack(pady=(5, 20))

        # Buttons
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton', font=('Helvetica', 12, 'bold'), foreground='white', background='#3B4252', padding=10)
        style.map('TButton', background=[('active', '#4C566A')])

        self.btn_toggle = ttk.Button(right_frame, text="Start Camera", command=self.toggle_camera)
        self.btn_toggle.pack(fill=tk.X, pady=5)

        btn_clear = ttk.Button(right_frame, text="Clear Sentence", command=self.clear_sentence)
        btn_clear.pack(fill=tk.X, pady=5)

        btn_speak = ttk.Button(right_frame, text="Speak Text", command=self.speak_text)
        btn_speak.pack(fill=tk.X, pady=5)

        btn_space = ttk.Button(right_frame, text="Add Space", command=self.add_space)
        btn_space.pack(fill=tk.X, pady=5)

    def calc_landmark_list(self, image_width, image_height, landmarks):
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

    def process_frame(self, frame):
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if self.hand_landmarker is None:
            cv2.putText(frame, "MediaPipe Model Missing", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return frame

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.hand_landmarker.detect(mp_img)

        pred_text = ""
        conf = 0

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            
            # Draw simple landmarks
            for lm in landmarks:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 4, (255, 170, 0), -1)

            # Inference
            if self.cnn_model and self.label_encoder:
                processed_landmarks = self.calc_landmark_list(w, h, landmarks)
                input_data = np.array(processed_landmarks).reshape(1, 42, 1)
                
                predictions = self.cnn_model.predict(input_data, verbose=0)
                class_idx = np.argmax(predictions[0])
                conf = float(predictions[0][class_idx]) * 100
                
                if conf > 60:
                    pred_text = self.label_encoder.inverse_transform([class_idx])[0]
                else:
                    pred_text = "Uncertain"
            else:
                # --- Basic Heuristic Fallback ---
                fingers_up = 0
                thumb_tip, thumb_ip = landmarks[4], landmarks[3]
                wrist, middle_mcp = landmarks[0], landmarks[9]
                
                if wrist.x < middle_mcp.x:  
                    if thumb_tip.x < thumb_ip.x: fingers_up += 1
                else:  
                    if thumb_tip.x > thumb_ip.x: fingers_up += 1
                    
                for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
                    if landmarks[tip].y < landmarks[pip].y:
                        fingers_up += 1

                gestures = {0: "A (Fist)", 1: "One", 2: "Victory / V", 3: "Three", 4: "Four", 5: "Hello"}
                pred_text = gestures.get(fingers_up, "Unknown")
                conf = 85 if pred_text != "Unknown" else 0

        # Update logic
        if pred_text and pred_text not in ["Uncertain", "Model Missing"]:
            if pred_text == self.current_word:
                self.consecutive_frames += 1
                if self.consecutive_frames > 15 and self.last_appended != pred_text:
                    self.append_to_sentence(pred_text)
                    self.last_appended = pred_text
            else:
                self.current_word = pred_text
                self.consecutive_frames = 1
        else:
            self.consecutive_frames = 0
            if not result.hand_landmarks:
                self.last_appended = "" # Reset when hand is lowered

        display_text = f"{pred_text} ({int(conf)}%)" if pred_text else "No Hand Detected"
        self.prediction_var.set(display_text)

        return frame

    def toggle_camera(self):
        if not self.is_camera_on:
            self.vid = cv2.VideoCapture(0)
            self.vid.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.vid.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.is_camera_on = True
            self.btn_toggle.config(text="Stop Camera")
            self.update_video()
        else:
            self.is_camera_on = False
            self.btn_toggle.config(text="Start Camera")
            if self.vid:
                self.vid.release()
            self.video_panel.configure(image='')
            self.prediction_var.set("Stopped")

    def update_video(self):
        if self.is_camera_on and self.vid.isOpened():
            ret, frame = self.vid.read()
            if ret:
                frame = cv2.flip(frame, 1)
                frame = self.process_frame(frame)
                
                # Convert to PIL Image for Tkinter
                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.video_panel.imgtk = imgtk
                self.video_panel.configure(image=imgtk)
                
            self.root.after(15, self.update_video)

    def append_to_sentence(self, text):
        # If it's a single letter, don't add space. If it's a word, add space.
        current = self.sentence_box.get("1.0", tk.END).strip()
        if len(text) > 1: # It's a word like "Hello"
            new_text = f" {text} " if current else f"{text} "
        else: # It's a letter
            new_text = text

        self.sentence_box.insert(tk.END, new_text)

    def add_space(self):
        self.sentence_box.insert(tk.END, " ")

    def clear_sentence(self):
        self.sentence_box.delete("1.0", tk.END)
        self.last_appended = ""

    def speak_text(self):
        if self.is_speaking:
            return
            
        text = self.sentence_box.get("1.0", tk.END).strip()
        if text:
            self.is_speaking = True
            def _speak():
                self.engine.say(text)
                self.engine.runAndWait()
                self.is_speaking = False
            threading.Thread(target=_speak, daemon=True).start()

    def on_closing(self):
        self.is_camera_on = False
        if self.vid:
            self.vid.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = SignLanguageApp(root, "Tkinter Sign Language App")
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
