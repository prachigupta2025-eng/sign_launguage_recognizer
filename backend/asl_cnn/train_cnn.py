import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Try to import tensorflow, fail gracefully with a helpful message
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
except ImportError:
    print("Error: TensorFlow is not installed.")
    print("Please run: pip install tensorflow")
    exit()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'asl_dataset.csv')
MODEL_PATH = os.path.join(SCRIPT_DIR, 'asl_cnn_model.h5')
ENCODER_PATH = os.path.join(SCRIPT_DIR, 'label_encoder.pkl')

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} not found.")
        print("Please run collect_asl_data.py first to record A-Z gestures.")
        return

    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    
    if len(df) == 0:
        print("Dataset is empty. Please run collect_asl_data.py first.")
        return
        
    print(f"Dataset loaded. Total samples: {len(df)}")
    classes = df['label'].unique()
    print(f"Classes found ({len(classes)}): {', '.join(classes)}")
    
    if len(classes) < 2:
        print("Warning: You only have 1 class. You need at least 2 different letters to train the CNN.")
        print("Please run collect_asl_data.py again to add more letters.")
        return

    # Prepare features and labels
    X = df.drop('label', axis=1).values
    y = df['label'].values

    # Encode labels to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save the label encoder so we know which int is which letter during live inference
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(le, f)

    # Reshape X for Conv1D: (num_samples, num_features, 1)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples...")

    # Build 1D CNN Model
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X.shape[1], 1)),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=32, kernel_size=3, activation='relu'),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(len(classes), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    # Train
    print("\nTraining CNN...")
    history = model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test))

    # Evaluate
    print("\nEvaluating Model...")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Save the model
    model.save(MODEL_PATH)
    print(f"\nModel saved successfully to: {MODEL_PATH}")
    print(f"Label Encoder saved to: {ENCODER_PATH}")
    print("You can now run live_inference.py!")

if __name__ == "__main__":
    main()
