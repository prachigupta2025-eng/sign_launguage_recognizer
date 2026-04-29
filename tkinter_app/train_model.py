import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'tkinter_dataset.csv')
MODEL_PATH = os.path.join(SCRIPT_DIR, 'tkinter_cnn_model.h5')
ENCODER_PATH = os.path.join(SCRIPT_DIR, 'tkinter_label_encoder.pkl')

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} not found.")
        return

    df = pd.read_csv(DATASET_PATH)
    classes = df['label'].unique()
    print(f"Training on {len(classes)} classes: {', '.join(classes)}")
    
    if len(classes) < 2:
        print("Need at least 2 classes to train.")
        return

    X = df.drop('label', axis=1).values
    y = df['label'].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(le, f)

    X = X.reshape((X.shape[0], X.shape[1], 1))
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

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
    model.fit(X_train, y_train, epochs=40, batch_size=32, validation_data=(X_test, y_test))

    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    model.save(MODEL_PATH)
    print(f"Saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
