import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'dataset.csv')
MODEL_PATH = os.path.join(SCRIPT_DIR, 'gesture_model.pkl')

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} not found.")
        print("Please run collect_data.py first to record some gestures.")
        return

    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    
    if len(df) == 0:
        print("Dataset is empty. Please run collect_data.py first.")
        return
        
    print(f"Dataset loaded. Total samples: {len(df)}")
    classes = df['label'].unique()
    print(f"Classes found ({len(classes)}): {', '.join(classes)}")
    
    if len(classes) < 2:
        print("Warning: You only have 1 class. You need at least 2 different gestures to train a classifier.")
        print("Please run collect_data.py again to add more gestures.")
        return

    # Prepare features and labels
    X = df.drop('label', axis=1).values
    y = df['label'].values

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples...")

    # Train Random Forest Classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n--- Training Results ---")
    print(f"Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save the model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(clf, f)
        
    print(f"\nModel saved successfully to: {MODEL_PATH}")
    print("You can now run app.py! It will automatically load this model.")

if __name__ == "__main__":
    main()
