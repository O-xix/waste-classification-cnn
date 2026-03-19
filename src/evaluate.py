import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from src.data_prep import get_data_generators

# Configuration
CWD = os.getcwd()
ROOT_DIR = CWD if os.path.exists(os.path.join(CWD, "src")) else os.path.abspath(os.path.join(CWD, ".."))

DATA_DIR = os.path.join(ROOT_DIR, "data", "consolidated")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "waste_classifier.keras")

def evaluate(threshold=0.1):
    """
    Evaluates the trained model on the validation set.
    threshold: probability threshold for Recyclable (class 1).
               Lowering this makes model more sensitive to Landfill.
    """
    print("--- Starting Model Evaluation ---")
    print(f"Model Path: {MODEL_PATH}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file {MODEL_PATH} not found. Please train the model first.")
        return
    
    # 1. Load Model
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # 2. Prepare Data
    print("Preparing validation data for evaluation...")
    _, val_gen = get_data_generators(DATA_DIR, batch_size=32)
    
    # 3. Predict
    print("Generating predictions...")
    y_true = val_gen.classes
    y_pred_probs = model.predict(val_gen)
    
    # Apply threshold (probability of class 1 / Recyclable)
    y_pred = (y_pred_probs > threshold).astype(int).flatten()
    
    # 4. Metrics
    print("\n--- Classification Report ---")
    target_names = list(val_gen.class_indices.keys())
    print(classification_report(y_true, y_pred, target_names=target_names))
    
    # 5. Confusion Matrix
    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    cm_path = os.path.join(os.path.dirname(MODEL_PATH), 'confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")
    plt.show()

if __name__ == "__main__":
    evaluate()
