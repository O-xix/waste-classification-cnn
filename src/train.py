import os
import matplotlib.pyplot as plt
import tensorflow as tf
from src.model import build_model
from src.data_prep import get_data_generators

# Configuration using relative paths
CWD = os.getcwd()
# Detect if running from root or src/
ROOT_DIR = CWD if os.path.exists(os.path.join(CWD, "src")) else os.path.abspath(os.path.join(CWD, ".."))

DATA_DIR = os.path.join(ROOT_DIR, "data", "consolidated")
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "models", "waste_classifier.keras")

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

def train():
    """
    Executes Phase 3: Model Training.
    """
    print(f"--- Starting Phase 3: Model Training ---")
    print(f"Project Root: {ROOT_DIR}")
    
    # 1. Prepare Data
    print("Preparing data generators...")
    train_gen, val_gen = get_data_generators(DATA_DIR, batch_size=BATCH_SIZE)
    
    # 2. Build Model
    print("Building model...")
    model = build_model()
    
    # Ensure models directory exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    # 3. Define Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH,
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=False,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # 4. Train Model
    print(f"Beginning training for {EPOCHS} epochs...")
    
    # Calculate class weights for imbalance
    # Landfill is minority (~137), Recyclable is majority (~2390)
    # Approx ratio 1:17.5
    class_weight = {0: 17.5, 1: 1.0} # 0=Landfill, 1=Recyclable
    print(f"Applying class weights: {class_weight}")

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weight
    )
    
    # 5. Save and Plot History
    print("Training complete.")
    plot_history(history)
    return history

def plot_history(history):
    """
    Plots accuracy and loss curves.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend(loc='lower right')
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend(loc='upper right')
    
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), 'training_history.png')
    plt.savefig(plot_path)
    print(f"Training history plot saved to {plot_path}")
    plt.show()

if __name__ == "__main__":
    train()
