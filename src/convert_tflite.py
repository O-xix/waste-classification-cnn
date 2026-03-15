import os
import tensorflow as tf

# Configuration
CWD = os.getcwd()
ROOT_DIR = CWD if os.path.exists(os.path.join(CWD, "src")) else os.path.abspath(os.path.join(CWD, ".."))

KERAS_MODEL_PATH = os.path.join(ROOT_DIR, "models", "waste_classifier.keras")
TFLITE_MODEL_PATH = os.path.join(ROOT_DIR, "models", "waste_classifier.tflite")

def convert_to_tflite(keras_path=KERAS_MODEL_PATH, tflite_path=TFLITE_MODEL_PATH):
    """
    Converts a Keras model to TFLite format.
    This is Phase 5 of the project roadmap, enabling mobile deployment.
    """
    print("--- Phase 5: TFLite Conversion ---")

    if not os.path.exists(keras_path):
        print(f"Error: Keras model not found at {keras_path}. Train the model first.")
        return

    print(f"Loading model from {keras_path}...")
    model = tf.keras.models.load_model(keras_path)

    # Convert
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optional: apply optimizations for size/speed (good for mobile)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()

    # Save
    os.makedirs(os.path.dirname(tflite_path), exist_ok=True)
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    keras_size = os.path.getsize(keras_path) / 1e6
    tflite_size = os.path.getsize(tflite_path) / 1e6
    print(f"\nConversion complete!")
    print(f"  Keras model: {keras_size:.2f} MB")
    print(f"  TFLite model: {tflite_size:.2f} MB")
    print(f"  Compression ratio: {keras_size / tflite_size:.1f}x")
    print(f"  Saved to: {tflite_path}")

if __name__ == "__main__":
    convert_to_tflite()
