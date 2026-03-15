import os
from src.model import build_model
from src.data_prep import get_data_generators

# Define paths
data_dir = r"c:\Users\tejas\VSCodeProjects\CSS486\Final Project\data\consolidated"

def verify():
    print("--- Verifying Model Architecture ---")
    model = build_model()
    model.summary()
    
    print("\n--- Verifying Data Generators ---")
    if not os.path.exists(data_dir):
        print(f"Error: Data directory {data_dir} not found.")
        return
        
    train_gen, val_gen = get_data_generators(data_dir)
    
    # Check classes
    print(f"Classes found: {train_gen.class_indices}")
    
    # Get a batch
    images, labels = next(train_gen)
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"First 5 labels: {labels[:5]}")
    
    print("\nVerification Complete.")

if __name__ == "__main__":
    verify()
