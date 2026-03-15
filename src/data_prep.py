import os
import shutil
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define paths relative to the project root
# BASE_DIR is expected to be 'data/consolidated'
def get_base_dir():
    cwd = os.getcwd()
    # Try common locations
    if os.path.exists(os.path.join(cwd, "data", "consolidated")):
        return os.path.join(cwd, "data", "consolidated")
    if os.path.exists(os.path.join(cwd, "..", "data", "consolidated")):
        return os.path.abspath(os.path.join(cwd, "..", "data", "consolidated"))
    return os.path.join(cwd, "data", "consolidated")

def consolidate_trashnet(base_dir, target_dir):
    """
    Consolidates TrashNet classes into 'Recyclable' and 'Landfill'.
    """
    mapping = {
        'glass': 'Recyclable',
        'paper': 'Recyclable',
        'cardboard': 'Recyclable',
        'plastic': 'Recyclable',
        'metal': 'Recyclable',
        'trash': 'Landfill'
    }
    
    if not os.path.exists(base_dir):
        print(f"Error: Base directory {base_dir} not found.")
        return False
        
    for source_folder, target_class in mapping.items():
        source_path = os.path.join(base_dir, source_folder)
        target_path = os.path.join(target_dir, target_class)
        
        if os.path.exists(source_path):
            if not os.path.exists(target_path):
                os.makedirs(target_path)
            
            for file_name in os.listdir(source_path):
                shutil.copy(os.path.join(source_path, file_name), 
                            os.path.join(target_path, file_name))
            print(f"Consolidated {source_folder} into {target_class}")
        else:
            print(f"Warning: {source_folder} not found in {base_dir}")
            
    return True

def get_data_generators(data_dir=None, batch_size=32, target_size=(128, 128)):
    """
    Creates data generators with augmentation for training and verification.
    """
    if data_dir is None:
        data_dir = get_base_dir()

    print(f"Using data directory: {data_dir}")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.15
    )
    
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )
    
    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )
    
    return train_generator, validation_generator

if __name__ == "__main__":
    print("Data Preprocessing Module Ready.")
