import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(input_shape=(128, 128, 3)):
    """
    Builds a custom Sequential CNN for binary waste classification.
    
    Architecture based on project proposal:
    - Input: 128x128 RGB images
    - Multiple Conv2D layers (3x3 kernels)
    - BatchNormalization and Dropout (0.2-0.5)
    - ReLU activation for hidden layers
    - Sigmoid activation for binary classification
    """
    model = models.Sequential([
        # Input Layer
        layers.Input(shape=input_shape),
        
        # Feature Extraction Layer 1
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Feature Extraction Layer 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Feature Extraction Layer 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        # Output Layer (Binary)
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    waste_model = build_model()
    waste_model.summary()
    print("\nModel built and compiled successfully.")
