# Project Interim Report: Waste Classification CNN
**Team**: Teja Dasari  
**Project Title**: Lightweight CNN for Binary Waste Classification  
**Date**: February 27, 2026

## 1. Progress Summary
Over the course of development, I have successfully assembled the core project workflow required to transition from data to a trained model:

1.  **Data Ingestion & Consolidation**: Cloned the TrashNet repository and implemented a custom consolidation script. This script maps the six granular waste classes into a binary classification scheme: **Recyclable** (Glass, Paper, Cardboard, Plastic, Metal) and **Landfill** (Trash).
2.  **Architecture Design**: Developed a custom Sequential CNN using TensorFlow/Keras. The architecture features multiple `Conv2D` layers with $3 \times 3$ kernels, `BatchNormalization` for training stability, and `Dropout` (0.2–0.5) to prevent overfitting on the small dataset.
3.  **Cloud-Integrated Workflow**: Established a high-performance training pipeline by integrating local development in VS Code with Google Colab's T4 GPUs. I developed a self-contained notebook that recreates the local environment and source code directly on the remote machine.
4.  **Verification**: Conducted unit tests to confirm that the model architecture meets design specifications and that the data generators correctly process augmented images.

## 2. Initial Results: What was Tried
- **Baseline Workflow**: I established a functional end-to-end loop: loading the consolidated TrashNet dataset (2,390 Recyclable vs. 137 Landfill images), building the model, and firing the initial training epochs.
- **Pipeline Portability**: I tested and resolved pathing inconsistencies between Windows (local) and Linux (Colab) environments, ensuring the project is fully portable.
- **Data Augmentation**: I integrated real-time augmentation (rotation_range=20, zoom_range=0.2, horizontal_flip=True) to artificially expand the training set.

## 3. Beyond the Basics: Experiments
- **Custom Architecture**: Instead of utilizing pre-trained models (Transfer Learning), I are training a model built from scratch. This allows us to optimize the "weight footprint" of the model for future mobile deployment.
- **Dynamic Resource Management**: Implemented Keras callbacks including `ModelCheckpoint` to automatically save the "best" version of the model and `EarlyStopping` to prevent resource waste during overfitting.

## 4. Plan Going Forward

### ANN Exploration
- **Hyperparameter Tuning**: I will systematically explore the impact of learning rate schedules and different dropout rates (e.g., comparing 0.3 vs. 0.5) on final validation accuracy.
- **Architecture Efficiency**: I plan to experiment with reducing layer depth to find the optimal balance between inference speed (for mobile apps) and classification accuracy.

### Implementation Plan
- Complete GPU-accelerated training sweeps on Google Colab. Finalize hyperparameter selection (Learning Rate: 0.001, Batch Size: 32) based on validation loss stability.
- Conduct rigorous evaluation. Generate Confusion Matrices to identify "weak" classes. Test the model against a custom "unseen" test set of 20+ real-world photos.
- Model Optimization. Convert the best-performing Keras model to **TFLite** format. Document the weight footprint and inference latency.
- Finalize project documentation and prepare the final presentation/deliverables for the last class day.

### Data Analysis Plans
- **Sub-Class Analysis**: I will analyze misclassifications to see if specific materials (e.g., Plastic vs. Metal) are harder to distinguish than others. 
- **Saliency Maps (Optional)**: If time permits, I will explore saliency maps to visualize which features of an object (shape vs. texture) the CNN is using to make "Recyclable" vs "Landfill" decisions.
