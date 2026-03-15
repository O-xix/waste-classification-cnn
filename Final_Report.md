# Final Project Report: Waste Classification CNN
**Author**: Teja Dasari  
**Course**: CSS 486  
**Date**: March 14, 2026

---

## Abstract
This project implements a lightweight custom Convolutional Neural Network (CNN) for binary waste classification, distinguishing between **Recyclable** (glass, paper, cardboard, plastic, metal) and **Landfill** (trash) items. The model was trained on the TrashNet dataset using Google Colab's T4 GPU, achieving **94.7% validation accuracy**. The model was subsequently converted to TFLite format for potential mobile deployment, achieving a **12x compression** ratio.

---

## 1. Introduction
Waste misclassification is a significant driver of contamination in recycling streams. An automated, real-time image classifier embedded in a mobile application could help non-expert users instantly determine whether an item is recyclable or not. This project explores whether a lightweight scratch-built CNN can achieve high accuracy for this binary task, without relying on Transfer Learning.

---

## 2. Dataset & Preprocessing
**Dataset**: [TrashNet](https://github.com/garythung/trashnet) — 2,527 images across 6 classes.  
**Consolidation**: Classes mapped to binary labels:
- **Recyclable**: Glass (501), Paper (594), Cardboard (403), Plastic (482), Metal (410) → **2,390 images**
- **Landfill**: Trash (137) → **137 images**

> [!WARNING]
> The dataset is **severely imbalanced** at a **17:1 ratio** (Recyclable:Landfill). This significantly impacts the model's ability to learn the minority class.

**Augmentation**: Real-time augmentation to expand the effective training set:
- Horizontal flips
- Rotation (±20°)
- Zoom (±20%)
- Pixel rescaling (1/255)

**Split**: 85% training / 15% validation (using `ImageDataGenerator`'s `validation_split`).

| Split | Images |
|---|---|
| Training | 2,149 |
| Validation | 378 |

---

## 3. Model Architecture
A custom Sequential CNN, trained from scratch, designed for small binary classification tasks.

| Layer | Output Shape | Parameters |
|---|---|---|
| Input | (128, 128, 3) | 0 |
| Conv2D (32) + BN + ReLU + Pool | (64, 64, 32) | 1,024 (Dropout 0.2) |
| Conv2D (64) + BN + ReLU + Pool | (32, 32, 64) | 18,752 (Dropout 0.3) |
| Conv2D (128) + BN + ReLU + Pool | (16, 16, 128) | 74,368 (Dropout 0.4) |
| Flatten | (32768,) | 0 |
| Dense (128) + BN + ReLU | (128,) | 4,194,944 (Dropout 0.5) |
| Dense (1) + Sigmoid | (1,) | 129 |

- **Total Parameters**: 4,289,217 (16.36 MB)
- **Optimizer**: Adam (LR=0.001)
- **Loss**: Binary Cross-Entropy

---

## 4. Training
- **Platform**: Google Colab (T4 GPU via VS Code Extension)
- **Max Epochs**: 20
- **Callbacks**: `ModelCheckpoint` (save best), `EarlyStopping` (patience=5), `ReduceLROnPlateau` (patience=3)

**Training Results**:

| Epoch | Train Acc | Val Acc | Val Loss | LR |
|---|---|---|---|---|
| 1 | 79.8% | **94.7%** | **0.2115** ✓ | 0.001 |
| 2 | 94.3% | 94.7% | 0.2261 | 0.001 |
| 3 | 95.1% | 94.7% | 0.2359 | 0.001 |
| 4 | 95.1% | 94.7% | 0.2479 | 0.001 ↓ 0.0002 |
| 5 | 95.2% | 93.6% | 0.2736 | 0.0002 |
| 6 | 95.2% | 92.3% | 0.3024 | 0.0002 |

**Early stopping triggered at Epoch 6. Best model restored from Epoch 1.**

Training History:

![Training Accuracy and Loss Curves](file:///c:/Users/tejas/VSCodeProjects/CSS486/Final%20Project/training_history.png)

---

## 5. Evaluation Results

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Landfill** | 0.00 | 0.00 | 0.00 | 20 |
| **Recyclable** | 0.95 | 1.00 | 0.97 | 358 |
| **Accuracy** | | | **0.95** | **378** |
| Macro Avg | 0.47 | 0.50 | 0.49 | 378 |
| Weighted Avg | 0.90 | 0.95 | 0.92 | 378 |

### Confusion Matrix

![Confusion Matrix](file:///c:/Users/tejas/VSCodeProjects/CSS486/Final%20Project/confusion_matrix.png)

> [!IMPORTANT]
> The model achieved **95% overall accuracy**, but this is misleading due to class imbalance. The model learned to predict **everything as Recyclable**, completely failing to identify Landfill items (F1 = 0.00). This is a critical finding that must be addressed.

---

## 6. TFLite Conversion
The trained Keras model was quantized and converted to TFLite format for mobile deployment readiness.

| Format | Size | Compression |
|---|---|---|
| Keras (.keras) | 51.55 MB | — |
| TFLite (.tflite) | 4.30 MB | **12.0x smaller** |

---

## 7. Discussion & Future Work

### Key Finding: Class Imbalance
The most critical takeaway is that with a 17:1 imbalance ratio, the model collapsed to always predict "Recyclable." **95% accuracy sounds good, but it is the same accuracy you would get by blindly classifying everything as Recyclable.**

### Proposed Fixes (Future Work)
1. **Class Weighting**: Apply `class_weight={'Landfill': 17, 'Recyclable': 1}` in the Keras `fit()` call to penalize Landfill misclassifications more heavily.
2. **Oversampling**: Use SMOTE or simple image duplication/augmentation to increase the Landfill class to at minimum 500+ images.
3. **Alternative Metrics**: Retrain using F1-score or AUC as the optimization metric instead of binary cross-entropy loss.
4. **Threshold Tuning**: Lower the sigmoid threshold from the default 0.5 to something like 0.1 to bias the model toward predicting Landfill more often.
5. **Dataset Expansion**: Collect or source more real-world Landfill images.

### ANN Exploration
- **Explored**: Custom architecture without Transfer Learning, dropout regularization, batch normalization.
- **Target**: A future iteration should explore `class_weight` and threshold tuning, which are the quickest wins.

---

## 8. Conclusion
This project completed a full CNN training pipeline from data engineering to mobile export. The model was successfully trained and converted to TFLite (12x smaller). However, the evaluation revealed a critical class imbalance problem: the model achieves 95% overall accuracy by always predicting "Recyclable," with an F1-score of 0.00 for the minority Landfill class. Addressing this imbalance is the most important next step before this classifier is production-ready.

---

## References
- Thung, G. & Yang, M. (2016). *Classification of Trash for Recyclability Status*. Stanford CS229 Project Report.
- TrashNet Dataset: https://github.com/garythung/trashnet
- TensorFlow TFLite Converter: https://www.tensorflow.org/lite/convert
