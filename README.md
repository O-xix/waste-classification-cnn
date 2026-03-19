# Binary Waste Classification CNN — CSS 486 Final Project
**Author**: Teja Dasari
**Course**: CSS 486 — Artificial Neural Networks

---

## Project Overview

This project implements a scratch-built Convolutional Neural Network for binary waste
classification (Recyclable vs. Landfill) using the TrashNet dataset. All model code is
written in Python using only TensorFlow/Keras — no pre-built classifier toolkits.

The recommended way to reproduce training results is via the **Google Colab notebook**
(see [Option A](#option-a-google-colab-recommended) below), which matches the exact
environment used to produce the report figures. A full local workflow is also documented
(see [Option B](#option-b-local-python-environment)).

---

## Repository Structure

```
Final Project/
├── src/
│   ├── model.py          # CNN architecture definition
│   ├── data_prep.py      # Dataset consolidation & data generators
│   ├── train.py          # Training loop, callbacks, class weighting
│   ├── evaluate.py       # Evaluation, classification report, confusion matrix
│   └── convert_tflite.py # TFLite conversion for mobile deployment
├── notebooks/
│   ├── colab_run.ipynb  # Main Colab training notebook (used for report)
│   └── final_1..5.txt         # Generated output logs — created automatically when running colab_run.ipynb
├── data/
│   └── consolidated/
│       ├── Recyclable/   # 2,390 images (glass, paper, cardboard, plastic, metal)
│       └── Landfill/     # 137 images (trash)
├── models/               # Saved model outputs (generated after training)
│   ├── waste_classifier.keras
│   └── waste_classifier.tflite
├── images/
│   ├── training_history.png  # Training/validation accuracy & loss curves (from report)
│   └── confusion_matrix.png  # Confusion matrix (from report)
├── run_consolidation.py  # One-time script to consolidate TrashNet classes
├── verify_setup.py       # Quick sanity check for architecture & data pipeline
├── requirements.txt      # Python dependencies
└── Final_Report.tex      # LaTeX source for the project report
```

---

## Option A: Google Colab (Recommended)

This is the exact environment used to produce all results in the report (T4 GPU,
~155 s/epoch, 18 epochs total).

1. Upload `notebooks/colab_run.ipynb` to [Google Colab](https://colab.research.google.com).
2. Set the runtime to **GPU** (Runtime → Change runtime type → T4 GPU).
3. Run all cells in order. The notebook will:
   - Clone the TrashNet dataset from GitHub
   - Consolidate classes into `Recyclable` / `Landfill`
   - Build and train the CNN with 17.5× class weighting
   - Evaluate and generate the confusion matrix
   - Convert the trained model to TFLite format
4. After training, download `models/waste_classifier.keras` and
   `models/waste_classifier.tflite` from the Colab file browser if needed locally.

**Expected outputs matching the report:**
- Peak validation accuracy: **94.7%** (Epoch 2)
- Training stopped at: **Epoch 18** (EarlyStopping, patience=15)
- Landfill F1-score: **0.00** (majority-class collapse)
- TFLite compression: **51.5 MB → 4.3 MB (12×)**

---

## Option B: Local Python Environment

### 1. Prerequisites

- Python **3.10–3.12**
- pip
- The TrashNet dataset (included in this repository under `TrashNet/trashnet/data/dataset-resized/`)

> **GPU note**: Training locally on CPU is significantly slower (~10–20× per epoch).
> The model will still converge, but expect the full run to take several hours.
> For GPU support, a CUDA-compatible NVIDIA GPU with TensorFlow GPU drivers is required.

### 2. Install Dependencies

From the project root directory:

```bash
pip install -r requirements.txt
```

Key packages installed:

| Package | Version |
|---|---|
| tensorflow | ≥ 2.15.0 |
| numpy | ≥ 1.24.0 |
| pillow | ≥ 10.0.0 |
| matplotlib | ≥ 3.7.0 |
| scikit-learn | ≥ 1.3.0 |
| seaborn | ≥ 0.13.0 |

### 3. Prepare the Dataset

**Skip this step if `data/consolidated/` already exists and contains
`Recyclable/` and `Landfill/` subdirectories.**

The consolidation script maps the 6 TrashNet classes to 2 binary classes. Before
running it, open `run_consolidation.py` and update the two path variables at the top
to match your local paths:

```python
# run_consolidation.py  — update these two lines:
base_dir = r"<path-to-repo>\TrashNet\trashnet\data\dataset-resized"
target_dir = r"<path-to-repo>\data\consolidated"
```

Then run:

```bash
python run_consolidation.py
```

Expected output:
```
Consolidated glass into Recyclable
Consolidated paper into Recyclable
Consolidated cardboard into Recyclable
Consolidated plastic into Recyclable
Consolidated metal into Recyclable
Consolidated trash into Landfill
Recyclable: 2390 files
Landfill: 137 files
```

### 4. Verify Setup (Optional)

Confirms the model architecture and data pipeline are working before committing to
a full training run:

```bash
python verify_setup.py
```

Expected output includes the Keras model summary (4,289,217 total params) and a
confirmation that `Classes found: {'Landfill': 0, 'Recyclable': 1}`.

### 5. Train the Model

```bash
python -m src.train
```

This runs from the project root and imports `src/` as a package. Training uses:
- **Batch size**: 32
- **Max epochs**: 20 (early stopping will typically trigger around Epoch 18)
- **Class weights**: `{0 (Landfill): 17.5, 1 (Recyclable): 1.0}`
- **Optimizer**: Adam, initial LR = 0.001

The best model weights (by `val_loss`) are saved to `models/waste_classifier.keras`.
A `training_history.png` plot is also saved to `models/`.

### 6. Evaluate the Model

```bash
python -m src.evaluate
```

This loads `models/waste_classifier.keras` and evaluates on the validation set using
a **sigmoid threshold of 0.1** (matching the report). It prints the classification
report and saves `models/confusion_matrix.png`.

**Expected classification report** (reproduces Table II in the report):
```
              precision  recall  f1-score  support
    Landfill       0.00    0.00      0.00       20
  Recyclable       0.95    1.00      0.97      358
    accuracy                         0.95      378
```

### 7. Convert to TFLite

```bash
python -m src.convert_tflite
```

This loads `models/waste_classifier.keras` and exports `models/waste_classifier.tflite`
with `DEFAULT` optimizations (post-training quantization).

**Expected output**:
```
Keras model:  51.55 MB
TFLite model:  4.30 MB
Compression ratio: 12.0x
```

---

## Reproducing Report Figures

| Figure / Table | How to reproduce |
|---|---|
| Fig. 1 — Training curves | Run Step 5; plot saved to `models/training_history.png` |
| Fig. 2 — Confusion matrix | Run Step 6; plot saved to `models/confusion_matrix.png` |
| Table I — Architecture | Hard-coded in report; verified by `python verify_setup.py` |
| Table II — Classification report | Run Step 6; printed to stdout |
| Table III — TFLite compression | Run Step 7; printed to stdout |

The `images/training_history.png` and `images/confusion_matrix.png` are the
exact files used in the submitted report, copied from the Colab outputs.

---

## Notes

- All paths in `src/train.py`, `src/evaluate.py`, and `src/convert_tflite.py` are
  resolved relative to the working directory at runtime, so always run commands from
  the **project root** (not from inside `src/`).
- The `data/` and `models/` directories are excluded from git (see `.gitignore`) due
  to size. The `data/consolidated/` directory must be generated via Step 3.
- The `TrashNet/` directory is also excluded from git tracking since it contains its
  own nested git repository. It is included as a local folder in this submission zip.
