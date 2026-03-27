# 🏥 AI-Powered Medical Diagnosis System

> **Detect Pneumonia & Brain Tumors from Medical Images using Deep Learning + Explainable AI**

Developed as part of the **KKR GenAI Innovations** AI Training Programme.
**Website:** [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/) &nbsp;|&nbsp;
**Contact:** +1 470-861-6312 &nbsp;|&nbsp; info@kkrgenaiinnovations.com

[![LinkedIn](https://img.shields.io/badge/LinkedIn-KKR_GenAI-blue?logo=linkedin)](https://www.linkedin.com/company/kkr-genai-innovations/about/)
[![Instagram](https://img.shields.io/badge/Instagram-kkrgenaiinnovations-pink?logo=instagram)](https://www.instagram.com/kkrgenaiinnovations/)
[![Twitter/X](https://img.shields.io/badge/Twitter-kkr__genai__-black?logo=x)](https://x.com/kkr_genai_)
[![Facebook](https://img.shields.io/badge/Facebook-kkrgenaiinnovations-1877F2?logo=facebook)](https://www.facebook.com/kkrgenaiinnovations)

---

## 📌 Project Overview

This project builds a **complete AI system** that:

| Feature | Details |
|---------|---------|
| Task | Binary image classification (NORMAL vs PNEUMONIA / Tumor vs No Tumor) |
| Architecture | ResNet50 fine-tuned with Transfer Learning |
| Explainability | Grad-CAM heatmaps highlight regions of concern |
| Dataset | NIH Chest X-Ray / Kaggle Brain MRI |
| Interface | Flask web app with drag-and-drop upload |
| Tools | PyTorch, TensorFlow, OpenCV, Flask, Python |

---

## 🎯 Learning Objectives

By completing this project, students will understand:

- ✅ How **Convolutional Neural Networks (CNNs)** work
- ✅ What **Transfer Learning** is and why it matters
- ✅ How to handle **medical image data** (preprocessing, augmentation)
- ✅ What **Explainable AI (XAI)** and **Grad-CAM** are
- ✅ How to build and deploy an **AI web application**
- ✅ How to evaluate AI models with **medical-grade metrics**

---

## 📁 Project Structure

```
ai-medical-diagnosis/
│
├── 📄 README.md                  ← You are here
├── 📄 requirements.txt           ← Python packages
├── 📄 train.py                   ← Main training script
│
├── 📂 config/
│   └── config.yaml               ← All hyperparameters
│
├── 📂 data/
│   └── download_datasets.py      ← Dataset download helper
│
├── 📂 src/                       ← Core Python modules
│   ├── data/
│   │   ├── dataset.py            ← PyTorch Dataset class
│   │   └── preprocessing.py      ← Image preprocessing
│   ├── models/
│   │   ├── custom_cnn.py         ← CNN built from scratch
│   │   └── transfer_learning.py  ← ResNet50 / EfficientNet
│   ├── explainability/
│   │   └── gradcam.py            ← Grad-CAM implementation
│   ├── training/
│   │   ├── train.py              ← Training loop
│   │   └── evaluate.py           ← Evaluation & metrics
│   └── utils/
│       ├── visualization.py      ← Plots & charts
│       └── metrics.py            ← Metric calculations
│
├── 📂 notebooks/
│   ├── 01_Setup_and_Data_Exploration.ipynb
│   ├── 02_Model_Training.ipynb
│   ├── 03_GradCAM_Visualization.ipynb
│   └── 04_Full_Pipeline_Demo.ipynb
│
├── 📂 app/                       ← Flask web application
│   ├── app.py                    ← Server
│   ├── templates/index.html      ← Web UI
│   └── static/                   ← CSS + JS
│
├── 📂 tests/
│   └── test_model.py             ← Unit tests
│
└── 📂 outputs/
    ├── models/                   ← Saved model weights
    └── visualizations/           ← Training plots
```

---

## 🚀 Step-by-Step Setup Guide for Students

### Step 1 — Prerequisites

Make sure you have these installed:
- Python 3.9 or higher: [python.org/downloads](https://www.python.org/downloads/)
- Git: [git-scm.com](https://git-scm.com/)
- 8 GB RAM minimum (16 GB recommended)
- GPU optional but recommended for faster training

Check your Python version:
```bash
python --version
# Should show Python 3.9.x or higher
```

---

### Step 2 — Clone the Repository

```bash
git clone https://github.com/kkrgenai/ai-medical-diagnosis.git
cd ai-medical-diagnosis
```

---

### Step 3 — Create a Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate

# You should see (venv) in your terminal prompt
```

---

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs PyTorch, TensorFlow, OpenCV, Flask, and all other required packages.

> **Note:** If you have a GPU, install PyTorch with CUDA support:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

---

### Step 5 — Download the Dataset

**Option A: Manual Download (Recommended for beginners)**

1. Create a free Kaggle account: [kaggle.com](https://www.kaggle.com)
2. Download the Chest X-Ray dataset:
   👉 [kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
3. Extract and place in `data/chest_xray/`

Your folder should look like:
```
data/chest_xray/
    train/
        NORMAL/       (1,341 images)
        PNEUMONIA/    (3,875 images)
    val/
        NORMAL/       (8 images)
        PNEUMONIA/    (8 images)
    test/
        NORMAL/       (234 images)
        PNEUMONIA/    (390 images)
```

**Option B: Kaggle API (Advanced)**
```bash
# Install kaggle CLI
pip install kaggle

# Download kaggle.json API key from your Kaggle account
# Save it to ~/.kaggle/kaggle.json

# Then run:
python data/download_datasets.py --dataset chest_xray
```

Verify your dataset:
```bash
python data/download_datasets.py --verify-only
```

Expected output:
```
==================================================
  DATASET VERIFICATION: chest_xray
==================================================
  train  / NORMAL      :  1341 images
  train  / PNEUMONIA   :  3875 images
  val    / NORMAL      :     8 images
  val    / PNEUMONIA   :     8 images
  test   / NORMAL      :   234 images
  test   / PNEUMONIA   :   390 images
==================================================
  Total images found: 5856

[SUCCESS] Dataset is ready for training!
```

---

### Step 6 — Train the Model

```bash
python train.py
```

**Expected training output:**
```
==================================================
   STARTING TRAINING
   Device  : cuda
   Epochs  : 20
   Patience: 5
==================================================
Epoch  1/20 | Train Loss: 0.4821 | Train Acc: 75.3% | Val Loss: 0.3912 | Val Acc: 82.1% | 45.2s
   ✅ Best model saved | Val Acc = 82.1%
Epoch  2/20 | Train Loss: 0.3214 | Train Acc: 86.7% | Val Loss: 0.2841 | Val Acc: 88.4% | 44.8s
   ✅ Best model saved | Val Acc = 88.4%
...
Epoch 12/20 | Train Loss: 0.1123 | Train Acc: 96.2% | Val Loss: 0.1654 | Val Acc: 95.1% | 44.5s
   ✅ Best model saved | Val Acc = 95.1%
Epoch 17/20 | Train Loss: 0.0987 | Train Acc: 97.1% | Val Loss: 0.1789 | Val Acc: 94.8% | 44.6s
   ⏹  Early stopping triggered at epoch 17

Training complete in 12.8 minutes
Best Validation Accuracy: 95.10%
```

---

### Step 7 — Evaluate the Model

The evaluation runs automatically after training. You'll see:

```
=======================================================
   TEST SET EVALUATION RESULTS
   KKR GenAI Innovations | Medical AI System
=======================================================
  Accuracy     : 95.19%
  Precision    : 94.87%
  Recall       : 96.15%  ← disease catch rate
  F1 Score     : 95.51%
  AUC-ROC      : 0.9712
  Sensitivity  : 96.15%  ← true positive rate
  Specificity  : 93.59%  ← true negative rate
-------------------------------------------------------
  CONFUSION MATRIX:
  Predicted →  ['NORMAL', 'PNEUMONIA']
  Actual NORMAL   : [219, 15]
  Actual PNEUMONIA: [15, 375]
=======================================================

Detailed Per-Class Report:
               precision    recall  f1-score   support

       NORMAL       0.94      0.94      0.94       234
    PNEUMONIA       0.96      0.96      0.96       390

     accuracy                           0.95       624
    macro avg       0.95      0.95      0.95       624
 weighted avg       0.95      0.95      0.95       624
```

---

### Step 8 — Run the Web Application

```bash
python app/app.py
```

Then open your browser at: **http://localhost:5000**

You'll see a web interface where you can:
1. Drag & drop any chest X-ray image
2. Click "Analyse Image"
3. See the prediction (NORMAL or PNEUMONIA) with confidence %
4. View the Grad-CAM heatmap showing which lung regions influenced the decision

---

### Step 9 — Run Unit Tests

```bash
pytest tests/ -v
```

Expected output:
```
tests/test_model.py::TestCustomCNN::test_output_shape_binary PASSED
tests/test_model.py::TestCustomCNN::test_parameter_count PASSED
tests/test_model.py::TestCustomCNN::test_no_nan_in_output PASSED
tests/test_model.py::TestTransferLearningModel::test_resnet50_output_shape PASSED
tests/test_model.py::TestGradCAM::test_heatmap_shape PASSED
tests/test_model.py::TestGradCAM::test_heatmap_value_range PASSED
tests/test_model.py::TestMetrics::test_perfect_predictions PASSED
... (all 18 tests pass)
```

---

## 📊 Sample Output Examples

### Training Curves
After training, two plots are saved to `outputs/visualizations/`:

**training_history.png**
```
Loss Curve:
  Train loss: 0.48 → 0.11 (decreasing = good!)
  Val loss:   0.39 → 0.17 (should track train loss)

Accuracy Curve:
  Train acc: 75% → 97%
  Val acc:   82% → 95%
```

**confusion_matrix.png**
```
             NORMAL   PNEUMONIA
NORMAL        219        15       ← 219 correctly identified as healthy
PNEUMONIA      15       375       ← 375 correctly identified as sick
```

### Grad-CAM Visualization
When you run the web app and upload a pneumonia X-ray:

```
========================================================
  GRAD-CAM RESULT
========================================================
  Predicted Class : PNEUMONIA
  Confidence      : 94.3%
  Interpretation  : Red areas = regions the model
                    focused on for this prediction
========================================================
```

The heatmap will show **red/orange regions** over the lung areas
that have opacity (cloudiness) indicating pneumonia.

---

## 🧠 Understanding the Architecture

### What is Transfer Learning?

```
ImageNet Training               Medical Fine-tuning
(1.2M images, 1000 classes)  →  (5,856 X-rays, 2 classes)

ResNet50 learns:                We re-use:
  - Edges & lines              ✅ All lower layers (general features)
  - Textures                   ✅ Middle layers (shapes)
  - Shapes & objects           🔄 Replace only the final layer
```

### What is Grad-CAM?

```
1. Forward pass  → Model predicts "PNEUMONIA"
2. Backward pass → Compute gradients of "PNEUMONIA" score
                   w.r.t. last conv layer feature maps
3. Weight maps   → Average gradients over spatial dimensions
4. Heatmap       → Weighted sum of feature maps → ReLU → Upsample
5. Overlay       → Blend with original image
```

---

## 🔧 Configuration

Edit `config/config.yaml` to customise:

```yaml
model:
  architecture: "resnet50"  # resnet18, resnet50, efficientnet_b0

training:
  epochs: 20
  batch_size: 32
  learning_rate: 0.0001

dataset:
  name: "chest_xray"        # chest_xray or brain_mri
  class_names: ["NORMAL", "PNEUMONIA"]
```

---

## ⚠️ Ethical Considerations

1. **Not a replacement for doctors** — This AI *assists* medical professionals
2. **Bias in training data** — Model performance may vary across demographics
3. **False negatives are dangerous** — Always verify AI predictions clinically
4. **Data privacy** — Never upload real patient data to public servers
5. **Regulatory compliance** — Medical AI requires approval (FDA, CE marking)

---

## 📚 Further Learning

- [PyTorch Documentation](https://pytorch.org/docs/)
- [Grad-CAM Paper (Selvaraju 2017)](https://arxiv.org/abs/1610.02391)
- [NIH Chest X-ray Dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)
- [Transfer Learning Guide](https://cs231n.github.io/transfer-learning/)

---

## 🤝 About KKR GenAI Innovations

**KKR GenAI Innovations** is a global IT solutions provider specialising in
Artificial Intelligence and digital transformation. We deliver AI-powered
solutions and training programmes that prepare professionals and students for
the opportunities of tomorrow.

| Contact | Details |
|---------|---------|
| Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/) |
| Email | info@kkrgenaiinnovations.com |
| WhatsApp | +1 470-861-6312 |
| LinkedIn | [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| Twitter/X | [@kkr_genai_](https://x.com/kkr_genai_) |
| Facebook | [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations) |

---

*© 2025 KKR GenAI Innovations. Built for learning, powered by AI.*
