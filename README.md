# Deep Learning Based Ovarian Cancer Image Classification
### A Comparative Study of CNN Architectures

**Author:** Mokshi Patel

---

## Overview

This project presents a comprehensive comparative evaluation of five deep learning architectures for automated classification of five ovarian cancer subtypes from histopathological images. The study benchmarks Custom CNN, VGG16, MobileNetV2, InceptionV3, and DenseNet121 across multiple optimizers and learning rates using a standardized training pipeline.

Ovarian cancer is among the most lethal gynecological malignancies, and accurate subtype classification is critical for personalized treatment planning. This project aims to assist pathologists with fast, objective, and reproducible AI-based diagnosis.

---

## Cancer Subtypes Classified

| Abbreviation | Subtype |
|---|---|
| CC | Clear Cell Carcinoma |
| LGSC | Low-Grade Serous Carcinoma |
| MC | Mucinous Carcinoma |
| HGSC | High-Grade Serous Carcinoma |
| EC | Endometrioid Carcinoma |

---

## Project Structure

```
ovarian-cancer-classification/
|
|-- CNN_model_with_optimizer.ipynb               # Custom CNN with Adam, Adagrad, RMSprop comparison
|-- MobileNetv2__InceptionV3__DenseNet121.ipynb  # Transfer learning models
|-- README.md
```

---

## Dataset

- **Source:** [Ovarian Cancer Classification Dataset - Kaggle (Sunil Thite)](https://www.kaggle.com/)
- **Total Images:** 17,446
  - Training: 15,026 images
  - Testing: 2,420 images
- **Classes:** 5 (CC, LGSC, MC, HGSC, EC)
- **Format:** Class-specific directories (compatible with Keras `flow_from_directory`)

Note: The dataset is not included in this repository. Download it from Kaggle and update the directory paths in the notebooks accordingly.

---

## Models Implemented

### 1. Custom CNN (from scratch)
- 4x Conv2D, BatchNormalization, MaxPooling2D
- Flatten, Dense(256, ReLU, L2=0.001), Dropout(0.5), Dense(5, Softmax)

### 2. VGG16 (Transfer Learning)
- Base frozen on ImageNet weights
- Custom head: GlobalAvgPool, BatchNorm, Dense(128), Dropout(0.6), Dense(5, Softmax)

### 3. MobileNetV2 (Transfer Learning)
- Last 50 layers unfrozen for fine-tuning
- Lightweight model ideal for resource-constrained settings

### 4. InceptionV3 (Transfer Learning)
- Multi-scale feature extraction via inception modules
- GlobalAvgPool, BatchNorm, Dropout(0.5), Dense(5, Softmax, L2=0.01)

### 5. DenseNet121 (Transfer Learning)
- Densely connected architecture addressing vanishing gradients
- Final dense block unfrozen for fine-tuning

---

## Training Configuration

| Parameter | Value |
|---|---|
| Input Shape | 224 x 224 x 3 |
| Batch Size | 32 |
| Max Epochs | 100 |
| Optimizers | Adam, Adagrad, RMSprop |
| Learning Rates | 0.01, 0.001 |
| Loss Function | Categorical Cross-Entropy with label smoothing (0.1) |
| Regularization | Dropout, Batch Normalization, L2 |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |

### Data Augmentation
- Random rotations
- Horizontal and vertical flips
- Width and height shifts
- Zoom and shear transformations
- Real-time augmentation via Keras ImageDataGenerator

---

## Results Summary

| Model | Best Test Accuracy |
|---|---|
| InceptionV3 | 83% |
| Custom CNN | 83% |
| MobileNetV2 | 72% |
| VGG16 | 72% |
| DenseNet121 | 70% |

Evaluation metrics include: Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

---

## Getting Started

### Prerequisites

```bash
pip install tensorflow keras numpy pandas matplotlib seaborn scikit-learn pillow
```

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/ovarian-cancer-classification.git
   cd ovarian-cancer-classification
   ```

2. Download the dataset from Kaggle and organize it as:
   ```
   Data/
   |-- Train_Img/
   |   |-- CC/
   |   |-- EC/
   |   |-- HGSC/
   |   |-- LGSC/
   |   |-- MC/
   |-- Test_Img/
       |-- CC/
       |-- EC/
       |-- HGSC/
       |-- LGSC/
       |-- MC/
   ```

3. Update the dataset paths in both notebooks:
   ```python
   train_dir = "path/to/Data/Train_Img"
   test_dir  = "path/to/Data/Test_Img"
   ```

4. Run the notebooks in Jupyter:
   ```bash
   jupyter notebook
   ```

---

## Notebooks

| Notebook | Description |
|---|---|
| `CNN_model_with_optimizer.ipynb` | Trains and evaluates a Custom CNN with Adam, Adagrad, and RMSprop at two learning rates. Includes accuracy/loss plots, classification reports, and confusion matrices. |
| `MobileNetv2__InceptionV3__DenseNet121.ipynb` | Trains MobileNetV2, InceptionV3, and DenseNet121 using transfer learning with the same optimizer and learning rate grid. Models are saved as .h5 files with training history as .pkl files. |

---

## Key Findings

- InceptionV3 and Custom CNN achieved the highest test accuracy at 83%, outperforming other architectures.
- Adam optimizer with a learning rate of 0.001 consistently yielded stable convergence across models.
- Label smoothing combined with dropout and batch normalization significantly reduced overfitting.
- MobileNetV2 offers a good trade-off for edge and real-time deployment despite slightly lower accuracy.
- Data augmentation was critical for improving generalization across underrepresented subtypes.

---

## Future Work

- Integrate Grad-CAM for model explainability and interpretability
- Explore EfficientNet and Vision Transformers (ViT) for further accuracy improvement
- Deploy the best model as a web or mobile diagnostic tool
- Extend to larger and more diverse datasets for clinical validation

---

## License

This project is for academic and research purposes. Dataset usage is subject to Kaggle's terms of service.
