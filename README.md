# Facial Expression Recognition Using CNN

## Project Overview

This project investigates facial expression recognition using
Convolutional Neural Networks (CNNs) and the FER2013 dataset.

The main goal is to study the individual and combined effects
of Data Augmentation and Class Imbalance Handling on model
performance, particularly for underrepresented expression classes.

The project focuses on recognizing visible facial expressions
rather than determining a person's actual emotional state.

## Team Members

- Haya Hany Abo Said
- Shahd Ayman Falyouna
- Mariam Osama Awad Allah

## Project Objectives

- Develop a baseline CNN for facial expression classification.
- Investigate the impact of data augmentation.
- Address class imbalance using Weighted Cross-Entropy Loss.
- Evaluate the combined effect of both techniques.
- Compare models under consistent experimental conditions.
- Analyze classification errors using confusion matrices.
- Improve recognition of underrepresented expression classes.

## Dataset

The project uses the FER2013 dataset, which originally contains
35,887 grayscale facial images with a resolution of 48 × 48 pixels.

### Expression Classes

| Label | Expression |
|-------|------------|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

Dataset source:
[FER2013 - Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

### Dataset Preparation

The dataset preparation process includes:

- Exploratory Data Analysis (EDA).
- Class distribution analysis.
- Corrupted image detection.
- Duplicate image detection.
- Conflicting label detection.
- Data leakage prevention.
- Stratified training and validation splitting.
- Image preprocessing and tensor conversion.

### Final Dataset Distribution

| Dataset | Number of Images |
|---------|-----------------:|
| Training | 21,536 |
| Validation | 5,384 |
| Testing | 7,178 |
| **Total** | **34,098** |

## CNN Architecture

The same baseline CNN architecture is used across experiments
to support a fair comparison.

| Layer | Configuration |
|-------|---------------|
| Input | 1 × 48 × 48 |
| Conv2D | 32 filters, 3 × 3 |
| Activation | ReLU |
| MaxPooling | 2 × 2 |
| Conv2D | 64 filters, 3 × 3 |
| Activation | ReLU |
| MaxPooling | 2 × 2 |
| Conv2D | 128 filters, 3 × 3 |
| Activation | ReLU |
| MaxPooling | 2 × 2 |
| Flatten | 4,608 features |
| Fully Connected | 128 neurons |
| Activation | ReLU |
| Dropout | 0.5 |
| Output | 7 neurons |

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Epochs | 20 |
| Dropout | 0.5 |
| Loss Function | Cross-Entropy / Weighted Cross-Entropy |
| Hardware | NVIDIA Tesla T4 GPU |

## Experimental Methodology

Four experimental settings are planned.

### Experiment 1 — Baseline Model

A standard CNN trained without data augmentation or class weights.

This experiment provides a reference for evaluating the effects
of the proposed improvement techniques.

### Experiment 2 — Data Augmentation

Data augmentation is applied to the training images to increase
their diversity and improve model generalization.

Validation and testing images are not augmented.

### Experiment 3 — Class Imbalance Handling

Weighted Cross-Entropy Loss is used to increase the contribution
of underrepresented classes during training.

Class weights are calculated using the training dataset only.

#### Calculated Class Weights

| Expression | Training Samples | Class Weight |
|------------|-----------------:|-------------:|
| Angry | 3,022 | 1.0181 |
| Disgust | 281 | 10.9487 |
| Fear | 3,038 | 1.0127 |
| Happy | 5,625 | 0.5469 |
| Neutral | 3,857 | 0.7977 |
| Sad | 3,743 | 0.8220 |
| Surprise | 1,970 | 1.5617 |

### Experiment 4 — Combined Approach

This experiment combines Data Augmentation and Weighted
Cross-Entropy Loss to investigate whether both techniques
can improve model generalization and minority-class recognition.

**Status: Pending**

## Evaluation Metrics

The models are evaluated using:

- Test Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Per-class Recall
- Classification Report
- Confusion Matrix
- Training and Validation Curves

Macro F1-score is particularly important because it gives
equal importance to all expression classes, regardless of
their number of samples.

## Experimental Results

| Experiment | Test Accuracy | Macro F1-score |
|------------|--------------:|---------------:|
| Baseline Model | 52.61% | 45.04% |
| Data Augmentation | **53.47%** | 43.25% |
| Class Imbalance | 50.78% | **47.12%** |
| Combined Approach | Pending | Pending |

### Per-Class Recall Comparison

| Expression | Data Augmentation | Class Imbalance |
|------------|------------------:|----------------:|
| Angry | 34.55% | 34.86% |
| Disgust | 0.00% | **41.44%** |
| Fear | 21.09% | 24.51% |
| Happy | 80.27% | 69.62% |
| Neutral | 57.83% | 51.09% |
| Sad | 43.87% | 46.03% |
| Surprise | 73.04% | 69.19% |

## Key Findings

- Data augmentation achieved the highest test accuracy among
  the completed experiments.
- Class imbalance handling achieved the highest Macro F1-score.
- Weighted Cross-Entropy improved Disgust recall from
  0.00% to 41.44% compared with data augmentation.
- The class-weighted model correctly classified 46 out of
  111 Disgust test images.
- Improving minority-class recognition may reduce overall accuracy.
- Training and validation curves indicate signs of overfitting,
  particularly in the class-weighted experiment.
- Accuracy alone is insufficient for evaluating performance
  on an imbalanced dataset.

These findings are preliminary and require further evaluation
using the combined approach and multiple random seeds.

## Technologies and Tools

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- Google Colab
- Kaggle
- GitHub

## Repository Structure

The proposed repository organization is:

```text
Facial-Experience-Recognition---CV/
│
├── README.md
│
├── notebooks/
│   ├── 01_Data_Preparation.ipynb
│   ├── 02_Baseline_Model.ipynb
│   ├── 03_Data_Augmentation.ipynb
│   ├── 04_Class_Imbalance.ipynb
│   └── 05_Combined_Model.ipynb
│
├── results/
│   ├── baseline/
│   ├── data_augmentation/
│   ├── class_imbalance/
│   └── combined/
│
└── reports/
    └── FER2013_Progress_Report.docx
```

## How to Run

1. Clone or download the GitHub repository.
2. Open the required notebook in Google Colab.
3. Select T4 GPU from the runtime settings.
4. Download or access the FER2013 dataset.
5. Run the notebook cells in order.
6. Review the training curves and evaluation results.
7. Save the trained model and experimental results.

## Project Progress

- [x] Dataset Exploration
- [x] Dataset Cleaning and Preparation
- [x] Class Distribution Analysis
- [x] Baseline CNN Development
- [x] Baseline Model Evaluation
- [x] Data Augmentation Experiment
- [x] Class Imbalance Handling
- [x] Classification Reports
- [x] Confusion Matrices
- [x] Preliminary Results Comparison
- [ ] Combined Approach
- [ ] Multiple Random Seed Experiments
- [ ] Final Comparative Analysis
- [ ] Final Research Report

## Limitations

- Significant class imbalance in FER2013.
- Low-resolution grayscale images.
- Similar visual characteristics between some expressions.
- Potential ambiguity in expression labels.
- Signs of model overfitting.
- Current results do not establish consistency across
  multiple random seeds.

## Future Work

- Combine data augmentation and class imbalance handling.
- Repeat experiments using multiple random seeds.
- Analyze the consistency of experimental results.
- Investigate persistent classification errors.
- Complete the final comparative analysis.

## Conclusion

This project provides a controlled experimental investigation
of facial expression recognition using CNNs.

The preliminary results demonstrate the importance of evaluating
both overall accuracy and class-level performance.

Although data augmentation achieved higher overall accuracy,
class imbalance handling improved Macro F1-score and recognition
of underrepresented expressions.

The final conclusion will be established after completing
all planned experiments.

---

**Academic Deep Learning Project | 2026**

**University College of Applied Sciences (UCAS)**
