# Facial Expression Recognition Using CNN

## Team Members

| Name | Student ID |
|---|---|
| Haya Hany Abo Said | 220230264 |
| Shahd Ayman Falyouna | 220244810 |
| Mariam Osama Awad Allah | 220240512 |

## 1. Project Overview

This project investigates the individual and combined effects of data augmentation and class imbalance handling on facial expression recognition using a Convolutional Neural Network (CNN) and the FER2013 dataset.

The model classifies grayscale facial images into seven expression categories: Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise.

The project focuses on recognizing visible facial expressions rather than determining a person's actual emotional state.

## 2. Project Objectives

- Develop a baseline CNN for facial expression classification.
- Investigate the effect of data augmentation.
- Investigate the effect of class imbalance handling.
- Evaluate the combined effect of both techniques.
- Compare models under consistent experimental conditions.
- Analyze classification errors and performance on underrepresented classes.

## 3. Dataset

The project uses the FER2013 dataset, which contains 35,887 labeled grayscale facial images with a resolution of 48 × 48 pixels.

**Dataset source:**  
https://www.kaggle.com/datasets/msambare/fer2013

### Original Dataset

| Split | Number of Images |
|---|---:|
| Training | 28,709 |
| Testing | 7,178 |
| Total | 35,887 |

## 4. Project Experiments

Four experimental settings are planned to investigate the effects of the selected techniques.

| Experiment | Data Augmentation | Class Imbalance Handling | Status |
|---|---|---|---|
| Baseline CNN | No | No | Completed |
| Augmentation Only | Yes | No | Planned |
| Imbalance Handling Only | No | Yes | Planned |
| Combined Model | Yes | Yes | Planned |

All experiments will use the same dataset splits, CNN architecture, evaluation metrics, training settings, and random seeds, except for the technique being investigated.

## 5. Phase 1: Data Preparation

The first phase included:

- Loading and exploring the FER2013 dataset.
- Visualizing samples from all seven classes.
- Examining class distribution.
- Checking image readability, dimensions, and color modes.
- Detecting exact duplicate images.
- Removing training images with conflicting labels.
- Removing training images that also appeared in the test set.
- Creating stratified training and validation sets.
- Preparing image transformations and DataLoaders.
- Saving dataset splits for subsequent experiments.

### Data Cleaning Results

| Description | Result |
|---|---:|
| Original training images | 28,709 |
| Unreadable images | 0 |
| Excess exact duplicates in original training data | 1,236 |
| Conflicting-label image groups | 39 |
| Training images after initial cleaning | 27,434 |
| Exact overlaps removed from training against the test set | 514 |
| Clean images available for training and validation | 26,920 |

### Final Dataset Splits

| Split | Number of Images |
|---|---:|
| Training | 21,536 |
| Validation | 5,384 |
| Testing | 7,178 |
| Total | 34,098 |

The cleaned training pool was divided using an 80/20 stratified split with random state 42. The original test set was retained.

No exact image overlap was detected between the final training, validation, and test splits during data preparation.

### Final Class Distribution

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Angry | 3,022 | 755 | 958 |
| Disgust | 281 | 70 | 111 |
| Fear | 3,038 | 759 | 1,024 |
| Happy | 5,625 | 1,406 | 1,774 |
| Neutral | 3,857 | 965 | 1,233 |
| Sad | 3,743 | 936 | 1,247 |
| Surprise | 1,970 | 493 | 831 |
| Total | 21,536 | 5,384 | 7,178 |

The distribution indicates substantial class imbalance, particularly between Happy and Disgust.

## 6. Phase 2: Baseline CNN

The baseline model was developed using PyTorch without data augmentation or class imbalance handling.

### Model Architecture

| Layer | Output Shape |
|---|---|
| Input | 1 × 48 × 48 |
| Conv2D + ReLU + MaxPool | 32 × 24 × 24 |
| Conv2D + ReLU + MaxPool | 64 × 12 × 12 |
| Conv2D + ReLU + MaxPool | 128 × 6 × 6 |
| Flatten | 4,608 |
| Fully Connected + ReLU | 128 |
| Dropout | 128 |
| Output Layer | 7 |

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Epochs per Run | 20 |
| Loss Function | CrossEntropyLoss |
| Dropout | 0.5 |
| Random Seeds | 42, 123, 2026 |
| Model Selection | Highest Validation Macro F1-score |
| Data Augmentation | None |
| Class Imbalance Handling | None |
| Training Environment | Google Colab with GPU |

Image preprocessing converts images into single-channel tensors with pixel values in the range [0, 1].

Three independent training runs were completed. A new model and optimizer were initialized for each random seed. The best checkpoint was selected using validation macro F1-score before test evaluation.

## 7. Baseline Results

### Overall Test Performance

| Random Seed | Accuracy (%) | Macro F1-score (%) |
|---|---:|---:|
| 42 | 53.15 | 45.24 |
| 123 | 52.90 | 44.43 |
| 2026 | 53.33 | 46.53 |
| Mean | 53.13 | 45.40 |
| Standard Deviation | 0.22 | 1.06 |

### Best Model Selection

| Random Seed | Best Epoch | Validation Macro F1 (%) |
|---|---:|---:|
| 42 | 20 | 45.13 |
| 123 | 19 | 43.79 |
| 2026 | 20 | 45.11 |

### Mean Per-class Recall

| Class | Mean Recall (%) | Std (Percentage Points) |
|---|---:|---:|
| Angry | 41.41 | 1.97 |
| Disgust | 4.50 | 5.02 |
| Fear | 30.79 | 4.60 |
| Happy | 76.34 | 2.06 |
| Neutral | 51.20 | 3.37 |
| Sad | 47.61 | 1.09 |
| Surprise | 62.21 | 3.53 |

### Key Observations

- The baseline achieved a mean test accuracy of 53.13%.
- The mean macro F1-score was 45.40%.
- Overall performance was relatively consistent across the three random seeds.
- Happy achieved the highest mean recall.
- Disgust achieved the lowest mean recall.
- Training and validation curves indicate signs of overfitting during later epochs.
- These observations motivate the subsequent augmentation and class imbalance experiments.

## 8. Technologies and Libraries

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Google Colab
- Google Drive
- GitHub

## 9. Notebook Structure

| Notebook | Description | Status |
|---|---|---|
| `01_Data_Preparation.ipynb` | Dataset exploration, cleaning, preprocessing, and splitting | Completed |
| `02_Baseline_Model.ipynb` | Baseline training and evaluation | Completed |
| `03_Data_Augmentation.ipynb` | Data augmentation experiment | Planned |
| `04_Class_Imbalance.ipynb` | Class imbalance handling experiment | Planned |
| `05_Combined_Model.ipynb` | Combined techniques experiment | Planned |
| `06_Results_Analysis.ipynb` | Final comparison and results analysis | Planned |

## 10. Saved Outputs

The baseline workflow generates 26 files, including the dataset splits and experimental outputs.

### Dataset Splits

- `train.csv`
- `validation.csv`
- `test.csv`

### Model Checkpoints

- `baseline_seed_42.pth`
- `baseline_seed_123.pth`
- `baseline_seed_2026.pth`

### Training and Evaluation Results

For each seed (42, 123, and 2026):

- `baseline_history_seed_{seed}.csv`
- `baseline_curves_seed_{seed}.png`
- `baseline_confusion_matrix_seed_{seed}.png`
- `baseline_confusion_matrix_seed_{seed}.csv`
- `baseline_report_seed_{seed}.csv`

### Summary Files

- `baseline_validation_summary.csv`
- `baseline_results.csv`
- `baseline_summary.csv`
- `baseline_per_class_recall.csv`
- `baseline_per_class_recall.png`

## 11. How to Run the Project

1. Download the FER2013 dataset from the provided Kaggle link.
2. Upload the dataset ZIP file as `archive.zip` to Google Drive.
3. Open `01_Data_Preparation.ipynb` in Google Colab.
4. Connect Google Drive and configure the dataset and output paths.
5. Run all cells to prepare and save the dataset splits.
6. Open `02_Baseline_Model.ipynb`.
7. Enable a GPU runtime.
8. Ensure that `save_dir` points to the folder containing the saved dataset splits.
9. Run all cells to train and evaluate the baseline model using the three random seeds.
10. Review the generated model checkpoints, tables, and figures.

For subsequent experiments, reuse the existing verified CSV splits rather than creating new splits.

## 12. Limitations

- FER2013 contains imbalanced expression classes.
- The images have limited spatial resolution.
- Exact duplicate screening does not guarantee the absence of near-duplicate images or identity-level overlap.
- The original test set was retained, including any internal duplicates or label inconsistencies that may be present.
- Three random seeds provide a limited estimate of training variability.
- Facial expression predictions do not establish a person's actual emotional state.
- Reproducibility may be affected by differences in hardware and software environments.

## 13. Current Project Status

Data preparation and baseline CNN development have been completed.

The remaining experiments will investigate data augmentation, class imbalance handling, and their combined effects using the established baseline protocol.

The baseline results will serve as the reference for evaluating the remaining experimental settings.
