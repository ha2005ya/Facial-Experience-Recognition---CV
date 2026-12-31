# Facial Expression Recognition Using CNN

## Team Members

| Name | Student ID |
|---|---|
| Haya Hany Abo Said | 220230264 |
| Shahd Ayman Falyouna | 220244810 |
| Mariam Osama Awad Allah | 220240512 |

---

## 1. Project Overview

This project investigates the effects of Data Augmentation and Class Imbalance Handling on facial expression recognition using a Convolutional Neural Network (CNN) and the FER2013 dataset.

The model classifies grayscale facial images into seven visible facial expression categories:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

The study evaluates the individual contribution of each technique and investigates whether combining them can improve classification performance.

The project focuses on recognizing visible facial expressions rather than determining a person's actual emotional state.

## 2. Project Objectives

- Develop a baseline CNN for facial expression classification.
- Investigate the effect of Data Augmentation on model performance.
- Investigate the effect of Class Imbalance Handling using weighted cross-entropy.
- Evaluate the combined effect of both techniques.
- Compare all experimental settings under consistent conditions.
- Analyze classification errors and performance on underrepresented classes.
- Evaluate model stability using multiple random seeds.

## 3. Dataset

The project uses the FER2013 dataset.

**Dataset source:**

https://www.kaggle.com/datasets/msambare/fer2013

### Dataset Characteristics

| Property | Value |
|---|---|
| Dataset | FER2013 |
| Original Images | 35,887 |
| Image Resolution | 48 × 48 |
| Color Mode | Grayscale |
| Number of Classes | 7 |
| Framework | PyTorch |

### Original Dataset Distribution

| Split | Number of Images |
|---|---:|
| Training | 28,709 |
| PublicTest | 3,589 |
| PrivateTest | 3,589 |
| Total | 35,887 |

## 4. Data Preparation and Cleaning

The dataset preparation phase included:

- Loading and exploring the FER2013 dataset.
- Checking image readability, dimensions, and color modes.
- Detecting exact duplicate images.
- Identifying conflicting-label image groups.
- Removing duplicate and conflicting training samples.
- Removing exact image overlaps between training and test data.
- Creating stratified training and validation splits.
- Saving the resulting CSV manifests for reuse.
- Checking the class distribution across the dataset splits.

### Data Cleaning Results

| Description | Number |
|---|---:|
| Original Training Images | 28,709 |
| Unreadable Images | 0 |
| Excess Exact Duplicates | 1,236 |
| Conflicting-Label Image Groups | 39 |
| Training Images After Initial Cleaning | 27,434 |
| Exact Training/Test Overlaps Removed | 514 |
| Final Training and Validation Pool | 26,920 |

### Final Dataset Splits

| Split | Number of Images |
|---|---:|
| Training | 21,536 |
| Validation | 5,384 |
| Testing | 7,178 |
| Total | 34,098 |

The cleaned training pool was divided using an 80/20 stratified split with random state 42.

The original test partition was retained.

**Important:** The final training and validation pool contains 26,920 images, which is smaller than the original FER2013 training partition. The reduction results from the documented cleaning and overlap-removal procedures.

The same saved dataset manifests are reused across all experiments to ensure consistent comparisons.

### Class Distribution

| Class | Training | Validation | Testing |
|---|---:|---:|---:|
| Angry | 3,022 | 755 | 958 |
| Disgust | 281 | 70 | 111 |
| Fear | 3,038 | 759 | 1,024 |
| Happy | 5,625 | 1,406 | 1,774 |
| Neutral | 3,857 | 965 | 1,233 |
| Sad | 3,743 | 936 | 1,247 |
| Surprise | 1,970 | 493 | 831 |
| **Total** | **21,536** | **5,384** | **7,178** |

The dataset exhibits substantial class imbalance, particularly between Happy and Disgust.

### Label Mapping

The project uses the following internal class order:

| Label ID | Expression |
|---|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

This mapping must remain consistent across dataset loading, training, evaluation, classification reports, and confusion matrices.

## 5. Experimental Design

Four experimental settings were designed to investigate the effects of the selected techniques.

| Experiment | Data Augmentation | Class Imbalance Handling | Status |
|---|---|---|---|
| Baseline CNN | No | No | Completed |
| Data Augmentation | Yes | No | Completed |
| Class Imbalance Handling | No | Yes | Completed |
| Combined Model | Yes | Yes | Planned |

The first three experiments have been trained and evaluated using three independent random seeds.

The combined experiment is the remaining experimental setting.

### Common Experimental Configuration

The following settings are maintained across the experiments:

| Parameter | Value |
|---|---|
| Image Size | 48 × 48 |
| Color Mode | Grayscale |
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Epochs | 20 |
| Dropout | 0.5 |
| Random Seeds | 42, 123, 2026 |
| Output Classes | 7 |
| Best Model Selection | Validation Macro F1 |
| Evaluation | Test Set |
| Framework | PyTorch |

A new model and optimizer are initialized for every random seed.

The best checkpoint is selected using Validation Macro F1, and the test set is reserved for final evaluation.

## 6. CNN Architecture

All three completed experiments use the same CNN architecture.

| Layer | Configuration |
|---|---|
| Input | 1 × 48 × 48 |
| Convolutional Layer 1 | 32 filters + ReLU + MaxPooling |
| Convolutional Layer 2 | 64 filters + ReLU + MaxPooling |
| Convolutional Layer 3 | 128 filters + ReLU + MaxPooling |
| Flatten | 4,608 features |
| Fully Connected Layer | 128 neurons + ReLU |
| Dropout | 0.5 |
| Output Layer | 7 neurons |

The architecture is designed to extract progressively higher-level visual features before performing seven-class classification.

## 7. Experiment 01: Baseline CNN

The baseline model provides the reference performance for the subsequent experiments.

It was trained without Data Augmentation and without Class Imbalance Handling.

### Results Across Three Random Seeds

| Seed | Test Accuracy | Macro F1 |
|---|---:|---:|
| 42 | 53.15% | 45.24% |
| 123 | 52.90% | 44.43% |
| 2026 | 53.33% | 46.53% |
| **Mean** | **53.13%** | **45.40%** |
| **Standard Deviation** | **0.22%** | **1.06%** |

### Mean Per-Class Recall

| Class | Recall |
|---|---:|
| Angry | 41.41% |
| Disgust | 4.50% |
| Fear | 30.79% |
| Happy | 76.34% |
| Neutral | 51.20% |
| Sad | 47.61% |
| Surprise | 62.21% |

### Main Findings

- The model achieved 53.13% mean test accuracy.
- Happy achieved the highest mean recall.
- Disgust achieved the lowest mean recall.
- The results demonstrate the difficulty of recognizing underrepresented classes.
- The baseline provides the reference for evaluating the following techniques.

## 8. Experiment 02: Data Augmentation

This experiment investigates the effect of applying Data Augmentation to the training images.

### Augmentation Techniques

The implemented transformations include:

- Random Horizontal Flip (p = 0.5).
- Random Rotation (±15 degrees).

Augmentation is applied to training images only. Validation and test images remain unchanged.

### Results Across Three Random Seeds

| Seed | Best Epoch | Test Accuracy | Macro F1 |
|---|---:|---:|---:|
| 42 | 20 | 54.26% | 44.48% |
| 123 | 19 | 54.78% | 44.93% |
| 2026 | 19 | 55.36% | 45.23% |
| **Mean** | — | **54.80%** | **44.88%** |
| **Standard Deviation** | — | **0.55%** | **0.37%** |

### Mean Per-Class Recall

| Class | Baseline | Data Augmentation |
|---|---:|---:|
| Angry | 41.41% | 46.17% |
| Disgust | 4.50% | 0.00% |
| Fear | 30.79% | 18.78% |
| Happy | 76.34% | 80.33% |
| Neutral | 51.20% | 53.50% |
| Sad | 47.61% | 53.25% |
| Surprise | 62.21% | 66.23% |

### Main Findings

- Mean test accuracy increased by approximately 1.67 percentage points compared with the baseline.
- Macro F1 decreased by approximately 0.52 percentage points.
- Macro F1 variability decreased across the three runs.
- Happy achieved the highest recall.
- Disgust achieved zero mean recall.
- Fear recall decreased compared with the baseline.

These results indicate that Data Augmentation improved overall accuracy but did not solve the class imbalance problem.

## 9. Experiment 03: Class Imbalance Handling

This experiment investigates the effect of weighted cross-entropy loss without applying Data Augmentation.

### Method

Class weights were calculated using the training data only:

`compute_class_weight(class_weight="balanced", ...)`

The resulting weights were passed to:

`nn.CrossEntropyLoss(weight=class_weights_tensor)`

This approach assigns greater importance to underrepresented classes during training.

### Results Across Three Random Seeds

| Seed | Best Epoch | Test Accuracy | Macro F1 |
|---|---:|---:|---:|
| 42 | 19 | 48.55% | 45.39% |
| 123 | 20 | 50.50% | 47.49% |
| 2026 | 19 | 51.02% | 47.21% |
| **Mean** | — | **50.02%** | **46.70%** |
| **Standard Deviation** | — | **1.30%** | **1.14%** |

### Mean Per-Class Recall

| Class | Baseline | Class Imbalance |
|---|---:|---:|
| Angry | 41.41% | 41.54% |
| Disgust | 4.50% | 47.15% |
| Fear | 30.79% | 24.35% |
| Happy | 76.34% | 71.91% |
| Neutral | 51.20% | 42.42% |
| Sad | 47.61% | 42.74% |
| Surprise | 62.21% | 67.31% |

### Main Findings

- Macro F1 increased by approximately 1.29 percentage points compared with the baseline.
- Test accuracy decreased by approximately 3.10 percentage points.
- Disgust recall improved substantially from 4.50% to 47.15%.
- Surprise recall also improved.
- Some majority classes experienced lower recall.

The results demonstrate that weighted cross-entropy can improve minority-class recognition, although it introduces a trade-off in overall classification accuracy.

## 10. Comparative Analysis

The following table summarizes the three completed experiments.

### Overall Performance

| Experiment | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline CNN | 53.13% ± 0.22% | 45.40% ± 1.06% |
| Data Augmentation | **54.80% ± 0.55%** | 44.88% ± 0.37% |
| Class Imbalance Handling | 50.02% ± 1.30% | **46.70% ± 1.14%** |

### Key Observations

**Data Augmentation:**

- Achieved the highest mean test accuracy.
- Improved recognition of several expression classes.
- Did not improve minority Disgust recognition.

**Class Imbalance Handling:**

- Achieved the highest mean Macro F1.
- Substantially improved Disgust recall.
- Reduced overall accuracy and recall for some other classes.

**Baseline CNN:**

- Provided a consistent reference.
- Achieved better Macro F1 than the augmentation-only experiment.
- Demonstrated the limitations of training without additional imbalance handling.

### Overall Interpretation

No single completed experiment achieved the best performance across all evaluation metrics.

The results highlight the importance of evaluating imbalanced multi-class classification using both overall accuracy and class-sensitive metrics such as Macro F1 and per-class recall.

The combined experiment is required to investigate whether the benefits of both techniques can be achieved simultaneously.

No statistical significance test has been performed.

## 11. Evaluation Metrics

The project uses the following evaluation metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness |
| Macro F1-score | Evaluates balanced performance across all seven classes |
| Per-Class Recall | Measures recognition performance for each expression |
| Classification Report | Provides precision, recall, F1-score, and support |
| Confusion Matrix | Identifies correct predictions and misclassification patterns |
| Mean ± Standard Deviation | Evaluates performance consistency across random seeds |

The best checkpoint for each run is selected using validation Macro F1 rather than test performance.

## 12. Technologies and Libraries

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

## 13. Project Structure

The project is organized into independent notebooks for data preparation, model training, and evaluation.

| Notebook | Description | Status |
|---|---|---|
| `01_Data_Preparation.ipynb` | Dataset exploration, cleaning, preprocessing, and splitting | Completed |
| `02_Baseline_Model.ipynb` | Baseline CNN training and evaluation | Completed |
| `03_Data_Augmentation.ipynb` | Data augmentation experiment | Completed |
| `04_Class_Imbalance.ipynb` | Weighted cross-entropy experiment | Completed |
| `05_Combined_Model.ipynb` | Combined augmentation and class weighting | Planned |
| `06_Results_Analysis.ipynb` | Final comparison and consolidated analysis | Planned |

### Generated Outputs

The experiments generate:

**Dataset Files**
- `train.csv`
- `validation.csv`
- `test.csv`

**Model Checkpoints**
- Baseline checkpoints.
- Augmentation checkpoints.
- Class-imbalance checkpoints.

**Training Outputs**
- Training histories.
- Learning curves.
- Validation summaries.

**Evaluation Outputs**
- Test results.
- Classification reports.
- Confusion matrices.
- Per-class recall tables and figures.
- Comparative summary tables and figures.

All experiment outputs are stored separately to avoid overwriting results from different experimental settings.

## 14. How to Run the Project

### Environment Setup

1. Open Google Colab.
2. Connect Google Drive.
3. Enable a GPU runtime.
4. Install the required Python libraries if they are not already available.
5. Download the FER2013 dataset from the provided Kaggle source.

### Data Preparation

1. Open `01_Data_Preparation.ipynb`.
2. Configure the dataset and output paths.
3. Run the notebook.
4. Verify the generated dataset splits.
5. Save the CSV manifests.

### Baseline Experiment

1. Open `02_Baseline_Model.ipynb`.
2. Verify the dataset paths.
3. Confirm GPU availability.
4. Run all cells.
5. Verify the saved checkpoints and evaluation results.

### Data Augmentation Experiment

1. Open `03_Data_Augmentation.ipynb`.
2. Reuse the existing dataset splits.
3. Run the three random seeds.
4. Review the generated results and evaluation files.

### Class Imbalance Experiment

1. Open `04_Class_Imbalance.ipynb`.
2. Reuse the same dataset splits.
3. Calculate class weights using training labels only.
4. Run the three random seeds.
5. Review the generated results and evaluation files.

The remaining combined experiment will follow the same experimental protocol.

## 15. Limitations

- FER2013 contains significant class imbalance.
- The images have limited spatial resolution.
- Exact duplicate removal does not guarantee the absence of near-duplicate images or identity-level overlap.
- Three random seeds provide a limited estimate of training variability.
- The completed experiments do not include a formal statistical significance test.
- The combined experiment has not yet been completed.
- Facial expression classification does not establish a person's actual emotional state.

## 16. Current Project Status

### Completed

- Dataset exploration and preparation.
- Data cleaning and duplicate handling.
- Stratified training and validation splitting.
- Baseline CNN implementation and evaluation.
- Data Augmentation implementation and evaluation.
- Class Imbalance Handling implementation and evaluation.
- Three independent training runs for each completed experiment.
- Performance comparison using Accuracy, Macro F1, and per-class Recall.
- Discussion and conclusion for the completed experiments.

### Remaining Work

- Implement and evaluate the Combined Model.
- Complete the four-experiment comparison.
- Analyze the combined experiment's effect on minority classes.
- Finalize the consolidated project report.
- Prepare the final project presentation.

## 17. Final Project Goal

The final objective is to compare all four experimental settings under consistent conditions and determine how Data Augmentation and Class Imbalance Handling affect facial expression classification.

The final model comparison will consider overall accuracy, Macro F1, class-specific recall, and performance variability across independent training runs.

The conclusions will be based on the actual experimental results rather than assumed improvements.
