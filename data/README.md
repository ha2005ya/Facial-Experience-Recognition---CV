
# FER2013 Dataset

## Dataset Overview

This project uses the FER2013 dataset for seven-class facial expression recognition.

Dataset Source:
https://www.kaggle.com/datasets/msambare/fer2013

## Dataset Characteristics

- Image Resolution: 48 × 48
- Color Mode: Grayscale
- Number of Classes: 7
- Original Dataset Size: 35,887 images

## Classes

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

## Dataset Preparation

The dataset preparation process includes:

- Image readability verification.
- Exact duplicate detection.
- Conflicting-label identification.
- Training and test overlap removal.
- Stratified training and validation splitting.

## Final Dataset Splits

| Split | Images |
|---|---:|
| Training | 21,536 |
| Validation | 5,384 |
| Testing | 7,178 |
| Total | 34,098 |

## Dataset Files

The processed dataset manifests are currently stored in the repository root:

- train.csv
- validation.csv
- test.csv

These files contain image paths and corresponding class labels.

## Important Notes

- The original FER2013 images are not included in this repository.
- Download the dataset from the official source linked above.
- Use the saved CSV manifests for consistent experimental splits.
- Do not generate new splits when reproducing the completed experiments.
- Keep the class-label mapping consistent across all notebooks.
