# Intelligent Breast Cancer Classification Using Machine Learning

CS5113 — Essentials of Data Science | Mahindra University

## Overview
Compare machine learning classifiers for benign versus malignant tumor measurements. The objective is to maximize malignant-class F1 while examining errors and feature importance. Educational research only; not a diagnostic system.

## Dataset
Wisconsin Diagnostic Breast Cancer dataset: 569 samples, 30 numerical features. Loaded from scikit-learn and exported to `data/dataset.csv`. No original patient data was collected. Target: 1 malignant, 0 benign.
- [UCI dataset and documentation](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

## Run locally
```bash
python -m pip install -r requirements.txt
python main.py
```
Alternatively upload `Project.ipynb` to Google Colab and run all cells. The script regenerates data, results and figures.

## Methodology
Stratified 80/20 train/test split, random seed 42. Scaling and optional feature selection occur inside cross-validation pipelines. Five-fold stratified grid search selects hyperparameters and models using malignant-class F1. The selected model is evaluated on the held-out test set. Permutation importance is descriptive and is not used to tune the model.

## Results
| Model | CV F1 |
|---|---:|
| SVM | 0.9674 |
| Logistic regression | 0.9640 |
| Random forest | 0.9519 |
| Logistic regression top 10 | 0.9464 |
| Majority baseline | 0.0000 |

SVM test accuracy 97.37%, precision 100%, recall 92.86%, F1 96.30%, ROC-AUC 99.27%. Three malignant samples were missed. The majority baseline has zero malignant-class F1. Feature reduction trades off performance against simplicity. Results are limited to one dataset and split.

![Model comparison](visualizations/comparison.png)
![Confusion matrix](visualizations/confusion_matrix.png)
![ROC curve](visualizations/roc_curve.png)

## Report and demonstration
- [Final report draft](report/Final_Report.pdf)
- [Demonstration video link — pending](demonstration/Video_Link.md)
- [Recording script](demonstration/Recording_Script.md)

## Team contributions
Pending: add actual names, roll numbers and individual contributions before submission.

## References and limitations
Dataset and software references above. A detailed critical review of a relevant research paper remains to be completed. No external clinical validation or original data collection was performed.
