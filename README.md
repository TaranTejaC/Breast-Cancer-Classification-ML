# Intelligent Breast Cancer Classification Using Machine Learning

CS5113 — Essentials of Data Science | Mahindra University

## Team members

| Name | Roll number |
|---|---|
| Taran Teja Chandragiri | SE24UMCS022 |
| Hanum Akarsh Ramcharith Sharma Kotari | SE24UMCS018 |
| Aditya Sohan | SE24UMCS019 |

## Overview
Compare machine learning classifiers for benign versus malignant tumor measurements. The objective is to maximize malignant-class F1 while examining errors and feature importance. Educational research only; not a diagnostic system.

## Dataset
Wisconsin Diagnostic Breast Cancer dataset: 569 samples, 30 numerical features. Loaded from scikit-learn and exported by the implementation. No original patient data was collected. Target: 1 malignant, 0 benign.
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

### Class distribution
![Class distribution](class_distribution.png)

### Model comparison
![Model comparison](comparison.png)

### Confusion matrix
![Confusion matrix](confusion_matrix.png)
### ROC curve
![ROC curve](roc_curve.png)

## Report and demonstration
- [Project report (draft)](Final_Report.pdf)
- [Watch the project demonstration video](https://youtu.be/x6xf2Wk2Gx4)

[![Watch demonstration](https://img.youtube.com/vi/x6xf2Wk2Gx4/0.jpg)](https://youtu.be/x6xf2Wk2Gx4)

## Team contributions
| Team member | Roll number | Individual contributions |
|---|---|---|
| Taran Teja Chandragiri | SE24UMCS022 | Data preprocessing, exploratory data analysis and model implementation |
| Hanum Akarsh Ramcharith Sharma Kotari | SE24UMCS018 | Model implementation and hyperparameter tuning |
| Aditya Sohan | SE24UMCS019 | Model evaluation, visualization and documentation |

## Related research and critical review

Wolberg, Street and Mangasarian (1995), [Image analysis and machine learning applied to breast cancer diagnosis and prognosis](https://pubmed.ncbi.nlm.nih.gov/7612134/), Anal Quant Cytol Histol 17(2), 77–87. The following review is based on the published abstract.

The study combined quantitative nuclear measurements from fine-needle aspiration images with computational classification, reducing reliance on subjective visual assessment. Its diagnostic development cohort comprised 569 patients. The authors reported 97% estimated accuracy using ten-fold validation and correct classification of all 75 additional patient samples. The separate prospective sample is a strength of the original study.

Our project builds on the reusable idea of representing cell morphology as numerical features. Rather than extracting image features again, we benchmark logistic regression, random forest and SVM on the available tabular dataset, selecting models using malignant-class F1. We also investigate feature reduction and false-negative errors. Our 97.37% held-out accuracy cannot establish superiority over the original study because the evaluation protocols differ. Our three missed malignant cases highlight why accuracy alone is insufficient. A single historical dataset, correlated measurements and lack of external validation limit generalizability; independent multi-center testing and sensitivity-focused threshold selection are useful future directions. This is a comparative educational study, not a novel clinical diagnostic method.

## References and limitations
Dataset and software references above. No external clinical validation or original data collection was performed.
