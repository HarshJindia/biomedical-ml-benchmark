# Biomedical machine learning benchmark

**Supervised learning · model selection · neural networks · held-out evaluation**

An educational comparison of four classifiers on the publicly distributed Breast Cancer Wisconsin (Diagnostic) feature dataset. The experiment evaluates classical machine learning and a multilayer neural network using the same locked train/test split and training-only cross-validation. It is not a clinical diagnostic system.

![Held-out model evaluation](examples/output/overview.svg)

## Dataset and design

The dataset is loaded directly through `sklearn.datasets.load_breast_cancer`: 569 records, 30 numerical image-derived features, and two recorded classes. The code defines malignant as the positive class. No external patient files or identifiers are committed.

- 426 training records and 143 held-out records, stratified with seed 42.
- Five-fold stratified cross-validation and hyperparameter selection using only the training partition.
- Standardization inside the training pipeline for logistic regression, SVM and the MLP.
- Held-out ROC AUC, average precision, balanced accuracy, F1 and Brier score.
- Nonparametric bootstrap intervals for held-out ROC AUC and permutation importance for the model selected by training CV.

## Recorded results

| Model | CV ROC AUC | Held-out ROC AUC | Balanced accuracy | F1 |
| --- | ---: | ---: | ---: | ---: |
| RBF SVM | 0.9942 | 0.9966 | 0.9811 | 0.9808 |
| Logistic regression | 0.9921 | 0.9983 | 0.9717 | 0.9709 |
| Random forest | 0.9866 | 0.9960 | 0.9528 | 0.9505 |
| Multilayer perceptron (32 → 16 hidden units) | 0.9717 | 0.9889 | 0.9001 | 0.8866 |

In this run, the SVM achieved the highest training-CV AUC, while logistic regression had slightly higher held-out AUC. The MLP was competitive but did not beat the simpler models. These findings are specific to one small dataset and fixed split; they do not establish clinical performance or external generalization. Permutation importance is descriptive, not evidence of causal relevance.

## Quick start

```bash
git clone https://github.com/HarshJindia/biomedical-ml-benchmark.git
cd biomedical-ml-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --out results
```

The committed `examples/output/` folder contains the metric table, class counts, confusion matrix, permutation importance and overview figure. All were produced by the recorded run, not fabricated or manually adjusted. The project uses Python, NumPy, pandas, scikit-learn and Matplotlib. Three unit tests confirm disjoint splits, bootstrap behavior and preprocessing pipeline structure.

### Dataset source

Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, distributed with scikit-learn. Original dataset contributors: William H. Wolberg, W. Nick Street and Olvi L. Mangasarian. See W. N. Street, W. H. Wolberg and O. L. Mangasarian, *Nuclear feature extraction for breast tumor diagnosis*, SPIE 1905, 861–870 (1993).
