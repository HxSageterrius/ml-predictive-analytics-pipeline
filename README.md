# ML Predictive Analytics Pipeline 🧠

**An object-oriented ML system — six classes, two datasets, classification + regression + clustering — built as one reusable pipeline instead of throwaway notebook code.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-orange)

By **Hafiz Muhammad Hamza Khalid**.

## Architecture

| Class | Responsibility |
|---|---|
| `DataHandler` | Load CSVs, handle missing values, drop duplicates, detect outliers, train/test split |
| `FeatureEngineer` | Scaling, encoding, feature preparation |
| `ModelTrainer` | Train classifiers and regressors |
| `Evaluator` | Accuracy/Precision/Recall/F1/ROC-AUC and RMSE/MAE/R² |
| `Visualizer` | Confusion matrices, ROC curves, feature importance, PCA/cluster plots |
| `MLPipeline` | Orchestrates the full flow end to end |

## Results

**Breast-cancer classification** (569 samples):

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | **0.9825** | **0.9861** | **0.9954** |
| SVM | **0.9825** | **0.9861** | 0.9950 |
| Neural Network (MLP) | 0.9737 | 0.9790 | 0.9931 |
| KNN | 0.9649 | 0.9726 | 0.9788 |
| Random Forest | 0.9561 | 0.9655 | 0.9921 |
| Naive Bayes | 0.9298 | 0.9444 | — |

Plus California housing-price regression and K-Means/PCA cluster analysis — full tables in `results_summary.json`, plots in `figures/`.

## Run it

```bash
pip install -r requirements.txt
python test_ml_oel.py        # pipeline sanity tests
jupyter notebook ML_OEL_PredictiveAnalytics.ipynb
```

Datasets included: `breast_cancer.csv`, `california_housing.csv` (scikit-learn/UCI standard datasets).

## Author

**Hafiz Muhammad Hamza Khalid** — BSCS, Lahore Garrison University · [@HxSageterrius](https://github.com/HxSageterrius)

Code: MIT License (see `LICENSE`).
