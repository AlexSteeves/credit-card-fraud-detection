# Credit Card Fraud Detection

Binary classification on a heavily imbalanced dataset. Logistic Regression and Random Forest trained to flag fraudulent transactions, with evaluation focused on recall and ROC-AUC rather than accuracy.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle (ULB Machine Learning Group).

284,807 transactions. 492 are fraud (0.17%). The dataset is not included in this repo. Download `creditcard.csv` from Kaggle and place it in a `dataset/` folder at the project root.

Features V1–V28 are PCA components from the original data (anonymised for confidentiality). `Amount` and `Time` are the only raw features; `Time` is dropped during preprocessing.

## Setup

```bash
git clone <repo-url>
cd credit-card-fraud-detection
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
jupyter notebook
```

Then open `notebook.ipynb`.

## Notebook walkthrough

| Section | What it covers |
|---|---|
| Load Data | Read CSV, inspect class distribution |
| Explore Data | Class count plot, transaction amount histogram |
| Visualize Data | Correlation heatmap across all features |
| Preprocess Data | Drop `Time`, scale `Amount`, 80/20 train-test split |
| Train Models | Logistic Regression, Random Forest (100 trees) |
| Evaluate Models | Classification report, ROC-AUC, confusion matrix |

## Results

| Model | Precision | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.85 | 0.57 | 0.978 |
| Random Forest | 0.97 | 0.77 | 0.953 |

Accuracy is 99.9%+ for both models, a misleading number given the class imbalance. A model predicting "legitimate" on every transaction would score 99.83% while catching no fraud.

Random Forest catches more fraud (77% recall vs 57%) with fewer false positives (97% precision vs 85%). Logistic Regression scores higher on ROC-AUC, meaning it ranks fraud probability better across all decision thresholds. That matters if you need to tune the cutoff.

The 23 missed fraud cases (out of 98 in the test set) are the main area for improvement. Techniques like SMOTE oversampling, threshold tuning, or XGBoost would be natural next steps.

## Stack

- Python 3.x
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- Jupyter Notebook
