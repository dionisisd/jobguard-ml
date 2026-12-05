# jobguard-ml

End-to-end NLP/ML pipeline to detect fraudulent job postings: EDA, TF-IDF baseline vs. fine-tuned DistilBERT, imbalance handling, and SHAP explainability.

**Author:** <your name>

## Goal
Flag fake job postings so they can be reviewed before job seekers are scammed.

**Success criteria**
- The best model beats the TF-IDF + Logistic Regression baseline on F1 and PR-AUC for the fraudulent class.
- Explanations identify the main signals behind predictions.

## Dataset
[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (Kaggle, ~18K postings, ~5% fraudulent).
Download the CSV into `data/raw/` (it is git-ignored).

## Project structure
```
data/            raw and processed data (git-ignored)
notebooks/       EDA and experiments
src/             preprocess.py, train.py, evaluate.py
models/          saved models (git-ignored)
documentation/   diagrams
requirements.txt
```

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Results
_To be added._