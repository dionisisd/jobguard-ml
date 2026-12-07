# JobGuard ML

Detecting fraudulent job postings with NLP. Team project for an AI engineering bootcamp.

**Team:** Dionysis, Sofia, Marianna

## Problem
Binary classification: is a job posting fake (`fraudulent = 1`)? Only about 5% of postings are fake, so accuracy is not useful. The main metric is PR-AUC; precision, recall and F1 are reported for the fake class.

## Data
[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (Kaggle): 17,880 postings, 866 fake.
Put `fake_job_postings.csv` in `data/raw/` (git-ignored).

After removing exact and text duplicates and non-English postings: 15,683 postings, 712 fake.

## Approach
- **Cleaning:** HTML entities decoded, `#URL_…#` / `#EMAIL_…#` / `#PHONE_…#` placeholders replaced by plain tokens, missing text as empty strings, missing categories as `"missing"`.
- **Split by group:** postings that share a company profile, description, requirements or benefits text, or are near-copies (TF-IDF cosine similarity ≥ 0.9), form one group: in practice a company or a scam campaign. Train / validation / test is 70 / 15 / 15 with no group in two splits. Train + validation ("dev") is cut into 5 group-based parts for cross-validation.
- **Official model:** TF-IDF (1–2-grams, 50,000 terms) + company-logo and company-profile flags + one-hot categories, with Logistic Regression and balanced class weights. `C` is chosen by PR-AUC over the 5 dev parts; the cut-off is the best F1 on dev out-of-fold predictions. Both were fixed before the test set was scored.
- **Compared with:** TF-IDF text only, XGBoost, sentence embeddings (`all-mpnet-base-v2`) together with TF-IDF, flags and categories in Logistic Regression (the best of three embedding versions), fine-tuned DistilBERT (cased), and the average of DistilBERT and the official model.
- The test set was scored once.

## Results
Test set: 2,338 postings, 94 fake, 65 scam campaigns. Dev PR-AUC is the mean over the 5 dev parts. Precision and recall are at each model's best-F1 cut-off from dev.

| Model | Dev PR-AUC | Test PR-AUC | Test 95% range | Recall | Precision |
|---|---|---|---|---|---|
| **Official: TF-IDF + flags + categories, LR** | 0.621 | **0.478** | 0.30–0.78 | 0.61 | 0.25 |
| TF-IDF text only, LR | 0.590 | 0.529 | 0.39–0.75 | 0.59 | 0.37 |
| XGBoost: TF-IDF + flags + categories | 0.578 | 0.605 | 0.46–0.79 | 0.53 | 0.67 |
| Embeddings + TF-IDF + flags + categories, LR | 0.633 | 0.407 | 0.22–0.81 | 0.69 | 0.19 |
| DistilBERT, one model | 0.521 | 0.470 | 0.33–0.66 | 0.48 | 0.58 |
| DistilBERT, average of 5 | 0.521 | 0.488 | 0.33–0.74 | 0.55 | 0.43 |
| Average: DistilBERT (one model) + official | 0.623 | 0.593 | 0.45–0.79 | 0.56 | 0.62 |
| Average: DistilBERT (average of 5) + official | 0.623 | 0.547 | 0.39–0.81 | 0.62 | 0.30 |

The 95% range comes from a group bootstrap: companies and campaigns are redrawn 1,000 times.
The two DistilBERT rows share one dev score (the 5 cross-validation models), and so do the two averages.

**Findings**
- The ranges overlap: the test set is too small to rank the models reliably.
- 149 of the official model's 173 false alarms come from the two largest companies in test: 131 from one honest staffing company with no logo and category values that lean towards fake, and 18 from Novitex. Without these two companies, the official model reaches PR-AUC 0.712.
- On dev, the official model and TF-IDF text only were close to a tie. Dev scores are slightly optimistic, because the best of several settings was picked on the same data.
- Content and writing-style features (`09_content_features_mp`) did not improve the official model.

## How to run
Python 3.12.
```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # for a GPU build of PyTorch, install torch first (pytorch.org)
```

Official model, on CPU, about 4 minutes:
```
python src/preprocess.py    # data/raw/fake_job_postings.csv -> data/processed/postings.parquet
python src/train.py         # -> models/official_mp/model.joblib
python src/evaluate.py      # test metrics and models/official_mp/precision_recall.png
```

Notebooks, run in order (`notebooks/`, suffix `_mp`):

| Notebook | Content |
|---|---|
| `01_data_overview` | EDA |
| `02_preprocessing` | cleaning, features, group split, sentence embeddings (GPU) |
| `03_baseline` | TF-IDF + LR, XGBoost (GPU), embeddings + LR |
| `04_distilbert` | first DistilBERT attempt, deprecated (GPU) |
| `05_distilbert_cv` | DistilBERT, 5-fold and final model (GPU) |
| `06_evaluation` | test-set report for all models (GPU) |
| `07_queries` | scratch queries |
| `08_explain` | SHAP explanations (GPU) |
| `09_content_features` | content and writing-style features experiment |

The other notebooks (`_dd`, `_si`, `01_eda_unified`) hold the teammates' EDA and preprocessing.

## Project structure
```
data/            raw and processed data (git-ignored)
notebooks/       EDA and experiments
src/             preprocess.py, train.py, evaluate.py (official model)
models/          saved models (git-ignored)
documentation/   diagrams
requirements.txt
```
