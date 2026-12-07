from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "postings.parquet"
MODEL_PATH = ROOT / "models" / "official_mp" / "model.joblib"
FIGURE_PATH = ROOT / "models" / "official_mp" / "precision_recall.png"

SEED = 42
TARGET = "fraudulent"
N_DRAWS = 1000


def group_bootstrap(y, proba, groups):
    group_rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(N_DRAWS):
        pick = np.concatenate([group_rows[i] for i in rng.integers(len(group_rows), size=len(group_rows))])
        scores.append(average_precision_score(y[pick], proba[pick]))
    return np.percentile(scores, [2.5, 97.5])


def main():
    df = pd.read_parquet(DATA_PATH)
    test = df[df["split"] == "test"].reset_index(drop=True)
    saved = joblib.load(MODEL_PATH)

    y = test[TARGET].to_numpy()
    groups = test["group"].to_numpy()
    proba = saved["model"].predict_proba(test)[:, 1]
    flagged = proba >= saved["threshold"]
    low, high = group_bootstrap(y, proba, groups)

    print(f"Test: {len(test):,} postings, {y.sum()} fake, cut-off {saved['threshold']:.3f}")
    print(f"PR-AUC    {average_precision_score(y, proba):.3f} (95% range {low:.2f}-{high:.2f}, group bootstrap)")
    print(f"ROC-AUC   {roc_auc_score(y, proba):.3f}")
    print(f"Precision {precision_score(y, flagged):.3f}  Recall {recall_score(y, flagged):.3f}  "
          f"F1 {f1_score(y, flagged):.3f}")
    print(pd.DataFrame(confusion_matrix(y, flagged), index=["actual real", "actual fake"],
                       columns=["predicted real", "predicted fake"]))

    largest = test["group"].value_counts().head(2).index
    in_largest = test["group"].isin(largest).to_numpy()
    false_alarms = flagged & (y == 0)
    print(f"False alarms in the two largest companies: {(false_alarms & in_largest).sum()} of {false_alarms.sum()}")
    print(f"PR-AUC without them: {average_precision_score(y[~in_largest], proba[~in_largest]):.3f}")

    fake = y == 1
    campaigns = pd.Series(flagged[fake]).groupby(groups[fake]).any()
    print(f"Scam campaigns with at least one posting flagged: {campaigns.sum()} of {len(campaigns)}")

    precision, recall, _ = precision_recall_curve(y, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.scatter(recall_score(y, flagged), precision_score(y, flagged), color="red", label="cut-off")
    ax.set_xlabel("Recall (fakes caught)")
    ax.set_ylabel("Precision (alarms correct)")
    ax.set_title("Official model, test set")
    ax.legend()
    fig.savefig(FIGURE_PATH, dpi=120, bbox_inches="tight")
    print(f"Saved {FIGURE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
