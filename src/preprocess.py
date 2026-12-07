import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import radius_neighbors_graph

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "fake_job_postings.csv"
OUT_PATH = ROOT / "data" / "processed" / "postings.parquet"

SEED = 42
TARGET = "fraudulent"
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
BINARY_COLS = ["telecommuting", "has_company_logo", "has_questions"]
CAT_COLS = ["employment_type", "required_experience", "required_education",
            "industry", "function", "country", "state"]
FLAG_COLS = {
    "has_company_profile": "company_profile",
    "has_description": "description",
    "has_requirements": "requirements",
    "has_benefits": "benefits",
    "has_salary": "salary_range",
    "has_department": "department",
    "has_employment_type": "employment_type",
    "has_required_experience": "required_experience",
    "has_required_education": "required_education",
    "has_industry": "industry",
    "has_function": "function",
}
PLACEHOLDERS = {"url": r"#URL_[0-9a-f]+#", "email": r"#EMAIL_[0-9a-f]+#", "phone": r"#PHONE_[0-9a-f]+#"}
PLACEHOLDER_COLS = [f"{name}_per_100_words" for name in PLACEHOLDERS]
LEN_COLS = [f"{col}_words_log" for col in TEXT_COLS]

LANG_MIN_PROB = 0.90
LANG_MIN_CHARS = 50

BERT_INFO = {"employment_type": "employment", "industry": "industry", "function": "function"}
BERT_FIELDS = {"title": ("title", 20), "company_profile": ("company", 60),
               "description": ("description", 200), "requirements": ("requirements", 100)}

MIN_SHARED_LETTERS = 100
NEAR_COPY_SIMILARITY = 0.9
N_FOLDS = 20
SPLIT_FOLDS = {"train": 14, "val": 3, "test": 3}


def clean_text(text):
    if pd.isna(text):
        return ""
    text = html.unescape(html.unescape(str(text)))
    for name, pattern in PLACEHOLDERS.items():
        text = re.sub(pattern, f" {name}token ", text)
    text = re.sub(r"([a-z])([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([.!?:;,)])(?!Net\b)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def text_key(df):
    return df[TEXT_COLS].apply(lambda col: col.map(clean_text)).agg(" ".join, axis=1).str.lower()


def remove_duplicates(df):
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "job_id"])
    key = text_key(df)
    assert (df.groupby(key)[TARGET].nunique() == 1).all()
    return df[~key.duplicated()].reset_index(drop=True)


def add_raw_features(df):
    for flag, col in FLAG_COLS.items():
        df[flag] = df[col].fillna("").str.strip().ne("").astype(int)
    raw_text = df[TEXT_COLS].fillna("").agg(" ".join, axis=1)
    n_words = raw_text.str.split().str.len().clip(lower=1)
    for name, pattern in PLACEHOLDERS.items():
        df[f"{name}_per_100_words"] = raw_text.str.count(pattern) / n_words * 100
    return df


def detect_language(text):
    if len(text) < LANG_MIN_CHARS:
        return "unknown", 0.0
    try:
        best = detect_langs(text)[0]
        return best.lang, best.prob
    except LangDetectException:
        return "unknown", 0.0


def drop_non_english(df):
    DetectorFactory.seed = 0
    detected = (df["title"] + " " + df["description"]).str.strip().map(detect_language)
    language, prob = detected.str[0], detected.str[1]
    non_english = language.ne("en") & language.ne("unknown") & prob.ge(LANG_MIN_PROB)
    return df[~non_english].reset_index(drop=True)


def add_clean_features(df):
    for col in TEXT_COLS:
        df[f"{col}_words_log"] = np.log1p(df[col].str.split().str.len())
    parts = df["location"].fillna("").str.split(",", expand=True)
    df["country"] = parts[0].str.strip()
    df["state"] = parts[1].str.strip() if 1 in parts else ""
    for col in CAT_COLS:
        df[col] = df[col].fillna("").str.strip().replace("", "missing")
    return df


def bert_text(row):
    parts = [f"logo: {'yes' if row['has_company_logo'] else 'no'}"]
    for col, label in BERT_INFO.items():
        parts.append(f"{label}: {'none' if row[col] == 'missing' else row[col]}")
    for col, (label, max_words) in BERT_FIELDS.items():
        words = row[col].split()[:max_words]
        parts.append(f"{label}: {' '.join(words) if words else 'none'}")
    return " [SEP] ".join(parts)


def letters_key(text):
    return re.sub(r"[^a-z]+", "", text.lower())


def link_groups(keys_list):
    parent = np.arange(len(keys_list[0]))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in keys_list:
        for rows in pd.Series(keys).loc[lambda s: s != ""].groupby(lambda i: keys[i]).groups.values():
            root = find(rows[0])
            for r in rows[1:]:
                parent[find(r)] = root
    return np.array([find(i) for i in range(len(parent))])


def add_groups(df):
    long_enough = lambda s: s.str.len() >= MIN_SHARED_LETTERS
    keys = [
        df["company_profile"].map(letters_key).to_numpy(),
        df["description"].map(letters_key).to_numpy(),
        df["requirements"].map(letters_key).where(long_enough, "").to_numpy(),
        df["benefits"].map(letters_key).where(long_enough, "").to_numpy(),
    ]
    tfidf = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(df["text_tfidf"])
    near_copies = radius_neighbors_graph(tfidf, radius=1 - NEAR_COPY_SIMILARITY, metric="cosine", n_jobs=-1)
    keys.append(connected_components(near_copies, directed=False)[1].astype(str))
    df["group"] = pd.factorize(link_groups(keys))[0]
    return df


def add_split(df):
    fold = np.empty(len(df), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for number, (_, idx) in enumerate(splitter.split(df, df[TARGET], groups=df["group"])):
        fold[idx] = number
    train_end = SPLIT_FOLDS["train"]
    val_end = train_end + SPLIT_FOLDS["val"]
    df["split"] = np.select([fold < train_end, fold < val_end], ["train", "val"], default="test")

    is_dev = (df["split"] != "test").to_numpy()
    dev_rows = np.where(is_dev)[0]
    dev = df[is_dev]
    cv_fold = np.full(len(df), -1)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for number, (_, idx) in enumerate(cv.split(dev, dev[TARGET], groups=dev["group"])):
        cv_fold[dev_rows[idx]] = number
    df["fold"] = cv_fold
    return df


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Raw: {len(df):,} postings, {df[TARGET].sum():,} fake")

    df = remove_duplicates(df)
    df = add_raw_features(df)
    for col in TEXT_COLS:
        df[col] = df[col].map(clean_text)
    df = drop_non_english(df)
    df = add_clean_features(df)
    df["text_tfidf"] = df[TEXT_COLS].agg(" ".join, axis=1).str.lower().str.split().str.join(" ")
    df["text_bert"] = df.apply(bert_text, axis=1)
    df = add_groups(df)
    df = add_split(df)

    assert (df.groupby("group")["split"].nunique() == 1).all()
    feature_cols = BINARY_COLS + list(FLAG_COLS) + PLACEHOLDER_COLS + LEN_COLS + CAT_COLS
    out = df[["job_id", TARGET, "split", "group", "fold"] + feature_cols + ["text_tfidf", "text_bert"]]
    assert out["job_id"].is_unique and not out.isna().any().any()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"Clean: {len(out):,} postings, {out[TARGET].sum():,} fake, {out['group'].nunique():,} groups")
    print(out.groupby("split")[TARGET].agg(postings="size", fake="sum").loc[["train", "val", "test"]])
    print(f"Saved to {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
