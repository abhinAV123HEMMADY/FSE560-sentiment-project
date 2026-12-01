"""
FSE 560 Term Project - Program 1: AI model (Multilayer Perceptron)
Topic T2: Sentiment analysis of IMDb movie reviews
Author: Abhinav Hemmady (ASU ID 1228285257)

What this program does
----------------------
1. Loads the IMDb Large Movie Review dataset (50,000 labeled reviews).
2. Cleans the text and turns each review into a TF-IDF vector
   (top 10,000 unigrams + bigrams).
3. Trains a Multilayer Perceptron (MLP):
       input(10,000) -> Dense(256, ReLU) -> Dropout -> Dense(64, ReLU) -> Dense(1, sigmoid)
   with binary cross-entropy loss, the Adam optimizer, mini-batches of 64
   and early stopping on a 20% validation split.
4. Tunes hidden size, dropout and learning rate by validation F1.
5. Runs ablation studies (features, n-grams, depth, dropout) and two classic
   baselines (Naive Bayes, logistic regression).
6. Evaluates the final model on the full held-out test set and on a fixed
   random sample of 1,000 test reviews that the AI aggregator program
   (aggregator_app.py) is also scored on, and measures execution time.
7. Writes every number to results/mlp_results.json.

Data
----
Either file works (pass it with --data):
  * Kaggle "IMDB Dataset of 50K Movie Reviews": IMDB Dataset.csv (columns review, sentiment)
  * npm package "imdb-data": reviews.json (fields t = text, s = 0/1)

Run
---
  pip install tensorflow scikit-learn pandas numpy joblib
  python mlp_sentiment.py --data data/reviews.json            # full run (tuning + ablations)
  python mlp_sentiment.py --data data/reviews.json --quick    # final model only
  python mlp_sentiment.py --predict "What a wonderful film!"  # use the saved model
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SEED = 42
RESULTS_DIR = "results"
MODEL_DIR = "models"
SHARED_SAMPLE_SIZE = 1000


# ---------------------------------------------------------------------------
# 1. Data loading, cleaning and splitting (identical logic in aggregator_app.py)
# ---------------------------------------------------------------------------
def load_imdb(path):
    """Return a DataFrame with columns text (str) and label (0 = negative, 1 = positive)."""
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        df = pd.DataFrame({"text": [r["t"] for r in raw], "label": [int(r["s"]) for r in raw]})
    else:
        raw = pd.read_csv(path)
        df = pd.DataFrame({
            "text": raw["review"].astype(str),
            "label": (raw["sentiment"].str.lower() == "positive").astype(int),
        })
    # The 50K release contains a few hundred exact duplicates; drop them so no
    # review can appear in both the training and the test set.
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df


def split_imdb(df):
    """Stratified 50/50 train/test split (mirrors the official 25k/25k design)."""
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.5, stratify=df["label"], random_state=SEED)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def shared_sample(test_df, n=SHARED_SAMPLE_SIZE):
    """The fixed random test sample both programs are compared on."""
    return test_df.sample(n=n, random_state=SEED).reset_index(drop=True)


_TAG = re.compile(r"<[^>]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9' ]+")


def clean_text(text):
    """Lowercase, strip HTML tags (IMDb uses <br />) and punctuation.
    Apostrophes are kept so negations such as "didn't" survive."""
    text = _TAG.sub(" ", text.lower())
    text = _NON_ALNUM.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 2. Feature extraction
# ---------------------------------------------------------------------------
def make_vectorizer(kind="tfidf", max_features=10000, ngram_max=2):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    common = dict(max_features=max_features, ngram_range=(1, ngram_max), min_df=2,
                  token_pattern=r"(?u)\b[\w']+\b")
    if kind == "tfidf":
        # sublinear_tf: use 1 + log(tf), so a word repeated 20 times does not dominate.
        return TfidfVectorizer(sublinear_tf=True, **common)
    if kind == "bow":
        return CountVectorizer(binary=True, **common)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# 3. The MLP
# ---------------------------------------------------------------------------
def set_seeds():
    import tensorflow as tf
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    import random
    random.seed(SEED)


def build_mlp(input_dim, hidden=(256, 64), dropout=0.3, lr=1e-3):
    """input -> Dense(h1, ReLU) -> Dropout -> [Dense(h2, ReLU)] -> Dense(1, sigmoid)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(input_dim,), name="tfidf_vector")
    x = inputs
    for i, units in enumerate(hidden):
        x = layers.Dense(units, activation="relu", name=f"hidden_{i + 1}")(x)
        if i == 0 and dropout > 0:
            x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_positive")(x)
    model = keras.Model(inputs, outputs, name="sentiment_mlp")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return model


class SparseBatches:
    """Feeds a scipy sparse matrix to Keras one dense mini-batch at a time,
    so the 10,000-wide matrix never has to be materialised in memory."""

    def __new__(cls, X, y, batch_size=64, shuffle=True):
        from tensorflow import keras

        class _Seq(keras.utils.PyDataset):
            def __init__(self):
                super().__init__()
                self.X, self.y, self.bs, self.shuffle = X, y, batch_size, shuffle
                self.idx = np.arange(X.shape[0])
                self.rng = np.random.default_rng(SEED)
                if shuffle:
                    self.rng.shuffle(self.idx)

            def __len__(self):
                return int(np.ceil(len(self.idx) / self.bs))

            def __getitem__(self, i):
                b = self.idx[i * self.bs:(i + 1) * self.bs]
                xb = self.X[b].toarray().astype(np.float32)
                return (xb, self.y[b].astype(np.float32)) if self.y is not None else xb

            def on_epoch_end(self):
                if self.shuffle:
                    self.rng.shuffle(self.idx)

        return _Seq()


def predict_proba(model, X, batch_size=1024):
    out = []
    for i in range(0, X.shape[0], batch_size):
        out.append(model(X[i:i + batch_size].toarray().astype(np.float32), training=False).numpy().ravel())
    return np.concatenate(out)


def train_mlp(X_tr, y_tr, X_val, y_val, hidden=(256, 64), dropout=0.3, lr=1e-3,
              batch_size=64, max_epochs=15, patience=2, verbose=0):
    """Train with early stopping on validation loss; returns model, history, seconds."""
    from tensorflow import keras
    set_seeds()
    model = build_mlp(X_tr.shape[1], hidden, dropout, lr)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    val = (X_val.toarray().astype(np.float32), y_val.astype(np.float32))
    t0 = time.perf_counter()
    hist = model.fit(SparseBatches(X_tr, y_tr, batch_size), validation_data=val,
                     epochs=max_epochs, callbacks=[stop], verbose=verbose)
    secs = time.perf_counter() - t0
    return model, hist.history, secs


# ---------------------------------------------------------------------------
# 4. Metrics
# ---------------------------------------------------------------------------
def metrics(y_true, p, threshold=0.5):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def time_inference(model, vec, texts, n_single=200):
    """Latency = one raw review in, one label out (cleaning + vectorising + MLP).
    Throughput = whole list processed in batches."""
    singles = []
    for t in texts[:n_single]:
        t0 = time.perf_counter()
        x = vec.transform([clean_text(t)])
        model(x.toarray().astype(np.float32), training=False)
        singles.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    X = vec.transform([clean_text(t) for t in texts])
    predict_proba(model, X)
    batch_secs = time.perf_counter() - t0
    return {
        "latency_ms_median": float(np.median(singles) * 1000),
        "latency_ms_p95": float(np.percentile(singles, 95) * 1000),
        "batch_seconds": float(batch_secs),
        "throughput_reviews_per_s": float(len(texts) / batch_secs),
        "n_reviews_timed": len(texts),
    }


# ---------------------------------------------------------------------------
# 5. Experiments
# ---------------------------------------------------------------------------
def run(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    import joblib

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    results = {"config": {}, "data": {}}

    df = load_imdb(args.data)
    train_df, test_df = split_imdb(df)
    sample_df = shared_sample(test_df)
    results["data"] = {
        "reviews_after_dedup": len(df), "train": len(train_df), "test": len(test_df),
        "train_positive_share": float(train_df.label.mean()),
        "test_positive_share": float(test_df.label.mean()),
        "shared_sample": len(sample_df),
        "mean_words_per_review": float(df.text.str.split().str.len().mean()),
        "median_words_per_review": float(df.text.str.split().str.len().median()),
    }
    print("Data:", results["data"])

    t0 = time.perf_counter()
    tr_clean = [clean_text(t) for t in train_df.text]
    te_clean = [clean_text(t) for t in test_df.text]
    results["data"]["cleaning_seconds"] = time.perf_counter() - t0

    # Hold out 20% of the training set for validation (early stopping + tuning).
    idx_tr, idx_val = train_test_split(np.arange(len(train_df)), test_size=0.2,
                                       stratify=train_df.label, random_state=SEED)
    y_train_all = train_df.label.values
    y_tr, y_val, y_te = y_train_all[idx_tr], y_train_all[idx_val], test_df.label.values

    def featurize(kind="tfidf", max_features=10000, ngram_max=2):
        vec = make_vectorizer(kind, max_features, ngram_max)
        t0 = time.perf_counter()
        X_tr = vec.fit_transform([tr_clean[i] for i in idx_tr])
        fit_s = time.perf_counter() - t0
        X_val = vec.transform([tr_clean[i] for i in idx_val])
        return vec, X_tr, X_val, fit_s

    vec, X_tr, X_val, vec_secs = featurize()

    # ---- 5a. Hyper-parameter search (validation F1) ----
    tuning = []
    if not args.quick:
        for h1 in (128, 256, 512):
            for dr in (0.2, 0.3, 0.5):
                m, hist, secs = train_mlp(X_tr, y_tr, X_val, y_val, hidden=(h1, 64), dropout=dr, lr=1e-3)
                f1 = metrics(y_val, predict_proba(m, X_val))["f1"]
                tuning.append({"hidden1": h1, "dropout": dr, "lr": 1e-3, "val_f1": f1,
                               "epochs": len(hist["loss"]), "train_seconds": secs})
                print("tune", tuning[-1])
        best = max(tuning, key=lambda r: r["val_f1"])
        for lr in (3e-4,):
            m, hist, secs = train_mlp(X_tr, y_tr, X_val, y_val, hidden=(best["hidden1"], 64),
                                      dropout=best["dropout"], lr=lr)
            f1 = metrics(y_val, predict_proba(m, X_val))["f1"]
            tuning.append({"hidden1": best["hidden1"], "dropout": best["dropout"], "lr": lr,
                           "val_f1": f1, "epochs": len(hist["loss"]), "train_seconds": secs})
            print("tune", tuning[-1])
        best = max(tuning, key=lambda r: r["val_f1"])
    else:
        best = {"hidden1": 256, "dropout": 0.3, "lr": 1e-3}
    results["tuning"] = tuning
    results["config"] = {"features": "tfidf", "max_features": 10000, "ngram_range": [1, 2],
                         "hidden": [best["hidden1"], 64], "dropout": best["dropout"],
                         "learning_rate": best["lr"], "batch_size": 64, "optimizer": "Adam",
                         "loss": "binary_crossentropy", "early_stopping_patience": 2,
                         "validation_fraction": 0.2}
    print("Chosen config:", results["config"])

    # ---- 5b. Final model ----
    model, hist, train_secs = train_mlp(X_tr, y_tr, X_val, y_val, hidden=(best["hidden1"], 64),
                                        dropout=best["dropout"], lr=best["lr"], verbose=2)
    results["training"] = {"seconds": train_secs, "vectorizer_fit_seconds": vec_secs,
                           "epochs_run": len(hist["loss"]),
                           "best_epoch": int(np.argmin(hist["val_loss"]) + 1),
                           "history": {k: [float(v) for v in vals] for k, vals in hist.items()},
                           "parameters": int(model.count_params())}
    X_te = vec.transform(te_clean)
    p_te = predict_proba(model, X_te)
    results["test_full"] = metrics(y_te, p_te)
    print("Full test set:", results["test_full"])

    # Same rows, same order as shared_sample(): positions inside test_df.
    s_idx = test_df.sample(n=SHARED_SAMPLE_SIZE, random_state=SEED).index.values
    assert (test_df.text.values[s_idx] == sample_df.text.values).all()
    results["test_shared_sample"] = metrics(y_te[s_idx], p_te[s_idx])
    print("Shared 1,000-review sample:", results["test_shared_sample"])
    results["timing"] = time_inference(model, vec, list(sample_df.text))
    print("Timing:", results["timing"])

    model.save(os.path.join(MODEL_DIR, "sentiment_mlp.keras"))
    joblib.dump(vec, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    pd.DataFrame({"text": sample_df.text, "label": sample_df.label,
                  "p_mlp": p_te[s_idx]}).to_csv(os.path.join(RESULTS_DIR, "mlp_shared_sample_predictions.csv"), index=False)

    # ---- 5c. Ablations + baselines (scored on the full test set) ----
    ablations = []

    def ablate(name, kind="tfidf", max_features=10000, ngram_max=2, hidden=None, dropout=None):
        v, Xa_tr, Xa_val, _ = featurize(kind, max_features, ngram_max)
        m, h, secs = train_mlp(Xa_tr, y_tr, Xa_val, y_val,
                               hidden=hidden or (best["hidden1"], 64),
                               dropout=best["dropout"] if dropout is None else dropout, lr=best["lr"])
        r = metrics(y_te, predict_proba(m, v.transform(te_clean)))
        r.update({"name": name, "train_seconds": secs, "epochs": len(h["loss"])})
        ablations.append(r)
        print("ablation", name, round(r["accuracy"], 4), round(r["f1"], 4))

    if not args.quick:
        ablate("Binary bag-of-words instead of TF-IDF", kind="bow")
        ablate("Unigrams only (no bigrams)", ngram_max=1)
        ablate("2,000 features instead of 10,000", max_features=2000)
        ablate("One hidden layer (no 64-unit layer)", hidden=(best["hidden1"],))
        ablate("No dropout", dropout=0.0)

        for name, clf in [("Baseline: Multinomial Naive Bayes (course project 1 style)", MultinomialNB()),
                          ("Baseline: Logistic regression", LogisticRegression(max_iter=2000, C=4.0))]:
            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr)
            secs = time.perf_counter() - t0
            r = metrics(y_te, clf.predict_proba(X_te)[:, 1])
            r.update({"name": name, "train_seconds": secs, "epochs": None})
            ablations.append(r)
            print("baseline", name, round(r["accuracy"], 4))
    results["ablations"] = ablations

    # A few hand-written probes that show what bag-of-n-gram features miss.
    probes = ["I absolutely loved this movie! It was fantastic.",
              "It was a terrible film. I hated it.",
              "Not bad at all, actually.",
              "I expected to hate it, but it won me over completely.",
              "Oh great, another two hours of my life I will never get back."]
    pv = predict_proba(model, vec.transform([clean_text(t) for t in probes]))
    results["probes"] = [{"text": t, "p_positive": float(p)} for t, p in zip(probes, pv)]

    with open(os.path.join(RESULTS_DIR, "mlp_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/mlp_results.json")


def predict_cli(text):
    import joblib
    from tensorflow import keras
    model = keras.models.load_model(os.path.join(MODEL_DIR, "sentiment_mlp.keras"))
    vec = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    p = float(predict_proba(model, vec.transform([clean_text(text)]))[0])
    print(f"{'positive' if p >= 0.5 else 'negative'} (P(positive) = {p:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TF-IDF + MLP sentiment classifier for IMDb reviews")
    ap.add_argument("--data", default="data/reviews.json", help="IMDB Dataset.csv or reviews.json")
    ap.add_argument("--quick", action="store_true", help="skip tuning and ablations")
    ap.add_argument("--predict", help="classify one review with the saved model")
    a = ap.parse_args()
    if a.predict:
        predict_cli(a.predict)
    else:
        run(a)
