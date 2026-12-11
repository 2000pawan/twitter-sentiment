"""Train and evaluate sentiment models; save the best one.

Usage:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import preprocess

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Tweets.csv"
MODELS = ROOT / "models"
LABELS = ["negative", "neutral", "positive"]
SEED = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, usecols=["text", "airline_sentiment"]).dropna()
    df = df.rename(columns={"airline_sentiment": "label"})
    df["clean"] = df["text"].map(preprocess)
    df = df[df["clean"].str.len() > 0]
    return df


def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", clf),
    ])


def main():
    MODELS.mkdir(exist_ok=True)
    df = load_data()
    print(f"Samples: {len(df)}\n{df['label'].value_counts().to_string()}\n")

    # 80/20 stratified split; the test set is untouched until final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED)

    candidates = {
        "ComplementNB": (ComplementNB(), {"clf__alpha": [0.1, 0.3, 1.0]}),
        "LinearSVC": (LinearSVC(class_weight="balanced", random_state=SEED),
                      {"clf__C": [0.1, 0.3, 1.0]}),
        "LogisticRegression": (LogisticRegression(class_weight="balanced", max_iter=2000,
                                                  random_state=SEED),
                               {"clf__C": [1, 3, 10]}),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, best_name, best_cv, best_model = {}, None, -1, None
    for name, (clf, grid) in candidates.items():
        # Model selection uses cross-validated macro-F1 on the TRAIN set only.
        gs = GridSearchCV(make_pipeline(clf), grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        pred = gs.predict(X_test)
        results[name] = {
            "best_params": gs.best_params_,
            "cv_macro_f1": round(gs.best_score_, 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        }
        print(f"{name:20s} cv_f1={gs.best_score_:.4f} test_acc={results[name]['test_accuracy']:.4f} "
              f"test_f1={results[name]['test_macro_f1']:.4f}  {gs.best_params_}")
        if gs.best_score_ > best_cv:
            best_name, best_cv, best_model = name, gs.best_score_, gs.best_estimator_

    # Final evaluation of the selected model on the held-out test set.
    pred = best_model.predict(X_test)
    print(f"\nSelected model: {best_name}\n")
    report_txt = classification_report(y_test, pred, labels=LABELS, digits=3)
    print(report_txt)
    report = classification_report(y_test, pred, labels=LABELS, output_dict=True)
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    print("Confusion matrix (rows=true, cols=pred):", LABELS)
    print(cm)

    joblib.dump(best_model, MODELS / "sentiment_model.joblib")
    metrics = {"selected_model": best_name, "n_train": len(X_train), "n_test": len(X_test),
               "comparison": results, "test_report": report,
               "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()}}
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (MODELS / "classification_report.txt").write_text(f"Model: {best_name}\n\n{report_txt}")

    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(MODELS / "confusion_matrix.png", dpi=130)
    print(f"\nSaved model + metrics to {MODELS}")


if __name__ == "__main__":
    main()
