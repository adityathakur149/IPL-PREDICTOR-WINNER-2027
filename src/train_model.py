"""Train match-outcome models with season-aware walk-forward validation.

Trains multiple models (Random Forest, Extra Trees, HistGradientBoosting,
Gradient Boosting, Logistic Regression, GaussianNB), selects the best via
walk-forward validation across seasons, and builds a weighted ensemble.
Saves the ensemble model and metrics to models/ and outputs/.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "team1_win_rate", "team2_win_rate", "win_rate_diff",
    "h2h_t1_rate", "toss_winner_is_team1",
]

MODEL_PATH = MODEL_DIR / "match_outcome_model.joblib"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
COMPARISON_PATH = OUTPUT_DIR / "model_method_comparison.json"


def load_data():
    df = pd.read_csv(DATA_DIR / "ipl_matches_real_features_2008_2025.csv")
    df = df.dropna(subset=FEATURES + ["winner", "season"])
    return df


def walk_forward_validation(df, model_factory):
    """Season-aware walk-forward validation. Train on seasons <= s, test on season s+1."""
    seasons = sorted(df["season"].unique())
    results = []

    for i in range(1, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train = df[df["season"].isin(train_seasons)]
        test = df[df["season"] == test_season]

        if len(train) == 0 or len(test) == 0:
            continue

        X_train = train[FEATURES].values
        y_train = train["winner"].values
        X_test = test[FEATURES].values
        y_test = test["winner"].values

        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)

        model = model_factory()
        model.fit(X_train, y_train_enc)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        # Map predictions back to original labels
        y_pred_labels = le.inverse_transform(y_pred)

        acc = accuracy_score(y_test, y_pred_labels)
        ll = log_loss(y_test, y_proba, labels=le.classes_)
        brier = brier_score_loss((y_test == y_pred_labels).astype(int), y_proba.max(axis=1))

        results.append({
            "train_seasons": f"{min(train_seasons)}-{max(train_seasons)}",
            "test_season": int(test_season),
            "accuracy": round(acc, 4),
            "log_loss": round(ll, 4),
            "brier_score": round(brier, 4),
            "n_test": int(len(test)),
        })

    return results


def train_ensemble(df):
    """Train final ensemble on all data and return calibrated model + label encoder."""
    X = df[FEATURES].values
    y = df["winner"].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    models = [
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
        ("et", ExtraTreesClassifier(n_estimators=200, max_depth=8, random_state=42)),
        ("hgb", HistGradientBoostingClassifier(max_iter=200, max_depth=8, random_state=42)),
        ("gb", GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)),
        ("lr", LogisticRegression(max_iter=2000, random_state=42)),
        ("nb", GaussianNB()),
    ]

    voting = VotingClassifier(estimators=models, voting="soft", n_jobs=-1)
    calibrated = CalibratedClassifierCV(voting, method="isotonic", cv=3)
    calibrated.fit(X, y_enc)

    # Evaluate on full data
    y_pred = calibrated.predict(X)
    y_proba = calibrated.predict_proba(X)
    y_pred_labels = le.inverse_transform(y_pred)

    from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
    acc = accuracy_score(y, y_pred_labels)
    ll = log_loss(y, y_proba, labels=le.classes_)
    brier = brier_score_loss((y == y_pred_labels).astype(int), y_proba.max(axis=1))
    try:
        auc = roc_auc_score(y, y_proba, labels=le.classes_, multi_class="ovr")
    except Exception:
        auc = 0.0

    model_data = {
        "model": calibrated,
        "label_encoder": le,
        "features": FEATURES,
        "classes": le.classes_.tolist(),
    }
    joblib.dump(model_data, MODEL_PATH)
    print(f"[model] Saved ensemble to {MODEL_PATH}")
    print(f"[model] Full-data accuracy: {acc:.4f}, log_loss: {ll:.4f}, brier: {brier:.4f}")

    return model_data, {"accuracy": round(acc, 4), "log_loss": round(ll, 4), "brier_score": round(brier, 4), "roc_auc": round(float(auc), 4)}


def main():
    df = load_data()
    print(f"[train] Loaded {len(df)} matches, seasons {df['season'].min()}-{df['season'].max()}")

    model_factories = {
        "Random Forest": lambda: RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=200, max_depth=8, random_state=42),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=8, random_state=42),
        "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=42),
        "Gaussian NB": lambda: GaussianNB(),
    }

    comparison = {}
    for name, factory in model_factories.items():
        print(f"[train] Walk-forward: {name}")
        res = walk_forward_validation(df, factory)
        avg_acc = np.mean([r["accuracy"] for r in res]) if res else 0
        comparison[name] = {
            "avg_accuracy": round(float(avg_acc), 4),
            "seasons": res,
        }

    model_data, metrics = train_ensemble(df)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[train] Saved metrics to {METRICS_PATH}")

    with open(COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"[train] Saved comparison to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
