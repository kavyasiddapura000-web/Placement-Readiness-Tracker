"""Machine Learning Placement Readiness Pipeline using Pandas & Scikit-learn RandomForestClassifier."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "readiness_rf.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

FEATURE_COLUMNS = [
    "aptitude_score",
    "coding_score",
    "resume_score",
    "communication_score",
    "mock_interview_score",
    "attendance",
    "cgpa",
    "core_cs_score",
    "projects_count",
]

FEATURE_LABELS = {
    "aptitude_score": "Aptitude & Quant",
    "coding_score": "Coding & DSA",
    "resume_score": "Resume ATS",
    "communication_score": "Communication",
    "mock_interview_score": "Mock Interviews",
    "attendance": "Attendance",
    "cgpa": "Academic CGPA",
    "core_cs_score": "Core CS Fundamentals",
    "projects_count": "Projects Built",
}

CLASS_LABELS = {
    0: "Needs Support",
    1: "Moderate Prep",
    2: "Placement Ready",
}


def generate_training_dataframe(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic historical placement dataset processed with Pandas."""
    rng = np.random.default_rng(seed)

    # Mix of struggling, developing, and high-performing student cohorts
    latent_skill = rng.normal(loc=68.0, scale=15.5, size=n_samples)
    latent_skill = np.clip(latent_skill, 28.0, 96.0)

    aptitude = np.clip(latent_skill + rng.normal(0, 8.5, n_samples), 20, 99)
    coding = np.clip(latent_skill + rng.normal(-1.5, 11.0, n_samples), 18, 99)
    resume = np.clip(latent_skill + rng.normal(2.0, 9.0, n_samples), 25, 99)
    communication = np.clip(latent_skill + rng.normal(0.5, 10.0, n_samples), 22, 99)
    mock_interview = np.clip(0.45 * coding + 0.35 * communication + 0.2 * aptitude + rng.normal(0, 7.0, n_samples), 18, 99)
    attendance = np.clip(latent_skill * 0.65 + 32.0 + rng.normal(0, 6.5, n_samples), 45, 100)
    cgpa = np.clip(5.3 + (latent_skill / 100.0) * 4.1 + rng.normal(0, 0.45, n_samples), 5.0, 9.8)
    core_cs = np.clip(0.55 * coding + 0.45 * aptitude + rng.normal(0, 7.5, n_samples), 20, 99)
    projects = np.clip(np.round((latent_skill - 30.0) / 14.0 + rng.normal(0, 0.8, n_samples)), 0, 6).astype(int)

    df = pd.DataFrame(
        {
            "aptitude_score": np.round(aptitude, 1),
            "coding_score": np.round(coding, 1),
            "resume_score": np.round(resume, 1),
            "communication_score": np.round(communication, 1),
            "mock_interview_score": np.round(mock_interview, 1),
            "attendance": np.round(attendance, 1),
            "cgpa": np.round(cgpa, 2),
            "core_cs_score": np.round(core_cs, 1),
            "projects_count": projects,
        }
    )

    # Composite historical placement outcome index with realistic hiring gatekeepers
    composite = (
        0.20 * df["aptitude_score"]
        + 0.26 * df["coding_score"]
        + 0.12 * df["resume_score"]
        + 0.14 * df["communication_score"]
        + 0.18 * df["mock_interview_score"]
        + 0.05 * df["attendance"]
        + 0.05 * df["core_cs_score"]
        + rng.normal(0, 2.2, n_samples)
    )

    # Gatekeeper penalty: very low coding or mock interview or CGPA < 6.5 caps readiness
    gate_fail = (df["coding_score"] < 48) | (df["mock_interview_score"] < 46) | (df["cgpa"] < 6.3)
    strong_gate = (df["coding_score"] >= 70) & (df["aptitude_score"] >= 68) & (df["mock_interview_score"] >= 68) & (df["cgpa"] >= 7.2)

    labels = np.where(composite >= 74.5, 2, np.where(composite >= 58.0, 1, 0))
    labels = np.where(gate_fail & (labels == 2), 1, labels)
    labels = np.where((df["coding_score"] < 42) & (df["aptitude_score"] < 52), 0, labels)
    labels = np.where(strong_gate & (composite >= 72.0), 2, labels)

    df["readiness_class"] = labels
    return df


def train_and_save_model() -> dict[str, Any]:
    """Train RandomForestClassifier on Pandas DataFrame and persist artifacts."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = generate_training_dataframe(n_samples=850, seed=42)

    X = df[FEATURE_COLUMNS].copy()
    y = df["readiness_class"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=180,
        max_depth=9,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist()
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=[CLASS_LABELS[0], CLASS_LABELS[1], CLASS_LABELS[2]],
        output_dict=True,
        zero_division=0,
    )

    importances = [
        {
            "feature": col,
            "label": FEATURE_LABELS[col],
            "importance": round(float(imp) * 100, 1),
        }
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    metrics = {
        "algorithm": "RandomForestClassifier (Scikit-learn)",
        "n_estimators": 180,
        "max_depth": 9,
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(acc * 100, 1),
        "macro_f1": round(f1 * 100, 1),
        "confusion_matrix": cm,
        "class_labels": [CLASS_LABELS[0], CLASS_LABELS[1], CLASS_LABELS[2]],
        "classification_report": {
            label: {
                "precision": round(report[label]["precision"] * 100, 1),
                "recall": round(report[label]["recall"] * 100, 1),
                "f1": round(report[label]["f1-score"] * 100, 1),
                "support": int(report[label]["support"]),
            }
            for label in [CLASS_LABELS[0], CLASS_LABELS[1], CLASS_LABELS[2]]
        },
        "feature_importances": importances,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    joblib.dump(clf, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def load_model_and_metrics() -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Load persisted RandomForest model & metrics, training first if missing."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        metrics = train_and_save_model()
    else:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    clf = joblib.load(MODEL_PATH)
    return clf, metrics


def predict_student_readiness(student: dict[str, Any]) -> dict[str, Any]:
    """Predict placement readiness for one student dictionary using Pandas + RandomForest."""
    clf, _ = load_model_and_metrics()
    row_df = pd.DataFrame([{col: float(student[col]) for col in FEATURE_COLUMNS}])

    pred_class = int(clf.predict(row_df)[0])
    probs = clf.predict_proba(row_df)[0]

    # Map class probabilities safely using clf.classes_
    class_prob_map = {int(c): float(p) for c, p in zip(clf.classes_, probs)}
    p_risk = class_prob_map.get(0, 0.0)
    p_mod = class_prob_map.get(1, 0.0)
    p_ready = class_prob_map.get(2, 0.0)

    # Smooth readiness index (0-100) derived from RF class probabilities
    readiness_score = round((p_ready * 100.0) + (p_mod * 56.0) + (p_risk * 18.0), 1)
    readiness_score = min(98.0, max(12.0, readiness_score))

    return {
        "predicted_class": pred_class,
        "predicted_label": CLASS_LABELS[pred_class],
        "readiness_score": readiness_score,
        "confidence": round(float(max(probs)) * 100, 1),
        "probabilities": {
            "Placement Ready": round(p_ready * 100, 1),
            "Moderate Prep": round(p_mod * 100, 1),
            "Needs Support": round(p_risk * 100, 1),
        },
    }


def predict_cohort_dataframe(students: list[dict[str, Any]]) -> pd.DataFrame:
    """Batch-predict placement readiness for all students via Pandas DataFrame."""
    if not students:
        return pd.DataFrame()

    clf, _ = load_model_and_metrics()
    df = pd.DataFrame(students)
    X = df[FEATURE_COLUMNS].astype(float)

    preds = clf.predict(X)
    probs = clf.predict_proba(X)

    class_indices = {int(c): idx for idx, c in enumerate(clf.classes_)}
    p_risk = probs[:, class_indices[0]] if 0 in class_indices else np.zeros(len(df))
    p_mod = probs[:, class_indices[1]] if 1 in class_indices else np.zeros(len(df))
    p_ready = probs[:, class_indices[2]] if 2 in class_indices else np.zeros(len(df))

    readiness_scores = np.clip(np.round((p_ready * 100.0) + (p_mod * 56.0) + (p_risk * 18.0), 1), 12.0, 98.0)

    df["predicted_class"] = preds.astype(int)
    df["predicted_label"] = [CLASS_LABELS[int(c)] for c in preds]
    df["readiness_score"] = readiness_scores
    df["ready_prob"] = np.round(p_ready * 100, 1)
    df["confidence"] = np.round(np.max(probs, axis=1) * 100, 1)
    return df
