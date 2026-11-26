"""
train_model.py
Weather Classification System — Model Training, Evaluation & Serialization

Preserves the exact preprocessing, categorical mappings, feature order,
train-test split, and Logistic Regression configuration from
Weather_Classification_Logistic_Regression_model.ipynb.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "weather_classification_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
IMAGES_DIR = os.path.join(BASE_DIR, "static", "images")

FEATURES = [
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Precipitation (%)",
    "Cloud Cover",
    "Atmospheric Pressure",
    "UV Index",
    "Season",
    "Visibility (km)",
    "Location",
]

CATEGORICAL_MAPPINGS = {
    "Cloud Cover": {"partly cloudy": 0, "clear": 1, "overcast": 2, "cloudy": 3},
    "Location": {"inland": 0, "mountain": 1, "coastal": 2},
    "Season": {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3},
}

TARGET_MAPPING = {"Rainy": 0, "Cloudy": 1, "Sunny": 2, "Snowy": 3}
CLASS_NAMES = ["Rainy", "Cloudy", "Sunny", "Snowy"]

FEATURE_META = [
    {"name": "Temperature", "id": "temperature", "type": "number", "unit": "°C", "step": "0.1", "min": -50, "max": 120, "placeholder": "e.g. 22.0"},
    {"name": "Humidity", "id": "humidity", "type": "number", "unit": "%", "step": "1", "min": 0, "max": 120, "placeholder": "e.g. 68"},
    {"name": "Wind Speed", "id": "wind_speed", "type": "number", "unit": "km/h", "step": "0.1", "min": 0, "max": 150, "placeholder": "e.g. 9.5"},
    {"name": "Precipitation (%)", "id": "precipitation", "type": "number", "unit": "%", "step": "0.1", "min": 0, "max": 120, "placeholder": "e.g. 45.0"},
    {"name": "Cloud Cover", "id": "cloud_cover", "type": "select", "unit": "", "options": [("partly cloudy", "Partly Cloudy"), ("clear", "Clear"), ("overcast", "Overcast"), ("cloudy", "Cloudy")]},
    {"name": "Atmospheric Pressure", "id": "pressure", "type": "number", "unit": "hPa", "step": "0.01", "min": 700, "max": 1300, "placeholder": "e.g. 1013.25"},
    {"name": "UV Index", "id": "uv_index", "type": "number", "unit": "0–14", "step": "1", "min": 0, "max": 15, "placeholder": "e.g. 4"},
    {"name": "Season", "id": "season", "type": "select", "unit": "", "options": [("Winter", "Winter"), ("Spring", "Spring"), ("Summer", "Summer"), ("Autumn", "Autumn")]},
    {"name": "Visibility (km)", "id": "visibility", "type": "number", "unit": "km", "step": "0.1", "min": 0, "max": 50, "placeholder": "e.g. 6.0"},
    {"name": "Location", "id": "location", "type": "select", "unit": "", "options": [("inland", "Inland"), ("mountain", "Mountain"), ("coastal", "Coastal")]},
]


def _setup_chart_style():
    """Apply clean, minimal aesthetic to generated Matplotlib charts."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#E2E8F0",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "text.color": "#0F172A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def _generate_confusion_matrix_chart(cm: np.ndarray, output_path: str) -> None:
    """Save a minimal sky-blue confusion matrix heatmap."""
    _setup_chart_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    cmap = sns.light_palette("#0284C7", as_cmap=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=1.5,
        linecolor="#FFFFFF",
        cbar=True,
        cbar_kws={"shrink": 0.82},
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Condition", fontsize=10.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Condition", fontsize=10.5, fontweight="bold", labelpad=10)
    ax.tick_params(axis="both", labelsize=10)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _generate_performance_chart(per_class: dict, output_path: str) -> None:
    """Save grouped bar chart for per-class Precision, Recall, and F1-Score."""
    _setup_chart_style()
    x = np.arange(len(CLASS_NAMES))
    width = 0.24

    precision_vals = [per_class[c]["precision"] * 100 for c in CLASS_NAMES]
    recall_vals = [per_class[c]["recall"] * 100 for c in CLASS_NAMES]
    f1_vals = [per_class[c]["f1_score"] * 100 for c in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=200)
    bars1 = ax.bar(x - width, precision_vals, width, label="Precision", color="#0284C7", zorder=3)
    bars2 = ax.bar(x, recall_vals, width, label="Recall", color="#38BDF8", zorder=3)
    bars3 = ax.bar(x + width, f1_vals, width, label="F1-Score", color="#0B192C", zorder=3)

    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10.5, fontweight="normal")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9.5, bbox_to_anchor=(0, 1.03))

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#334155",
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _generate_class_distribution_chart(class_counts: dict, test_counts: dict, output_path: str) -> None:
    """Save dataset and test-set class distribution bar chart."""
    _setup_chart_style()
    colors = ["#0284C7", "#64748B", "#F59E0B", "#38BDF8"]
    totals = [class_counts[c] for c in CLASS_NAMES]
    test_vals = [test_counts[c] for c in CLASS_NAMES]
    x = np.arange(len(CLASS_NAMES))

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
    bars_total = ax.bar(x - 0.18, totals, 0.34, label="Full Dataset", color=colors, alpha=0.92, zorder=3)
    bars_test = ax.bar(x + 0.18, test_vals, 0.34, label="Test Split (35%)", color="#CBD5E1", zorder=3)

    ax.set_ylim(0, max(totals) * 1.28)
    ax.set_ylabel("Samples", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10.5, fontweight="normal")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5, bbox_to_anchor=(0, 1.03))

    for bar in bars_total:
        h = bar.get_height()
        ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in bars_test:
        h = bar.get_height()
        ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color="#475569")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _extract_sample_presets(raw_df: pd.DataFrame, model: LogisticRegression, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Pick one realistic, correctly predicted test sample per weather class."""
    probs = model.predict_proba(X_test)
    preds = model.predict(X_test)
    presets = {}

    test_raw = raw_df.loc[X_test.index]
    realistic = (
        (test_raw["Temperature"] >= -15) & (test_raw["Temperature"] <= 40) &
        (test_raw["Humidity"] <= 100) & (test_raw["Precipitation (%)"] <= 100) &
        (test_raw["Wind Speed"] <= 35)
    ).values

    for class_idx, class_name in enumerate(CLASS_NAMES):
        mask = (y_test.values == class_idx) & (preds == class_idx) & realistic
        matching_positions = np.where(mask)[0]
        if len(matching_positions) == 0:
            matching_positions = np.where((y_test.values == class_idx) & (preds == class_idx))[0]
        if len(matching_positions) == 0:
            continue
        best_pos = matching_positions[np.argmax(probs[matching_positions, class_idx])]
        orig_idx = X_test.index[best_pos]
        row = raw_df.loc[orig_idx]
        presets[class_name] = {
            "temperature": float(row["Temperature"]),
            "humidity": int(row["Humidity"]),
            "wind_speed": float(row["Wind Speed"]),
            "precipitation": float(row["Precipitation (%)"]),
            "cloud_cover": str(row["Cloud Cover"]),
            "pressure": float(row["Atmospheric Pressure"]),
            "uv_index": int(row["UV Index"]),
            "season": str(row["Season"]),
            "visibility": float(row["Visibility (km)"]),
            "location": str(row["Location"]),
        }
    return presets


def train_and_save() -> dict:
    """Load data, encode categories identically to notebook, train LogisticRegression, evaluate, and save bundle."""
    raw_df = pd.read_csv(DATA_PATH)
    df = raw_df.copy()

    # Exact categorical encodings from Weather_Classification_Logistic_Regression_model.ipynb
    for col, mapping in CATEGORICAL_MAPPINGS.items():
        df[col] = df[col].map(mapping)
    df["Weather Type"] = df["Weather Type"].map(TARGET_MAPPING)

    if df[FEATURES + ["Weather Type"]].isnull().any().any():
        raise ValueError("Dataset contains unmapped or missing values after categorical encoding.")

    X = df[FEATURES]
    y = df["Weather Type"]

    # Exact split and model configuration from notebook
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.35, random_state=4
    )

    model = LogisticRegression(class_weight="balanced", max_iter=100000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, average="macro"))
    recall_macro = float(recall_score(y_test, y_pred, average="macro"))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted"))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted"))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        cls_stats = report[str(idx)]
        per_class[name] = {
            "precision": float(cls_stats["precision"]),
            "recall": float(cls_stats["recall"]),
            "f1_score": float(cls_stats["f1-score"]),
            "support": int(cls_stats["support"]),
        }

    raw_counts = raw_df["Weather Type"].value_counts().to_dict()
    class_distribution = {name: int(raw_counts.get(name, 0)) for name in CLASS_NAMES}

    test_counts_series = y_test.value_counts().to_dict()
    test_class_distribution = {
        name: int(test_counts_series.get(idx, 0)) for idx, name in enumerate(CLASS_NAMES)
    }

    os.makedirs(IMAGES_DIR, exist_ok=True)
    _generate_confusion_matrix_chart(cm, os.path.join(IMAGES_DIR, "confusion_matrix.png"))
    _generate_performance_chart(per_class, os.path.join(IMAGES_DIR, "performance_chart.png"))
    _generate_class_distribution_chart(
        class_distribution,
        test_class_distribution,
        os.path.join(IMAGES_DIR, "class_distribution.png"),
    )

    sample_presets = _extract_sample_presets(raw_df, model, X_test, y_test)

    metrics = {
        "accuracy": accuracy,
        "accuracy_pct": round(accuracy * 100, 2),
        "precision_macro": precision_macro,
        "precision_pct": round(precision_macro * 100, 2),
        "recall_macro": recall_macro,
        "recall_pct": round(recall_macro * 100, 2),
        "f1_macro": f1_macro,
        "f1_pct": round(f1_macro * 100, 2),
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_NAMES,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "num_features": len(FEATURES),
        "num_classes": len(CLASS_NAMES),
        "class_distribution": class_distribution,
        "test_class_distribution": test_class_distribution,
    }

    bundle = {
        "model": model,
        "features": FEATURES,
        "categorical_mappings": CATEGORICAL_MAPPINGS,
        "target_mapping": TARGET_MAPPING,
        "reverse_target_mapping": {v: k for k, v in TARGET_MAPPING.items()},
        "class_names": CLASS_NAMES,
        "feature_meta": FEATURE_META,
        "metrics": metrics,
        "sample_presets": sample_presets,
    }

    joblib.dump(bundle, MODEL_PATH)
    return bundle


if __name__ == "__main__":
    result = train_and_save()
    m = result["metrics"]
    print(f"Saved model bundle to {MODEL_PATH}")
    print(f"Dataset: {m['dataset_size']} rows | Train: {m['train_size']} | Test: {m['test_size']}")
    print(f"Accuracy: {m['accuracy_pct']}% | Precision (Macro): {m['precision_pct']}% | Recall (Macro): {m['recall_pct']}% | F1 (Macro): {m['f1_pct']}%")
    print("Sample presets:", result["sample_presets"])
