"""
app.py
Weather Classification System (WeatherAI)
Production-ready Flask backend serving the pre-trained Logistic Regression model.
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "weather-ai-prod-secret-2026")


def _load_bundle() -> dict:
    """Load serialized model bundle; train once only if model.pkl does not exist."""
    if not os.path.exists(MODEL_PATH):
        from train_model import train_and_save
        return train_and_save()
    return joblib.load(MODEL_PATH)


bundle = _load_bundle()
model = bundle["model"]
FEATURES = bundle["features"]
CATEGORICAL_MAPPINGS = bundle["categorical_mappings"]
REVERSE_TARGET_MAPPING = bundle["reverse_target_mapping"]
CLASS_NAMES = bundle["class_names"]
FEATURE_META = bundle["feature_meta"]
METRICS = bundle["metrics"]
SAMPLE_PRESETS = bundle.get("sample_presets", {})

# Case-insensitive lookup tables preserving exact notebook encodings
NORMALIZED_CAT_MAPS = {
    col: {k.strip().lower(): v for k, v in mapping.items()}
    for col, mapping in CATEGORICAL_MAPPINGS.items()
}

WEATHER_VISUALS = {
    "Rainy": {
        "key": "rainy",
        "title": "RAINY",
        "label": "Rainy",
        "emoji": "🌧️",
        "tagline": "High moisture and precipitation signal rain.",
        "accent": "#0284C7",
    },
    "Cloudy": {
        "key": "cloudy",
        "title": "CLOUDY",
        "label": "Cloudy",
        "emoji": "☁️",
        "tagline": "Dense cloud layer with moderate atmospheric conditions.",
        "accent": "#475569",
    },
    "Sunny": {
        "key": "sunny",
        "title": "SUNNY",
        "label": "Sunny",
        "emoji": "☀️",
        "tagline": "Clear skies, higher UV, and warm dry air.",
        "accent": "#D97706",
    },
    "Snowy": {
        "key": "snowy",
        "title": "SNOWY",
        "label": "Snowy",
        "emoji": "❄️",
        "tagline": "Sub-zero or cold temperatures paired with precipitation.",
        "accent": "#0EA5E9",
    },
}

NUMERIC_BOUNDS = {
    "Temperature": (-50.0, 120.0),
    "Humidity": (0.0, 120.0),
    "Wind Speed": (0.0, 150.0),
    "Precipitation (%)": (0.0, 120.0),
    "Atmospheric Pressure": (700.0, 1300.0),
    "UV Index": (0.0, 15.0),
    "Visibility (km)": (0.0, 50.0),
}

DISPLAY_LABELS = {
    "partly cloudy": "Partly Cloudy",
    "clear": "Clear",
    "overcast": "Overcast",
    "cloudy": "Cloudy",
    "inland": "Inland",
    "mountain": "Mountain",
    "coastal": "Coastal",
    "winter": "Winter",
    "spring": "Spring",
    "summer": "Summer",
    "autumn": "Autumn",
}


def _parse_and_validate_inputs(raw_source: dict) -> tuple[dict, dict, list[str]]:
    """
    Validate and encode all 10 input features in exact FEATURES order.
    Returns (encoded_row, display_inputs, errors).
    """
    encoded_row = {}
    display_inputs = {}
    errors = []

    for meta in FEATURE_META:
        feat_name = meta["name"]
        field_id = meta["id"]
        raw_val = raw_source.get(field_id)
        if raw_val is None:
            raw_val = raw_source.get(feat_name)

        val_str = "" if raw_val is None else str(raw_val).strip()

        if val_str == "":
            errors.append(f"Please enter a value for {feat_name}.")
            continue

        if meta["type"] == "select":
            norm_key = val_str.lower()
            cat_map = NORMALIZED_CAT_MAPS[feat_name]
            if norm_key not in cat_map:
                valid_opts = ", ".join(label for _, label in meta["options"])
                errors.append(f"Invalid option '{val_str}' for {feat_name}. Expected one of: {valid_opts}.")
                continue
            encoded_row[feat_name] = cat_map[norm_key]
            display_inputs[field_id] = {
                "label": feat_name,
                "value": DISPLAY_LABELS.get(norm_key, val_str),
                "raw": val_str,
                "unit": "",
            }
        else:
            try:
                num_val = float(val_str)
            except ValueError:
                errors.append(f"{feat_name} must be a valid number.")
                continue

            if np.isnan(num_val) or np.isinf(num_val):
                errors.append(f"{feat_name} must be a finite number.")
                continue

            min_val, max_val = NUMERIC_BOUNDS[feat_name]
            if num_val < min_val or num_val > max_val:
                errors.append(f"{feat_name} must be between {min_val:g} and {max_val:g} {meta['unit']}.")
                continue

            encoded_row[feat_name] = num_val
            formatted = f"{int(num_val)}" if meta["step"] == "1" and num_val.is_integer() else f"{num_val:g}"
            display_inputs[field_id] = {
                "label": feat_name,
                "value": formatted,
                "raw": val_str,
                "unit": meta["unit"],
            }

    return encoded_row, display_inputs, errors


def _run_prediction(encoded_row: dict) -> dict:
    """Run Logistic Regression prediction and extract calibrated class probabilities."""
    ordered_df = pd.DataFrame([[encoded_row[col] for col in FEATURES]], columns=FEATURES)
    pred_idx = int(model.predict(ordered_df)[0])
    proba_arr = model.predict_proba(ordered_df)[0]
    model_classes = list(model.classes_)

    predicted_label = REVERSE_TARGET_MAPPING[pred_idx]
    visual = WEATHER_VISUALS[predicted_label]

    probabilities = []
    for class_idx, class_name in REVERSE_TARGET_MAPPING.items():
        pos = model_classes.index(class_idx)
        prob_pct = round(float(proba_arr[pos]) * 100, 1)
        probabilities.append({
            "name": class_name,
            "key": WEATHER_VISUALS[class_name]["key"],
            "emoji": WEATHER_VISUALS[class_name]["emoji"],
            "probability": float(proba_arr[pos]),
            "pct": prob_pct,
            "is_predicted": class_name == predicted_label,
        })

    probabilities.sort(key=lambda item: item["probability"], reverse=True)
    top_prob_pct = round(float(proba_arr[model_classes.index(pred_idx)]) * 100, 1)

    return {
        "prediction": predicted_label,
        "prediction_idx": pred_idx,
        "confidence_pct": top_prob_pct,
        "visual": visual,
        "probabilities": probabilities,
    }


@app.route("/")
def index():
    """Minimal atmospheric landing page."""
    return render_template("index.html", metrics=METRICS)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Weather classification input form and server-side prediction handler."""
    if request.method == "GET":
        return render_template(
            "predict.html",
            feature_meta=FEATURE_META,
            sample_presets=SAMPLE_PRESETS,
            form_data={},
            errors=[],
        )

    raw_form = {meta["id"]: request.form.get(meta["id"], "") for meta in FEATURE_META}
    encoded_row, display_inputs, errors = _parse_and_validate_inputs(request.form)

    if errors:
        return (
            render_template(
                "predict.html",
                feature_meta=FEATURE_META,
                sample_presets=SAMPLE_PRESETS,
                form_data=raw_form,
                errors=errors,
            ),
            400,
        )

    result = _run_prediction(encoded_row)
    summary_items = [display_inputs[meta["id"]] for meta in FEATURE_META]

    return render_template(
        "result.html",
        result=result,
        summary_items=summary_items,
        raw_form=raw_form,
    )


@app.route("/dashboard")
def dashboard():
    """Model Insights dashboard displaying actual evaluation results and charts."""
    return render_template("dashboard.html", metrics=METRICS, class_names=CLASS_NAMES)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON prediction endpoint for programmatic verification and API clients."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    encoded_row, display_inputs, errors = _parse_and_validate_inputs(payload)
    if errors:
        return jsonify({"errors": errors}), 400

    result = _run_prediction(encoded_row)
    return jsonify({
        "prediction": result["prediction"],
        "confidence_pct": result["confidence_pct"],
        "probabilities": {p["name"]: p["pct"] for p in result["probabilities"]},
        "inputs": {k: v["value"] for k, v in display_inputs.items()},
    })


@app.route("/api/health")
def health():
    """Health check endpoint for Render."""
    return jsonify({
        "status": "ok",
        "model": "LogisticRegression",
        "accuracy_pct": METRICS["accuracy_pct"],
        "classes": CLASS_NAMES,
    })


@app.errorhandler(404)
def page_not_found(error):
    return render_template("index.html", metrics=METRICS), 404


@app.errorhandler(500)
def internal_server_error(error):
    return (
        render_template(
            "predict.html",
            feature_meta=FEATURE_META,
            sample_presets=SAMPLE_PRESETS,
            form_data={},
            errors=["An unexpected server error occurred. Please check your inputs and try again."],
        ),
        500,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
