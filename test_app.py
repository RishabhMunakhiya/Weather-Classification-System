"""
test_app.py
Automated verification tests for WeatherAI Flask app, ML model, categorical encodings, and routes.
"""

import unittest
import pandas as pd

import app as weather_app
from train_model import CATEGORICAL_MAPPINGS, FEATURES, TARGET_MAPPING


class TestWeatherApp(unittest.TestCase):
    def setUp(self):
        weather_app.app.config["TESTING"] = True
        self.client = weather_app.app.test_client()

    def test_pages_render_cleanly(self):
        for route in ("/", "/predict", "/dashboard", "/api/health"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"GET {route} failed with {resp.status_code}")

    def test_categorical_mappings_match_notebook(self):
        self.assertEqual(
            CATEGORICAL_MAPPINGS["Cloud Cover"],
            {"partly cloudy": 0, "clear": 1, "overcast": 2, "cloudy": 3},
        )
        self.assertEqual(
            CATEGORICAL_MAPPINGS["Location"],
            {"inland": 0, "mountain": 1, "coastal": 2},
        )
        self.assertEqual(
            CATEGORICAL_MAPPINGS["Season"],
            {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3},
        )
        self.assertEqual(
            TARGET_MAPPING,
            {"Rainy": 0, "Cloudy": 1, "Sunny": 2, "Snowy": 3},
        )
        self.assertEqual(
            FEATURES,
            [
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
            ],
        )

    def test_all_four_weather_classes_via_form_and_api(self):
        presets = weather_app.SAMPLE_PRESETS
        self.assertEqual(set(presets.keys()), {"Rainy", "Cloudy", "Sunny", "Snowy"})

        for expected_class, payload in presets.items():
            # Test HTML form POST -> result.html
            resp = self.client.post("/predict", data=payload)
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn(expected_class.upper(), html)
            self.assertIn("Model-Estimated Probability", html)
            self.assertIn("Class Probability Distribution", html)

            # Test JSON API POST -> exact prediction + probabilities summing ~100%
            api_resp = self.client.post("/api/predict", json=payload)
            self.assertEqual(api_resp.status_code, 200)
            body = api_resp.get_json()
            self.assertEqual(body["prediction"], expected_class)
            total_pct = sum(body["probabilities"].values())
            self.assertAlmostEqual(total_pct, 100.0, delta=0.5)

    def test_invalid_inputs_return_400(self):
        bad_payload = {
            "temperature": "not-a-number",
            "humidity": "80",
            "wind_speed": "10",
            "precipitation": "50",
            "cloud_cover": "invalid-cover",
            "pressure": "1013",
            "uv_index": "2",
            "season": "Winter",
            "visibility": "5",
            "location": "inland",
        }
        resp = self.client.post("/predict", data=bad_payload)
        self.assertEqual(resp.status_code, 400)
        html = resp.get_data(as_text=True)
        self.assertIn("Check your inputs", html)

        api_resp = self.client.post("/api/predict", json=bad_payload)
        self.assertEqual(api_resp.status_code, 400)
        self.assertIn("errors", api_resp.get_json())

    def test_dashboard_displays_actual_metrics(self):
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn(str(weather_app.METRICS["accuracy_pct"]), html)
        self.assertIn("13,200", html)
        self.assertIn("confusion_matrix.png", html)
        self.assertIn("performance_chart.png", html)
        self.assertIn("class_distribution.png", html)

    def test_feature_order_consistency_with_direct_model(self):
        sample = weather_app.SAMPLE_PRESETS["Sunny"]
        encoded, _, errors = weather_app._parse_and_validate_inputs(sample)
        self.assertEqual(errors, [])
        df_row = pd.DataFrame([[encoded[c] for c in FEATURES]], columns=FEATURES)
        direct_pred = int(weather_app.model.predict(df_row)[0])
        self.assertEqual(weather_app.REVERSE_TARGET_MAPPING[direct_pred], "Sunny")


if __name__ == "__main__":
    unittest.main(verbosity=2)
