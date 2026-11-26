# WeatherAI — Weather Classification System

A minimal, atmospheric **Flask** web application powered by **Scikit-learn Logistic Regression** that classifies weather conditions into **Rainy**, **Cloudy**, **Sunny**, or **Snowy** from 10 environmental measurements.

---

## Model Overview

- **Algorithm:** `LogisticRegression(class_weight='balanced', max_iter=100000)`
- **Dataset:** `weather_classification_data.csv` (`13,200` samples; `3,300` per class)
- **Train / Test Split:** `65% / 35%` (`test_size=0.35`, `random_state=4`, `8,580` train / `4,620` test)
- **Features (`10`):** `Temperature`, `Humidity`, `Wind Speed`, `Precipitation (%)`, `Cloud Cover`, `Atmospheric Pressure`, `UV Index`, `Season`, `Visibility (km)`, `Location`

### Categorical Encodings

| Feature | Mapping |
| :--- | :--- |
| **Cloud Cover** | `partly cloudy → 0`, `clear → 1`, `overcast → 2`, `cloudy → 3` |
| **Location** | `inland → 0`, `mountain → 1`, `coastal → 2` |
| **Season** | `Winter → 0`, `Spring → 1`, `Summer → 2`, `Autumn → 3` |
| **Weather Type (Target)** | `Rainy → 0`, `Cloudy → 1`, `Sunny → 2`, `Snowy → 3` |

### Verified Evaluation Metrics (Test Set, N = 4,620)

| Metric | Score |
| :--- | :--- |
| **Overall Accuracy** | **85.74%** |
| **Macro Precision** | **85.64%** |
| **Macro Recall** | **85.67%** |
| **Macro F1-Score** | **85.65%** |

| Weather Type | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Rainy (0)** | 83.8% | 83.1% | 83.5% | 1,138 |
| **Cloudy (1)** | 82.4% | 80.3% | 81.3% | 1,113 |
| **Sunny (2)** | 86.1% | 86.3% | 86.2% | 1,216 |
| **Snowy (3)** | 90.2% | 92.9% | 91.5% | 1,153 |

---

## Project Structure

```text
ML_model2/
├── app.py                                              # Flask server & prediction endpoints
├── train_model.py                                      # Model training, evaluation & chart export
├── model.pkl                                           # Joblib-serialized model & evaluation bundle
├── weather_classification_data.csv                     # Source dataset (13,200 rows)
├── Weather_Classification_Logistic_Regression_model.ipynb  # Original ML notebook
├── test_app.py                                         # Automated verification suite
├── requirements.txt                                    # Python dependencies
├── Procfile                                            # Gunicorn process configuration
├── render.yaml                                         # Render Blueprint configuration
├── runtime.txt                                         # Python 3.11.9 runtime pin
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   └── dashboard.html
└── static/
    ├── css/
    │   └── style.css
    ├── js/
    │   └── script.js
    └── images/
        ├── confusion_matrix.png
        ├── performance_chart.png
        └── class_distribution.png
```

---

## Local Setup & Testing

```bash
pip install -r requirements.txt
python train_model.py
python test_app.py
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### JSON API

- `GET /api/health` — returns service status and model metadata
- `POST /api/predict` — accepts JSON with the 10 features and returns predicted condition and class probabilities

---

## Deploying to Render

1. Push this directory to a GitHub repository.
2. In the [Render Dashboard](https://dashboard.render.com), select **New + → Web Service** (or **Blueprint** using `render.yaml`).
3. Connect your GitHub repository and use:
   - **Build Command:** `pip install -r requirements.txt && python train_model.py`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT`
   - **Health Check Path:** `/api/health`
4. Deploy to obtain your public `https://<service>.onrender.com` URL.
