# IPL 2027 Winner Predictor

An end-to-end IPL match outcome and title-odds predictor. Downloads real IPL data from Cricsheet, builds leakage-safe pre-match features, trains a weighted ensemble of six ML models with season-aware walk-forward validation, simulates the IPL 2027 season via Monte Carlo, and explores results through a Streamlit dashboard.

## What it does

1. **Downloads** IPL ball-by-ball JSON data from [Cricsheet](https://cricsheet.org/)
2. **Builds** leakage-safe features: team win rates, head-to-head rates, toss impact, venue stats (no future leakage)
3. **Trains** six models (Random Forest, Extra Trees, HistGradientBoosting, Gradient Boosting, Logistic Regression, GaussianNB) with walk-forward validation across seasons
4. **Blends** into a calibrated weighted ensemble (soft voting + isotonic calibration)
5. **Simulates** the full IPL 2027 season (league + playoffs) via Monte Carlo — title probability per team
6. **Visualizes** results in a Streamlit dashboard (title odds bar chart, model comparison, match predictor)

## Stack

- **Data:** pandas, requests (Cricsheet JSON)
- **ML:** scikit-learn, joblib (ensemble + calibration)
- **Visualization:** Plotly
- **UI:** Streamlit
- **Deployment:** Docker / Docker Compose

## Project structure

```
data/                  # Processed CSVs (matches, team profiles, head-to-head)
src/
  data/
    prepare_ipl_data.py   # Cricsheet download + feature engineering
  train_model.py          # Multi-model training + ensemble
  predict_ipl_2027.py     # Monte Carlo simulation + title odds
  ui/
    app.py                # Streamlit dashboard
models/                 # Saved ensemble model (joblib)
outputs/                # Title odds CSV, metrics, method comparison
Dockerfile
docker-compose.yml
run_one_click.sh
requirements.txt
README.md
backend/                # FastAPI backend (existing API)
frontend/               # Vanilla HTML/CSS/JS dashboard
```

## Run locally

### One-click (recommended)
```bash
bash run_one_click.sh
# Open: http://localhost:8501
```

### Manual
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt

python src/data/prepare_ipl_data.py
python src/train_model.py
python src/predict_ipl_2027.py --simulations 5000
streamlit run src/ui/app.py   # http://localhost:8501
```

### Docker
```bash
docker compose up --build
# Open: http://localhost:8501
```

## Outputs

- `data/ipl_matches_real_features_2008_2025.csv` — leakage-safe match features
- `data/ipl_team_profiles_2027_real.csv` — per-team season profiles
- `data/ipl_h2h_real_2025.csv` — head-to-head matrix
- `models/match_outcome_model.joblib` — calibrated ensemble model
- `outputs/model_metrics.json` — final model metrics
- `outputs/model_method_comparison.json` — per-method walk-forward accuracy
- `outputs/ipl_2027_winner_probabilities.csv` — Monte Carlo title odds

## Notes

- Training data is real IPL match data up to 2025 (no 2026/2027 leakage).
- Source: https://cricsheet.org/downloads/
- Windows users: if `pandas` fails to import with a DLL error, Windows SmartApp Control is blocking `pandas._libs.arrays`. Run PowerShell as Administrator and add an exclusion for the venv, or disable SmartApp Control temporarily.
