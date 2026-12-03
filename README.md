# IPL 2027 Winner Predictor

An end-to-end IPL match outcome and title-odds predictor built from scratch with **NumPy** (no pandas/scikit-learn), **FastAPI** backend, and a lightweight HTML/JS frontend.

## What it does
- Trains a logistic-regression-style model on historical IPL match data (2008–2025) using only NumPy + Python stdlib
- Computes per-team win rates, toss rates, and head-to-head features
- Predicts match-win probability between any two teams
- Outputs IPL 2027 title odds ranked by team strength

## Stack
- **Model:** NumPy-based logistic regression (gradient descent from scratch)
- **Backend:** FastAPI + Uvicorn
- **Frontend:** Vanilla HTML/CSS/JS (no build step)
- **Data:** CSV (2008–2025 IPL matches)

## Project structure
```
data/                  # Historical IPL match CSV
src/                   # Training script (NumPy only)
  train.py
backend/               # FastAPI app + generated model.json
  main.py
frontend/              # Dashboard UI
  index.html
requirements.txt
README.md
```

## Run locally

```bash
# 1. Create venv and install dependencies
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Train the model (generates backend/model.json)
python src/train.py

# 3. Start the backend
cd backend
python main.py          # or: uvicorn main:app --reload

# 4. Open the frontend
open frontend/index.html   # or double-click the file
```

The API runs on `http://localhost:8000`:
- `GET /teams` — list all IPL teams
- `POST /predict` — predict match winner between two teams
- `GET /predict-2027` — IPL 2027 title odds for all teams

## Resume talking points
- Built a from-scratch ML pipeline with NumPy (no pandas/scikit-learn)
- Logistic regression trained via gradient descent on 18+ years of IPL data
- FastAPI REST API for match prediction and title odds
- Deployable on Render/Vercel/Railway
