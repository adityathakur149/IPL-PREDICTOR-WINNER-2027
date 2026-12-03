#!/usr/bin/env bash
set -e

echo "=== IPL 2027 Winner Predictor — One-Click Local Run ==="

# Create venv if missing
if [ ! -d ".venv" ]; then
  echo "[1/4] Creating virtual environment..."
  python3 -m venv .venv
fi

echo "[2/4] Installing dependencies..."
.venv/bin/pip install --quiet -r requirements.txt

echo "[3/4] Running pipeline (data -> train -> predict)..."
.venv/bin/python src/data/prepare_ipl_data.py
.venv/bin/python src/train_model.py
.venv/bin/python src/predict_ipl_2027.py --simulations 5000

echo "[4/4] Starting Streamlit UI..."
echo "Open: http://localhost:8501"
.venv/bin/python -m streamlit run src/ui/app.py --server.port=8501
