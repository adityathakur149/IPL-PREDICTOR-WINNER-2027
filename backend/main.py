from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import json
import math
import os
from pydantic import BaseModel

app = FastAPI(title="IPL 2027 Winner Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.json")

TEAMS = ["KKR", "RCB", "CSK", "MI", "RR", "KXIP", "DD", "KXIM", "GL", "RPS", "SRH", "LSG", "GT", "DC"]

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def load_model():
    with open(MODEL_PATH, encoding="utf-8") as f:
        return json.load(f)

@app.on_event("startup")
def startup():
    global model
    model = load_model()

class MatchInput(BaseModel):
    team1: str
    team2: str

class MatchResult(BaseModel):
    team1: str
    team2: str
    team1_win_prob: float
    team2_win_prob: float
    predicted_winner: str

@app.get("/")
def root():
    return {"status": "ok", "service": "IPL 2027 Winner Predictor", "teams": TEAMS}

@app.get("/teams")
def get_teams():
    return {"teams": TEAMS}

@app.post("/predict", response_model=MatchResult)
def predict(match: MatchInput):
    t1 = match.team1.upper()
    t2 = match.team2.upper()
    if t1 not in TEAMS or t2 not in TEAMS:
        return {"error": "Invalid team name"}
    if t1 == t2:
        return {"error": "Teams must be different"}

    w = model["weights"]
    strengths = model["team_strengths"]

    # feature: relative strength difference + h2h proxy (use strength diff only for simplicity)
    feat = [strengths[t1] - strengths[t2], 0.0, 0.0, 0.5, 0.0]
    z = sum(w[j] * feat[j] for j in range(len(w)))
    p1 = sigmoid(z)
    p2 = 1.0 - p1
    winner = t1 if p1 >= p2 else t2

    return MatchResult(
        team1=t1,
        team2=t2,
        team1_win_prob=round(p1, 4),
        team2_win_prob=round(p2, 4),
        predicted_winner=winner,
    )

@app.get("/predict-2027")
def predict_2027():
    """Predict title odds for all teams in IPL 2027 based on historical strength."""
    strengths = model["team_strengths"]
    total = sum(strengths.values())
    odds = {t: round(strengths[t] / total, 4) for t in TEAMS}
    ranked = sorted(odds.items(), key=lambda x: x[1], reverse=True)
    return {
        "season": 2027,
        "title_odds": odds,
        "favorite": ranked[0][0],
        "ranking": ranked,
    }
