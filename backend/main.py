from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import json
import math
import os
from pydantic import BaseModel

app = FastAPI(title="IPL Winner Predictor 2027")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.json")

TEAMS = ["CSK", "MI", "RCB", "KKR", "RR", "DC", "PBKS", "SRH", "LSG", "GT"]

TEAM_INSIGHTS = {
    "CSK": {
        "name": "Chennai Super Kings",
        "why": "Most consistent franchise in IPL history with 5 titles. MS Dhoni's captaincy, experienced core, and Chepauk home advantage make them playoff regulars. They win with calm under pressure and smart player retention.",
        "strength": "Experience, finishing ability, home conditions at Chepauk",
        "squad": ["Khaleel Ahmed", "Dewald Brevis", "Rahul Chahar", "Mukesh Choudhary"],
    },
    "MI": {
        "name": "Mumbai Indians",
        "why": "5 IPL titles — the most successful franchise. Deep squad, strong scouting, and a win-at-all-costs culture. They peak at the right time and have a history of turning around poor starts.",
        "strength": "Squad depth, big-match temperament, Rohit Sharma legacy",
        "squad": ["Ruchit Ahir", "Atharva Ankolekar", "Raj Bawa", "Krish Bhagat"],
    },
    "RCB": {
        "name": "Royal Challengers Bengaluru",
        "why": "Explosive batting lineup with Virat Kohli and power hitters. They win when their top three fire and their bowlers defend small totals. High fan energy and aggressive intent.",
        "strength": "Top-order batting, chasing ability, home support at Chinnaswamy",
        "squad": ["Jacob Bethell", "Kanishk Chouhan", "Jordan Cox", "Rasikh Dar"],
    },
    "KKR": {
        "name": "Kolkata Knight Riders",
        "why": "2024 IPL champions under Shreyas Iyer. Balanced squad with spin dominance (Varun Chakravarthy, Sunil Narine) and aggressive openers (Sunil Narine, Venkatesh Iyer).",
        "strength": "Spin attack, powerplay aggression, balanced squad",
        "squad": ["Finn Allen", "Vaibhav Arora", "Varun Chakaravarthy", "Tejasvi Dahiya"],
    },
    "RR": {
        "name": "Rajasthan Royals",
        "why": "First-ever IPL champions (2008). Strong Indian core, smart auctions, and Sanju Samson's leadership. They win with underrated players stepping up and trust in young talent.",
        "strength": "Indian talent pipeline, auction strategy, captaincy",
        "squad": ["Jofra Archer", "Ravi Bishnoi", "Nandre Burger", "Emanjot Singh Chahal"],
    },
    "DC": {
        "name": "Delhi Capitals",
        "why": "Young, energetic squad with Rishabh Pant's aggressive captaincy. Strong pace attack and explosive top order. They win with fearless cricket and home-ground familiarity at Arun Jaitley.",
        "strength": "Pace battery, young aggression, Delhi home conditions",
        "squad": ["Rehan Ahmed", "Dushmantha Chameera", "Ben Duckett", "Kyle Jamieson"],
    },
    "PBKS": {
        "name": "Punjab Kings",
        "why": "Hard-hitting batting capable of massive totals. Shikhar Dhawan's experience plus explosive overseas players. They win when their batters go on a rampage and bowlers execute death overs.",
        "strength": "Power-hitting, experienced overseas players, boundary-clearing ability",
        "squad": ["Priyansh Arya", "Azmatullah Omarzai", "Xavier Bartlett", "Harpreet Brar"],
    },
    "SRH": {
        "name": "Sunrisers Hyderabad",
        "why": "2016 champions and 2024 finalists. Strong bowling unit (Bhuvneshwar Kumar, Pat Cummins) and aggressive middle order. They win with disciplined bowling and quickfire innings.",
        "strength": "Bowling depth, death-over execution, middle-order firepower",
        "squad": ["RS Ambrish", "Zeeshan Ansari", "Salil Arora", "Brydon Carse"],
    },
    "LSG": {
        "name": "Lucknow Super Giants",
        "why": "Strong since debut (2022). KL Rahul's consistency, quality overseas signings, and a balanced bowling attack. They win with solid top-order contributions and death bowling.",
        "strength": "Top-order stability, overseas quality, balanced attack",
        "squad": ["Ayush Badoni", "Matthew Breetzke", "Mukul Choudhary", "Wanindu Hasaranga"],
    },
    "GT": {
        "name": "Gujarat Titans",
        "why": "2022 champions and 2023 finalists in just their second year. Hardik Pandya's leadership, Rashid Khan's spin, and a well-rounded squad. They win with smart cricket and depth.",
        "strength": "Leadership, spin department, squad balance",
        "squad": ["Arshad Khan", "Tom Banton", "Gurnoor Brar", "Jos Buttler"],
    },
}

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
    return {"status": "ok", "service": "IPL Winner Predictor 2027", "teams": TEAMS}

@app.get("/teams")
def get_teams():
    return {"teams": TEAMS}

@app.get("/team-insights/{team}")
def get_team_insight(team: str):
    t = team.upper()
    if t not in TEAMS:
        return {"error": "Invalid team"}
    return TEAM_INSIGHTS[t]

@app.get("/team-insights")
def get_all_insights():
    return {"insights": TEAM_INSIGHTS}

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

@app.get("/squads")
def get_squads():
    return {"squads": {t: TEAM_INSIGHTS[t]["squad"] for t in TEAMS}}

@app.get("/squad/{team}")
def get_squad(team: str):
    t = team.upper()
    if t not in TEAMS:
        return {"error": "Invalid team"}
    return {"team": t, "squad": TEAM_INSIGHTS[t]["squad"]}
