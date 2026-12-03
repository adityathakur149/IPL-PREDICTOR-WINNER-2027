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
        "squad": ["Ruturaj Gaikwad", "Sanju Samson", "Ayush Mhatre", "Urvil Patel", "Dewald Brevis", "Liam Livingstone", "Jack Edwards", "Akeal Hosein", "Noor Ahmad", "Kartik Sharma", "Shivam Dube", "Gurjapneet Singh", "Anshul Kamboj", "Sarfaraz Khan", "Jamie Overton", "Mukesh Choudhary", "Rahul Chahar", "Ramakrishna Ghosh", "Shreyas Gopal"],
    },
    "MI": {
        "name": "Mumbai Indians",
        "why": "5 IPL titles — the most successful franchise. Deep squad, strong scouting, and a win-at-all-costs culture. They peak at the right time and have a history of turning around poor starts.",
        "strength": "Squad depth, big-match temperament, Rohit Sharma legacy",
        "squad": ["Rohit Sharma", "Suryakumar Yadav", "Jasprit Bumrah", "Tilak Varma", "Naman Dhir", "Arshdeep Singh", "Corbin Bosch", "Mitchell Santner", "Sherfane Rutherford", "Will Jacks", "Ryan Rickelton", "Quinton de Kock", "Shardul Thakur", "Ashwani Kumar", "Raj Angad Bawa", "Raghu Sharma"],
    },
    "RCB": {
        "name": "Royal Challengers Bengaluru",
        "why": "Explosive batting lineup with Virat Kohli and power hitters. They win when their top three fire and their bowlers defend small totals. High fan energy and aggressive intent.",
        "strength": "Top-order batting, chasing ability, home support at Chinnaswamy",
        "squad": ["Rajat Patidar", "Virat Kohli", "Jitesh Sharma", "Bhuvneshwar Kumar", "Krunal Pandya", "Josh Hazlewood", "Phil Salt", "Tim David", "Romario Shepherd", "Devdutt Padikkal", "Nuwan Thushara", "Venkatesh Iyer", "Jacob Duffy", "Jordan Cox", "Rasikh Dar", "Suyash Sharma", "Vicky Ostwal", "Abhinandan Singh", "Kanishk Chouhan", "Yash Dayal"],
    },
    "KKR": {
        "name": "Kolkata Knight Riders",
        "why": "2024 IPL champions under Shreyas Iyer. Balanced squad with spin dominance (Varun Chakravarthy, Sunil Narine) and aggressive openers (Sunil Narine, Venkatesh Iyer).",
        "strength": "Spin attack, powerplay aggression, balanced squad",
        "squad": ["Rinku Singh", "Sunil Narine", "Varun Chakaravarthy", "Cameron Green", "Finn Allen", "Tim Seifert", "Rovman Powell", "Harshit Rana", "Vaibhav Arora", "Ramandeep Singh", "Angkrish Raghuvanshi", "Anukul Roy", "Manish Pandey", "Kartik Tyagi", "Prashant Solanki", "Sarthak Ranjan", "Saurabh Dubey"],
    },
    "RR": {
        "name": "Rajasthan Royals",
        "why": "First-ever IPL champions (2008). Strong Indian core, smart auctions, and Sanju Samson's leadership. They win with underrated players stepping up and trust in young talent.",
        "strength": "Indian talent pipeline, auction strategy, captaincy",
        "squad": ["Yashasvi Jaiswal", "Riyan Parag", "Vaibhav Sooryavanshi", "Ravindra Jadeja", "Dhruv Jurel", "Jofra Archer", "Mohd. Shami", "Ravi Bishnoi", "Sandeep Sharma", "Nandre Burger", "Dasun Shanaka", "Donovan Ferreira", "Lhuan-dre Pretorius", "Manimaran Siddharth", "Aman Rao Perala", "Brijesh Sharma", "Shubham Dubey", "Sushant Mishra", "Yash Raj Punja"],
    },
    "DC": {
        "name": "Delhi Capitals",
        "why": "Young, energetic squad with Rishabh Pant's aggressive captaincy. Strong pace attack and explosive top order. They win with fearless cricket and home-ground familiarity at Arun Jaitley.",
        "strength": "Pace battery, young aggression, Delhi home conditions",
        "squad": ["Axar Patel", "KL Rahul", "Rishabh Pant", "David Miller", "Tristan Stubbs", "Prithvi Shaw", "Sameer Rizvi", "Ashutosh Sharma", "Madhav Tiwari", "Vipraj Nigam", "Auqib Nabi", "Mukesh Kumar", "Zeeshan Ansari", "Kyle Jamieson", "Tripurana Vijay", "Lungi Ngidi"],
    },
    "PBKS": {
        "name": "Punjab Kings",
        "why": "Hard-hitting batting capable of massive totals. Shikhar Dhawan's experience plus explosive overseas players. They win when their batters go on a rampage and bowlers execute death overs.",
        "strength": "Power-hitting, experienced overseas players, boundary-clearing ability",
        "squad": ["Shreyas Iyer", "Marcus Stoinis", "Hardik Pandya", "Marco Jansen", "Shashank Singh", "Prabhsimran Singh", "Priyansh Arya", "Yuzvendra Chahal", "Azmatullah Omarzai", "Vishnu Vinod", "Xavier Bartlett", "Vijaykumar Vyshak", "Yash Thakur", "Cooper Connolly", "Musheer Khan", "Ben Dwarshuis", "Harpreet Brar", "Suryansh Shedge", "Harnoor Singh"],
    },
    "SRH": {
        "name": "Sunrisers Hyderabad",
        "why": "2016 champions and 2024 finalists. Strong bowling unit (Bhuvneshwar Kumar, Pat Cummins) and aggressive middle order. They win with disciplined bowling and quickfire innings.",
        "strength": "Bowling depth, death-over execution, middle-order firepower",
        "squad": ["Pat Cummins", "Abhishek Sharma", "Ishan Kishan", "Heinrich Klaasen", "Nitish Kumar Reddy", "Brydon Carse", "Salil Arora", "Aniket Verma", "Harsh Dubey", "Smaran Ravichandran", "Praful Hinge", "Sakib Hussain", "Shivang Kumar", "Krains Fuletra", "Eshan Malinga", "T Natarajan", "Nathan Ellis", "Khaleel Ahmed"],
    },
    "LSG": {
        "name": "Lucknow Super Giants",
        "why": "Strong since debut (2022). KL Rahul's consistency, quality overseas signings, and a balanced bowling attack. They win with solid top-order contributions and death bowling.",
        "strength": "Top-order stability, overseas quality, balanced attack",
        "squad": ["Nicholas Pooran", "Aiden Markram", "Mitchell Marsh", "Josh Inglis", "Sam Curran", "Kuldeep Yadav", "Mayank Yadav", "Mohsin Khan", "Ayush Badoni", "Abdul Samad", "Arjun Tendulkar", "Arshin Kulkarni", "Akash Singh", "Akshat Raghuwanshi", "Digvesh Rathi", "Mukul Choudhary", "Prince Yadav", "Shahbaz Ahmed"],
    },
    "GT": {
        "name": "Gujarat Titans",
        "why": "2022 champions and 2023 finalists in just their second year. Hardik Pandya's leadership, Rashid Khan's spin, and a well-rounded squad. They win with smart cricket and depth.",
        "strength": "Leadership, spin department, squad balance",
        "squad": ["Shubman Gill", "Sai Sudharsan", "Jos Buttler", "Rashid Khan", "Kagiso Rabada", "Mohammed Siraj", "Prasidh Krishna", "Washington Sundar", "Rahul Tewatia", "Glenn Phillips", "Jason Holder", "Anuj Rawat", "Tom Banton", "Kumar Kushagra", "Ashok Sharma", "Manav Suthar", "Gurnoor Brar", "Harshal Patel", "Arshad Khan", "Nishant Sindhu", "Jayant Yadav", "R Sai Kishore"],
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
