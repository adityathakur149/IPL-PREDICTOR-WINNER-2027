import csv
import json
import math
import os
from collections import defaultdict

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ipl_matches_2008_2025.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "backend", "model.json")

TEAMS = ["KKR", "RCB", "CSK", "MI", "RR", "KXIP", "DD", "KXIM", "GL", "RPS", "SRH", "LSG", "GT", "DC"]

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def load_matches(path):
    matches = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            matches.append(row)
    return matches

def team_features(matches, team, season):
    """Compute feature vector for a team in a given season."""
    wins = 0
    total = 0
    toss_wins = 0
    toss_total = 0
    for m in matches:
        s = int(m["season"])
        if s >= season:
            continue
        if m["team1"] == team or m["team2"] == team:
            total += 1
            if m["winner"] == team:
                wins += 1
            if m["toss_winner"] == team:
                toss_total += 1
                if m["toss_decision"] == "bat":
                    toss_wins += 1
    win_rate = wins / total if total > 0 else 0.5
    toss_rate = toss_wins / toss_total if toss_total > 0 else 0.5
    return [win_rate, toss_rate, float(total)]

def head_to_head(matches, team1, team2, season):
    meetings = 0
    t1_wins = 0
    for m in matches:
        s = int(m["season"])
        if s >= season:
            continue
        if (m["team1"] == team1 and m["team2"] == team2) or (m["team1"] == team2 and m["team2"] == team1):
            meetings += 1
            if m["winner"] == team1:
                t1_wins += 1
    return [t1_wins / meetings if meetings > 0 else 0.5, float(meetings)]

def train():
    matches = load_matches(DATA_PATH)
    seasons = sorted(set(int(m["season"]) for m in matches))
    last_season = seasons[-1]

    # Build feature matrix X and labels y for all matches where both teams are known
    X = []
    y = []
    for m in matches:
        t1 = m["team1"]
        t2 = m["team2"]
        season = int(m["season"])
        if t1 not in TEAMS or t2 not in TEAMS:
            continue
        f1 = team_features(matches, t1, season)
        f2 = team_features(matches, t2, season)
        h2h = head_to_head(matches, t1, t2, season)
        # feature = f1 - f2 + h2h (relative strength)
        feat = [f1[i] - f2[i] for i in range(3)] + h2h
        X.append(feat)
        y.append(1.0 if m["winner"] == t1 else 0.0)

    n = len(X)
    d = len(X[0])
    # Gradient descent logistic regression
    w = [0.0] * d
    lr = 0.1
    epochs = 2000
    for epoch in range(epochs):
        grad = [0.0] * d
        loss = 0.0
        for i in range(n):
            z = sum(w[j] * X[i][j] for j in range(d))
            p = sigmoid(z)
            loss += -y[i] * math.log(max(p, 1e-12)) - (1 - y[i]) * math.log(max(1 - p, 1e-12))
            err = p - y[i]
            for j in range(d):
                grad[j] += err * X[i][j]
        for j in range(d):
            w[j] -= lr * grad[j] / n

    # Compute team strengths for 2027 prediction using last season features
    team_strengths = {}
    for team in TEAMS:
        f = team_features(matches, team, last_season + 1)
        team_strengths[team] = f[0]  # win_rate as strength

    model = {
        "weights": w,
        "teams": TEAMS,
        "team_strengths": team_strengths,
        "last_season": last_season,
    }
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)

    print(f"Trained on {n} matches across {len(seasons)} seasons (2008-{last_season})")
    print(f"Model saved to {MODEL_PATH}")
    print("Team strengths (win rate):")
    for team in sorted(team_strengths, key=team_strengths.get, reverse=True):
        print(f"  {team}: {team_strengths[team]:.3f}")

if __name__ == "__main__":
    train()
