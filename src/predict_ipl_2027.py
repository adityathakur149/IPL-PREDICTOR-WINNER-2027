"""Simulate IPL 2027 season with Monte Carlo and estimate title probabilities.

Loads the trained ensemble model, simulates the full league + playoffs many
times, and outputs each team's probability of winning the IPL 2027 title.
"""

import argparse
import itertools
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "match_outcome_model.joblib"
TEAM_PROFILES_PATH = DATA_DIR / "ipl_team_profiles_2027_real.csv"
FEATURES = ["team1_win_rate", "team2_win_rate", "win_rate_diff", "h2h_t1_rate", "toss_winner_is_team1"]

IPL_2027_TEAMS = [
    "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru",
    "Kolkata Knight Riders", "Rajasthan Royals", "Delhi Capitals",
    "Punjab Kings", "Sunrisers Hyderabad", "Lucknow Super Giants", "Gujarat Titans",
]

PLAYOFF_TEAMS = 4


def load_model():
    data = joblib.load(MODEL_PATH)
    return data["model"], data["label_encoder"], data["classes"], data["features"]


def predict_match_proba(model, le, classes, team1, team2, team_stats, h2h_df, toss_winner=None):
    """Predict win probability for team1 vs team2."""
    t1_stats = team_stats[team_stats["team"] == team1].iloc[0]
    t2_stats = team_stats[team_stats["team"] == team2].iloc[0]

    # Head-to-head
    key = tuple(sorted([team1, team2]))
    h2h_row = h2h_df[((h2h_df["team1"] == key[0]) & (h2h_df["team2"] == key[1])) |
                     ((h2h_df["team1"] == key[1]) & (h2h_df["team2"] == key[0]))]
    if len(h2h_row) > 0:
        h2h_row = h2h_row.iloc[0]
        if h2h_row["team1"] == team1:
            h2h_t1_rate = h2h_row["team1_win_rate"]
        else:
            h2h_t1_rate = h2h_row["team2_win_rate"]
    else:
        h2h_t1_rate = 0.5

    toss_winner_is_team1 = 1 if toss_winner == team1 else 0

    X = np.array([[
        t1_stats["win_rate"], t2_stats["win_rate"],
        t1_stats["win_rate"] - t2_stats["win_rate"],
        h2h_t1_rate, toss_winner_is_team1,
    ]])

    proba = model.predict_proba(X)[0]
    class_idx = list(classes).index(team1)
    return proba[class_idx]


def simulate_match(team1, team2, team_stats, h2h_df, model, le, classes, rng):
    """Simulate a single match and return the winner."""
    p_team1 = predict_match_proba(model, le, classes, team1, team2, team_stats, h2h_df)
    return team1 if rng.random() < p_team1 else team2


def simulate_league(teams, team_stats, h2h_df, model, le, classes, rng):
    """Simulate a single round-robin league. Returns points table."""
    points = {t: 0 for t in teams}
    nrr = {t: 0.0 for t in teams}

    for t1, t2 in itertools.combinations(teams, 2):
        winner = simulate_match(t1, t2, team_stats, h2h_df, model, le, classes, rng)
        loser = t2 if winner == t1 else t1
        points[winner] += 2

        # Simple NRR update (synthetic)
        winner_score = rng.integers(150, 220)
        loser_score = rng.integers(140, 210)
        nrr[winner] += (winner_score - loser_score) / 20.0
        nrr[loser] += (loser_score - winner_score) / 20.0

    # Sort by points, then NRR
    standings = sorted(teams, key=lambda t: (points[t], nrr[t]), reverse=True)
    return standings, points, nrr


def simulate_playoffs(standings, team_stats, h2h_df, model, le, classes, rng):
    """Simulate IPL playoffs (Qualifier 1, Eliminator, Qualifier 2, Final)."""
    q1_winner = simulate_match(standings[0], standings[1], team_stats, h2h_df, model, le, classes, rng)
    q1_loser = standings[1] if q1_winner == standings[0] else standings[0]

    elim_winner = simulate_match(standings[2], standings[3], team_stats, h2h_df, model, le, classes, rng)
    elim_loser = standings[3] if elim_winner == standings[2] else standings[2]

    q2_winner = simulate_match(q1_loser, elim_winner, team_stats, h2h_df, model, le, classes, rng)
    q2_loser = elim_winner if q2_winner == q1_loser else q1_loser

    final_winner = simulate_match(q1_winner, q2_winner, team_stats, h2h_df, model, le, classes, rng)
    return final_winner


def simulate_season(teams, team_stats, h2h_df, model, le, classes, rng):
    """Run one full season simulation and return the champion."""
    standings, _, _ = simulate_league(teams, team_stats, h2h_df, model, le, classes, rng)
    playoff_teams = standings[:PLAYOFF_TEAMS]
    champion = simulate_playoffs(playoff_teams, team_stats, h2h_df, model, le, classes, rng)
    return champion


def main():
    parser = argparse.ArgumentParser(description="Simulate IPL 2027 title probabilities")
    parser.add_argument("--simulations", type=int, default=5000, help="Number of Monte Carlo simulations")
    args = parser.parse_args()

    model, le, classes, features = load_model()
    team_stats = pd.read_csv(TEAM_PROFILES_PATH)
    h2h_df = pd.read_csv(DATA_DIR / "ipl_h2h_real_2026.csv")

    rng = np.random.default_rng(42)
    wins = {t: 0 for t in IPL_2027_TEAMS}

    print(f"[predict] Running {args.simulations} Monte Carlo simulations ...")
    for i in range(args.simulations):
        champion = simulate_season(IPL_2027_TEAMS, team_stats, h2h_df, model, le, classes, rng)
        wins[champion] += 1

    total = args.simulations
    odds = {t: round(wins[t] / total, 4) for t in IPL_2027_TEAMS}
    ranked = sorted(odds.items(), key=lambda x: x[1], reverse=True)

    output = {
        "season": 2027,
        "simulations": total,
        "title_odds": odds,
        "favorite": ranked[0][0],
        "ranking": ranked,
    }

    out_path = OUTPUT_DIR / "ipl_2027_winner_probabilities.csv"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("team,winner_probability\n")
        for team, prob in ranked:
            f.write(f"{team},{prob}\n")
    print(f"[predict] Saved title odds to {out_path}")

    metrics_path = OUTPUT_DIR / "model_metrics.json"
    print(f"[predict] Favorite: {ranked[0][0]} ({ranked[0][1]:.1%})")
    for team, prob in ranked:
        print(f"  {team}: {prob:.1%}")


if __name__ == "__main__":
    main()
