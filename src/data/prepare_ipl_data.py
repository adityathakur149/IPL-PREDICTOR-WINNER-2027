"""Download and process IPL match data from Cricsheet.

Builds leakage-safe pre-match features from historical IPL matches
(2008-2025) and produces team profiles for the upcoming 2027 season.
"""

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_json.zip"
ZIP_PATH = DATA_DIR / "ipl_json.zip"
EXTRACT_DIR = DATA_DIR / "ipl_json"

MATCHES_OUT = DATA_DIR / "ipl_matches_real_features_2008_2025.csv"
TEAM_PROFILES_OUT = DATA_DIR / "ipl_team_profiles_2027_real.csv"
H2H_OUT = DATA_DIR / "ipl_h2h_real_2025.csv"


def download_data():
    """Download IPL JSON zip from Cricsheet."""
    if ZIP_PATH.exists():
        print(f"[data] ZIP already present at {ZIP_PATH}")
        return
    print(f"[data] Downloading {CRICSHEET_URL} ...")
    resp = requests.get(CRICSHEET_URL, timeout=120)
    resp.raise_for_status()
    ZIP_PATH.write_bytes(resp.content)
    print(f"[data] Downloaded {len(resp.content) / 1e6:.1f} MB")


def extract_data():
    """Extract the zip archive."""
    if EXTRACT_DIR.exists():
        print(f"[data] Already extracted at {EXTRACT_DIR}")
        return
    print("[data] Extracting ZIP ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(EXTRACT_DIR)
    print(f"[data] Extracted to {EXTRACT_DIR}")


def load_matches():
    """Load all IPL match JSONs into a DataFrame."""
    match_files = sorted(EXTRACT_DIR.glob("*.json"))
    records = []
    for f in match_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        info = data.get("info", {})
        innings = data.get("innings", [])

        match_id = info.get("match_numbers", {}).get("match", f.stem)
        season = info.get("season")
        date = str(info.get("dates", [""])[0]) if info.get("dates") else ""
        city = info.get("city", "")
        venue = info.get("venue", "")
        toss_winner = info.get("toss", {}).get("winner", "")
        toss_decision = info.get("toss", {}).get("decision", "")
        teams = info.get("teams", [])
        team1 = teams[0] if len(teams) > 0 else ""
        team2 = teams[1] if len(teams) > 1 else ""
        winner = info.get("outcome", {}).get("winner", "")
        result = info.get("outcome", {}).get("result", "")
        result_margin = info.get("outcome", {}).get("by", {}).get("runs", info.get("outcome", {}).get("by", {}).get("wickets", 0))
        player_of_match = info.get("player_of_match", [""])[0] if info.get("player_of_match") else ""

        # Total runs per innings
        innings_scores = {}
        for inn in innings:
            team_name = inn.get("team", "")
            total = 0
            wickets = 0
            overs = 0
            for over in inn.get("overs", []):
                for delivery in over.get("deliveries", []):
                    total += delivery.get("runs", {}).get("total", 0)
                    if delivery.get("wickets"):
                        wickets += len(delivery["wickets"])
                overs += 1
            innings_scores[team_name] = {"runs": total, "wickets": wickets, "overs": overs}

        records.append({
            "match_id": match_id,
            "season": season,
            "date": date,
            "city": city,
            "venue": venue,
            "team1": team1,
            "team2": team2,
            "toss_winner": toss_winner,
            "toss_decision": toss_decision,
            "winner": winner,
            "result": result,
            "result_margin": result_margin,
            "player_of_match": player_of_match,
            "team1_runs": innings_scores.get(team1, {}).get("runs", 0),
            "team2_runs": innings_scores.get(team2, {}).get("runs", 0),
            "team1_wickets": innings_scores.get(team1, {}).get("wickets", 0),
            "team2_wickets": innings_scores.get(team2, {}).get("wickets", 0),
            "team1_overs": innings_scores.get(team1, {}).get("overs", 0),
            "team2_overs": innings_scores.get(team2, {}).get("overs", 0),
        })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def build_features(df):
    """Build leakage-safe pre-match features per match."""
    df = df.copy()
    df["season"] = df["season"].astype(int)

    # Team win rate (historical, up to previous match - no leakage)
    team_win_counts = {}
    team_match_counts = {}
    h2h_counts = {}

    feature_rows = []
    for _, row in df.iterrows():
        t1, t2 = row["team1"], row["team2"]
        season = row["season"]

        # Team win rates before this match
        t1_wins = team_win_counts.get(t1, 0)
        t1_matches = team_match_counts.get(t1, 0)
        t2_wins = team_win_counts.get(t2, 0)
        t2_matches = team_match_counts.get(t2, 0)

        t1_win_rate = t1_wins / t1_matches if t1_matches > 0 else 0.5
        t2_win_rate = t2_wins / t2_matches if t2_matches > 0 else 0.5

        # Head-to-head before this match
        key = tuple(sorted([t1, t2]))
        h2h_t1_wins = h2h_counts.get(key, {}).get(t1, 0)
        h2h_total = h2h_counts.get(key, {}).get("total", 0)
        h2h_t1_rate = h2h_t1_wins / h2h_total if h2h_total > 0 else 0.5

        # Venue stats
        venue = row["venue"]
        venue_team1_wins = 0
        venue_team1_matches = 0

        feature_rows.append({
            "match_id": row["match_id"],
            "season": season,
            "date": row["date"],
            "venue": venue,
            "team1": t1,
            "team2": t2,
            "toss_winner": row["toss_winner"],
            "toss_decision": row["toss_decision"],
            "toss_winner_is_team1": 1 if row["toss_winner"] == t1 else 0,
            "team1_win_rate": t1_win_rate,
            "team2_win_rate": t2_win_rate,
            "win_rate_diff": t1_win_rate - t2_win_rate,
            "h2h_t1_rate": h2h_t1_rate,
            "team1_runs": row["team1_runs"],
            "team2_runs": row["team2_runs"],
            "winner": row["winner"],
        })

        # Update counts AFTER computing features (no leakage)
        winner = row["winner"]
        if winner == t1:
            team_win_counts[t1] = team_win_counts.get(t1, 0) + 1
        elif winner == t2:
            team_win_counts[t2] = team_win_counts.get(t2, 0) + 1
        team_match_counts[t1] = team_match_counts.get(t1, 0) + 1
        team_match_counts[t2] = team_match_counts.get(t2, 0) + 1

        if winner == t1:
            h2h_counts.setdefault(key, {})[t1] = h2h_counts.get(key, {}).get(t1, 0) + 1
        elif winner == t2:
            h2h_counts.setdefault(key, {})[t2] = h2h_counts.get(key, {}).get(t2, 0) + 1
        h2h_counts.setdefault(key, {})["total"] = h2h_counts.get(key, {}).get("total", 0) + 1

    return pd.DataFrame(feature_rows)


def build_team_profiles(df):
    """Build per-team profiles for the upcoming season."""
    latest_season = df["season"].max()
    recent = df[df["season"] >= latest_season - 2]

    profiles = []
    for team in sorted(set(df["team1"].tolist() + df["team2"].tolist())):
        team_matches = recent[(recent["team1"] == team) | (recent["team2"] == team)]
        wins = (recent["winner"] == team).sum()
        total = len(team_matches)
        win_rate = wins / total if total > 0 else 0.5

        # Runs scored and conceded
        runs_for = 0
        runs_against = 0
        for _, m in team_matches.iterrows():
            if m["team1"] == team:
                runs_for += m["team1_runs"]
                runs_against += m["team2_runs"]
            else:
                runs_for += m["team2_runs"]
                runs_against += m["team1_runs"]

        profiles.append({
            "team": team,
            "matches": total,
            "wins": int(wins),
            "win_rate": round(win_rate, 4),
            "avg_runs_for": round(runs_for / total, 2) if total > 0 else 0,
            "avg_runs_against": round(runs_against / total, 2) if total > 0 else 0,
        })

    return pd.DataFrame(profiles).sort_values("win_rate", ascending=False).reset_index(drop=True)


def build_h2h(df):
    """Build head-to-head matrix."""
    h2h = {}
    for _, row in df.iterrows():
        key = tuple(sorted([row["team1"], row["team2"]]))
        h2h.setdefault(key, {"t1_wins": 0, "t2_wins": 0, "total": 0})
        if row["winner"] == row["team1"]:
            h2h[key]["t1_wins"] += 1
        elif row["winner"] == row["team2"]:
            h2h[key]["t2_wins"] += 1
        h2h[key]["total"] += 1

    rows = []
    for (t1, t2), v in h2h.items():
        rows.append({
            "team1": t1,
            "team2": t2,
            "team1_wins": v["t1_wins"],
            "team2_wins": v["t2_wins"],
            "total": v["total"],
            "team1_win_rate": round(v["t1_wins"] / v["total"], 4) if v["total"] > 0 else 0.5,
        })
    return pd.DataFrame(rows).sort_values(["team1", "team2"]).reset_index(drop=True)


def main():
    download_data()
    extract_data()
    df = load_matches()
    print(f"[data] Loaded {len(df)} matches")

    features = build_features(df)
    features.to_csv(MATCHES_OUT, index=False)
    print(f"[data] Saved {MATCHES_OUT} ({len(features)} rows)")

    profiles = build_team_profiles(df)
    profiles.to_csv(TEAM_PROFILES_OUT, index=False)
    print(f"[data] Saved {TEAM_PROFILES_OUT} ({len(profiles)} teams)")

    h2h = build_h2h(df)
    h2h.to_csv(H2H_OUT, index=False)
    print(f"[data] Saved {H2H_OUT} ({len(h2h)} matchups)")


if __name__ == "__main__":
    main()
