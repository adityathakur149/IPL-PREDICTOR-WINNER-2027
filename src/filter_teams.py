import csv
import os

CURRENT_TEAMS = {"CSK", "MI", "RCB", "KKR", "RR", "DC", "PBKS", "SRH", "LSG", "GT"}
TEAM_MAP = {
    "DD": "DC",
    "KXIP": "PBKS",
    "KXIM": "PBKS",
    "GL": "GT",   # Gujarat Lions -> Gujarat Titans (approx successor)
    "RPS": "CSK", # Rising Pune Supergiant -> drop (not a direct successor)
}

INPUT = os.path.join(os.path.dirname(__file__), "..", "data", "ipl_matches_2008_2025.csv")
OUTPUT = os.path.join(os.path.dirname(__file__), "..", "data", "ipl_matches_current.csv")

rows = []
with open(INPUT, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    for row in reader:
        t1 = TEAM_MAP.get(row["team1"], row["team1"])
        t2 = TEAM_MAP.get(row["team2"], row["team2"])
        tw = TEAM_MAP.get(row["toss_winner"], row["toss_winner"])
        w = TEAM_MAP.get(row["winner"], row["winner"])
        if t1 in CURRENT_TEAMS and t2 in CURRENT_TEAMS and w in CURRENT_TEAMS and tw in CURRENT_TEAMS:
            row["team1"] = t1
            row["team2"] = t2
            row["toss_winner"] = tw
            row["winner"] = w
            rows.append(row)

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Filtered {len(rows)} matches involving current 10 IPL teams")
print("Teams:", sorted(CURRENT_TEAMS))
