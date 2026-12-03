"""Streamlit dashboard for IPL 2027 title prediction."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(page_title="IPL 2027 Winner Predictor", page_icon=":cricket:", layout="wide")

st.title(":cricket: IPL 2027 Winner Predictor")
st.markdown("Monte Carlo simulation of the IPL 2027 season with an ensemble ML match-outcome model.")

# Load outputs
odds_path = OUTPUT_DIR / "ipl_2027_winner_probabilities.csv"
metrics_path = OUTPUT_DIR / "model_metrics.json"
comparison_path = OUTPUT_DIR / "model_method_comparison.json"

if not odds_path.exists():
    st.warning("Run `python src/predict_ipl_2027.py --simulations 5000` to generate predictions first.")
    st.stop()

odds_df = __import__("pandas").read_csv(odds_path)

# ---- Title odds chart ----
st.subheader(":trophy: IPL 2027 Title Odds")

fig = go.Figure()
fig.add_trace(go.Bar(
    x=odds_df["team"],
    y=odds_df["winner_probability"],
    marker_color=["#FF6B6B" if i == 0 else "#4ECDC4" for i in range(len(odds_df))],
    text=[f"{p:.1%}" for p in odds_df["winner_probability"]],
    textposition="outside",
))
fig.update_layout(
    xaxis_title="Team",
    yaxis_title="Title Win Probability",
    yaxis_tickformat=".0%",
    height=400,
    showlegend=False,
    margin=dict(l=20, r=20, t=40, b=20),
)
st.plotly_chart(fig, use_container_width=True)

# ---- Ranking table ----
st.subheader(":bar_chart: Full Ranking")
odds_df_display = odds_df.copy()
odds_df_display["winner_probability"] = odds_df_display["winner_probability"].apply(lambda x: f"{x:.1%}")
odds_df_display.columns = ["Team", "Title Probability"]
odds_df_display.index = range(1, len(odds_df_display) + 1)
st.table(odds_df_display)

# ---- Model metrics ----
st.divider()
st.subheader(":microscope: Model Metrics")

if metrics_path.exists():
    import json
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{metrics.get('accuracy', 'N/A')}")
    col2.metric("Log Loss", f"{metrics.get('log_loss', 'N/A')}")
    col3.metric("Brier Score", f"{metrics.get('brier_score', 'N/A')}")

if comparison_path.exists():
    import json
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    methods = list(comparison.keys())
    avg_accs = [comparison[m].get("avg_accuracy", 0) for m in methods]

    fig2 = px.bar(
        x=methods,
        y=avg_accs,
        labels={"x": "Method", "y": "Avg. Accuracy"},
        title="Walk-Forward Validation: Average Accuracy by Method",
        color=avg_accs,
        color_continuous_scale="Viridis",
    )
    fig2.update_layout(height=350, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

# ---- Match predictor ----
st.divider()
st.subheader(":vs: Match Predictor")

import sys
sys.path.insert(0, str(BASE_DIR / "src"))

from predict_ipl_2027 import load_model, predict_match_proba
import pandas as pd

model, le, classes, features = load_model()
team_stats = pd.read_csv(DATA_DIR / "ipl_team_profiles_2027_real.csv")
h2h_df = pd.read_csv(DATA_DIR / "ipl_h2h_real_2025.csv")

teams = sorted(team_stats["team"].tolist())

col1, col2, col3 = st.columns(3)
t1 = col1.selectbox("Team 1", teams, index=0)
t2 = col2.selectbox("Team 2", teams, index=1)
toss = col3.selectbox("Toss Winner", ["None"] + teams, index=0)

if t1 != t2:
    toss_winner = toss if toss != "None" else None
    p1 = predict_match_proba(model, le, classes, t1, t2, team_stats, h2h_df, toss_winner)
    p2 = 1 - p1

    colA, colB = st.columns(2)
    colA.metric(t1, f"{p1:.1%}")
    colB.metric(t2, f"{p2:.1%}")

    fig3 = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p1 * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"{t1} Win Probability"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#FF6B6B"},
               "steps": [{"range": [0, 50], "color": "#e0e0e0"}, {"range": [50, 100], "color": "#4ECDC4"}]}))
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Select two different teams to see match probabilities.")

st.caption("Model trained on IPL 2008–2025 data. Predictions are simulations, not guarantees.")
