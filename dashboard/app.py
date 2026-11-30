"""Texas Economic Indicators: forecasting dashboard.

Run:  streamlit run dashboard/app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title="Texas indicator forecasts", page_icon="📈", layout="wide")

# ---------------------------------------------------------------- constants
UNITS = {
    "Nonfarm employment": "thousand jobs",
    "WTI crude oil": "USD per barrel",
    "House Price Index": "index points",
    "Real personal income growth": "% change",
}
HORIZON = {
    "Nonfarm employment": "3 months ahead",
    "WTI crude oil": "1 month ahead",
    "House Price Index": "1 quarter ahead",
    "Real personal income growth": "1 year ahead",
}
COLORS = {
    "Actual": "#1c2528",
    "Persistence": "#8a97a0",
    "Linear Regression": "#1d5c63",
    "XGBoost": "#d08a1f",
    "XGBoost (change model)": "#a4551d",
}
NOTES = {
    "Nonfarm employment": "Persistence wins. Employment trends upward, and the other two models "
                          "cannot extrapolate past what they saw in training.",
    "WTI crude oil": "Linear regression is best, but every model missed the February 2026 price jump "
                     "and only caught up a month later.",
    "House Price Index": "Linear regression is best. XGBoost on raw index levels flatlines; predicting "
                         "the quarterly change instead brings it back to about the same accuracy.",
    "Real personal income growth": "Only 3 annual test points, so treat the ranking as indicative. "
                                   "Linear regression has the lowest error.",
}


@st.cache_data
def load():
    pred = pd.read_csv(DATA / "predictions.csv", parse_dates=["date", "origin_date"])
    met = pd.read_csv(DATA / "metrics.csv")
    hist = pd.read_csv(DATA / "history.csv", parse_dates=["date"])
    return pred, met, hist


pred, met, hist = load()
indicators = list(UNITS)


def style(fig, ytitle, height=430):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.1, x=0),
        yaxis_title=ytitle, xaxis_title=None, hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="#c9d0d2")
    fig.update_yaxes(gridcolor="#e3e8e8", zeroline=False)
    return fig


def best_model(ind):
    m = met[met.indicator == ind]
    return m.loc[m["MAE"].idxmin()]


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Controls")
    ind = st.selectbox("Indicator", indicators)
    avail = list(pred[pred.indicator == ind]["model"].unique())
    models = st.multiselect("Models to show", avail, default=avail)
    tp = pred[pred.indicator == ind]
    lo, hi = tp["date"].min().to_pydatetime(), tp["date"].max().to_pydatetime()
    if lo < hi:
        rng = st.slider("Test period", lo, hi, (lo, hi), format="MMM YYYY")
    else:
        rng = (lo, hi)
    st.caption("Models are trained on the first 80% of each series and scored on the "
               "last 20% (chronological split).")

# ---------------------------------------------------------------- header
st.title("Texas economic indicators: forecast results")
st.write("Persistence, linear regression and XGBoost compared on four Texas indicators. "
         "Lower MAE and RMSE are better.")

# ---------------------------------------------------------------- summary row
cols = st.columns(len(indicators))
for c, i in zip(cols, indicators):
    b = best_model(i)
    c.metric(i, b["model"], f"MAE {b['MAE']:.2f}", delta_color="off")
st.caption("Best model per indicator, by test MAE.")

tab_trend, tab_fc, tab_perf, tab_find = st.tabs(
    ["Trend", "Forecast vs actual", "Model performance", "Findings"])

# ---------------------------------------------------------------- trend
with tab_trend:
    st.subheader(f"{ind} over time")
    h = hist[hist.indicator == ind].sort_values("date")
    t0 = tp["date"].min()
    fig = go.Figure(go.Scatter(x=h["date"], y=h["value"], mode="lines",
                               line=dict(color=COLORS["Actual"], width=2), name=ind))
    fig.add_vrect(x0=t0, x1=h["date"].max(), fillcolor="#1d5c63", opacity=0.08, line_width=0,
                  annotation_text="test period", annotation_position="top left")
    st.plotly_chart(style(fig, UNITS[ind]), use_container_width=True)
    a, b_, c_ = st.columns(3)
    a.metric("Latest value", f"{h['value'].iloc[-1]:,.2f}", help=f"{h['date'].iloc[-1]:%b %Y}")
    b_.metric("Series high", f"{h['value'].max():,.2f}", help=f"{h.loc[h['value'].idxmax(), 'date']:%b %Y}")
    c_.metric("Series low", f"{h['value'].min():,.2f}", help=f"{h.loc[h['value'].idxmin(), 'date']:%b %Y}")
    st.caption(f"Forecast horizon: {HORIZON[ind]}. Unit: {UNITS[ind]}.")

# ---------------------------------------------------------------- forecast
with tab_fc:
    st.subheader(f"{ind}: {HORIZON[ind]}")
    sel = tp[(tp["date"] >= rng[0]) & (tp["date"] <= rng[1])]
    act = sel.drop_duplicates("date").sort_values("date")
    fig = go.Figure(go.Scatter(x=act["date"], y=act["actual"], name="Actual", mode="lines+markers",
                               line=dict(color=COLORS["Actual"], width=3), marker=dict(size=5)))
    for m in models:
        s = sel[sel.model == m].sort_values("date")
        fig.add_trace(go.Scatter(x=s["date"], y=s["prediction"], name=m, mode="lines",
                                 line=dict(color=COLORS.get(m, "#555"), width=2,
                                           dash="dot" if m == "Persistence" else "solid")))
    st.plotly_chart(style(fig, UNITS[ind]), use_container_width=True)

    st.subheader("Residuals (actual minus predicted)")
    fig = go.Figure()
    for m in models:
        s = sel[sel.model == m].sort_values("date")
        fig.add_trace(go.Bar(x=s["date"], y=s["residual"], name=m,
                             marker_color=COLORS.get(m, "#555")))
    fig.add_hline(y=0, line_color="#1c2528", line_width=1)
    fig.update_layout(barmode="group")
    st.plotly_chart(style(fig, UNITS[ind], 320), use_container_width=True)
    st.caption("Bars above zero mean the model predicted too low; below zero, too high.")

# ---------------------------------------------------------------- performance
with tab_perf:
    st.subheader(f"{ind}: error metrics on the test period")
    m = met[met.indicator == ind].set_index("model")[["MAE", "RMSE", "R2", "test_points"]]
    m["test_points"] = m["test_points"].astype(int)
    m = m.rename(columns={"R2": "R²", "test_points": "Test points"})
    st.dataframe(
        m.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}"})
         .highlight_min(subset=["MAE", "RMSE"], color="#cfe3df")
         .highlight_max(subset=["R²"], color="#cfe3df"),
        use_container_width=True)
    st.info(NOTES[ind])

    st.subheader("All indicators: error relative to persistence")
    st.write("Each bar is a model's MAE divided by the persistence MAE for the same indicator. "
             "Below 1.0 beats the baseline.")
    rel = met.copy()
    base = rel[rel.model == "Persistence"].set_index("indicator")["MAE"]
    rel["ratio"] = rel["MAE"] / rel["indicator"].map(base)
    rel = rel[rel.model != "Persistence"]
    fig = go.Figure()
    for mdl in ["Linear Regression", "XGBoost", "XGBoost (change model)"]:
        s = rel[rel.model == mdl]
        fig.add_trace(go.Bar(x=s["indicator"], y=s["ratio"], name=mdl,
                             marker_color=COLORS[mdl],
                             text=[f"{v:.2f}" for v in s["ratio"]], textposition="outside"))
    fig.add_hline(y=1, line_dash="dash", line_color="#1c2528",
                  annotation_text="persistence = 1.0", annotation_position="top left")
    fig.update_layout(barmode="group")
    fig.update_yaxes(type="log", title="MAE vs persistence (log scale)")
    st.plotly_chart(style(fig, "MAE vs persistence (log scale)", 420), use_container_width=True)

    with st.expander("Full metrics table"):
        st.dataframe(met.round(4), use_container_width=True, hide_index=True)
        st.download_button("Download metrics CSV", met.to_csv(index=False), "metrics.csv", "text/csv")

# ---------------------------------------------------------------- findings
with tab_find:
    st.subheader("Key findings")
    st.markdown(
        "- **No single model won everywhere.** Linear regression was best on oil, home prices and "
        "income growth; persistence was best on employment.\n"
        "- **Trending series broke the complex models.** On employment, linear regression and XGBoost "
        "scored far below persistence because they cannot extrapolate a rising trend.\n"
        "- **Predicting change fixed XGBoost on housing.** The level model had an R² of -2.33; the "
        "change model matched linear regression (MAE 5.06 vs 4.94).\n"
        "- **Linear regression's gain was modest.** It cut MAE by 26% on housing and about 9% on oil.\n"
        "- **Nobody saw the 2026 oil spike coming.** All models missed the jump from about $64 to $91 "
        "in February 2026.\n"
        "- **Income growth is a weak test.** Only 3 annual test points, and every R² is negative.")
    st.subheader("Discussion")
    st.write("Using this month's value as next month's forecast works well for steady, rising series "
             "like jobs and home prices. Linear regression helps a little for oil and home prices. "
             "XGBoost never beat the simpler models, likely because of the small datasets. "
             "No model predicted the 2026 oil spike.")
    st.subheader("Conclusion")
    st.write("Simple models were the most reliable here: linear regression for oil, housing and income "
             "growth, persistence for employment. XGBoost needs differenced targets, more data and "
             "tuning before it can compete.")
    st.caption("Not modeled yet: unemployment rate and the Dallas Fed manufacturing index "
               "(used only as predictors).")
