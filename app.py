"""
app.py — Streamlit web app for Miami rent prediction.

Run:  streamlit run app.py
"""
import json
import pickle

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predict import compare_zips, predict_rent

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Miami Rent Predictor",
    page_icon="🏖️",
    layout="wide",
)

# ── static data ───────────────────────────────────────────────────────────────
_rent_df = pd.read_csv("data/miami_rent_data.csv", dtype={"zip_code": str})
ZIP_LOOKUP = pd.read_csv("data/zip_lookup.csv", dtype={"zip_code": str})
NEIGHBORHOOD_MAP = dict(zip(_rent_df["zip_code"], _rent_df["neighborhood"]))
ALL_ZIPS = sorted(ZIP_LOOKUP["zip_code"].tolist())

SAMPLE_ZIPS = [
    "33139", "33149", "33131", "33109", "33140",
    "33133", "33134", "33101", "33137", "33143",
    "33172", "33180",
]

# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🏠 Property Details")
zip_options = {f"{z} — {NEIGHBORHOOD_MAP.get(z, z)}": z for z in ALL_ZIPS}
selected_label = st.sidebar.selectbox("ZIP Code", list(zip_options.keys()))
selected_zip = zip_options[selected_label]

bedrooms = st.sidebar.slider("Bedrooms", 1, 4, 2)
bathrooms = st.sidebar.slider("Bathrooms", 1, 4, 2)
sqft = st.sidebar.slider("Square Feet", 400, 3500, 1200, step=50)
year_built = st.sidebar.slider("Year Built", 1950, 2024, 2005)
amenities = st.sidebar.slider("Amenities Score", 1, 10, 5)

# ── prediction ────────────────────────────────────────────────────────────────
result = predict_rent(selected_zip, bedrooms, bathrooms, sqft, year_built, amenities)

# ── header ────────────────────────────────────────────────────────────────────
st.title("🏖️ Miami Rent Predictor")
st.caption(f"Showing results for **{selected_label}**")

# ── metric cards ──────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
col1.metric(
    "Predicted Monthly Rent",
    f"${result['predicted_rent']:,.0f}",
)
col2.metric(
    "Confidence Range",
    f"${result['range_low']:,.0f} – ${result['range_high']:,.0f}",
)
col3.metric(
    "Walk Score",
    f"{result['walk_score']} / 100",
    delta=f"Median income ${result['median_income']:,}",
)

st.divider()

# ── bar chart: compare 12 sample zips ────────────────────────────────────────
compare_list = (
    SAMPLE_ZIPS if selected_zip in SAMPLE_ZIPS
    else SAMPLE_ZIPS[:11] + [selected_zip]
)
comp_df = compare_zips(compare_list, bedrooms, bathrooms, sqft, year_built, amenities)
comp_df["label"] = comp_df["zip_code"].map(
    lambda z: f"{z} {NEIGHBORHOOD_MAP.get(z, z)}"
)
comp_df["color"] = comp_df["zip_code"].apply(
    lambda z: "#1a3a6b" if z == selected_zip else "#4e9af1"
)

fig_bar = go.Figure(
    go.Bar(
        x=comp_df["label"],
        y=comp_df["predicted_rent"],
        marker_color=comp_df["color"].tolist(),
        text=comp_df["predicted_rent"].apply(lambda v: f"${v:,.0f}"),
        textposition="outside",
    )
)
fig_bar.update_layout(
    title="Predicted Rent Across Sample ZIP Codes",
    xaxis_title="ZIP Code",
    yaxis_title="Monthly Rent ($)",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
    height=420,
)
st.plotly_chart(fig_bar, use_container_width=True)

# ── scatter: rent vs median income ───────────────────────────────────────────
all_df = compare_zips(ALL_ZIPS, bedrooms, bathrooms, sqft, year_built, amenities)
all_df["neighborhood"] = all_df["zip_code"].map(NEIGHBORHOOD_MAP)

fig_scatter = px.scatter(
    all_df,
    x="median_income",
    y="predicted_rent",
    text="zip_code",
    color="walk_score",
    color_continuous_scale="Blues",
    labels={
        "median_income": "Median Household Income ($)",
        "predicted_rent": "Predicted Rent ($)",
        "walk_score": "Walk Score",
    },
    title="Rent vs. Median Income — All 38 Miami-Dade ZIPs",
    hover_data=["neighborhood", "walk_score"],
    height=450,
)
# highlight selected zip as a star
sel_row = all_df[all_df["zip_code"] == selected_zip]
if not sel_row.empty:
    fig_scatter.add_trace(
        go.Scatter(
            x=sel_row["median_income"],
            y=sel_row["predicted_rent"],
            mode="markers",
            marker=dict(
                symbol="star", size=18, color="#1a3a6b",
                line=dict(width=1, color="white")
            ),
            name=f"{selected_zip} (selected)",
            hovertext=sel_row["neighborhood"].values[0],
        )
    )
fig_scatter.update_traces(textposition="top center", selector=dict(mode="markers+text"))
st.plotly_chart(fig_scatter, use_container_width=True)

# ── feature importance (expandable) ──────────────────────────────────────────
with st.expander("📊 Model Feature Importance"):
    with open("models/rent_model.pkl", "rb") as f:
        _model = pickle.load(f)
    with open("models/metrics.json") as f:
        metrics = json.load(f)

    feat_names = [
        "Bedrooms", "Bathrooms", "Sqft", "Year Built",
        "Amenities Score", "Median Income", "Pop Density",
        "Walk Score", "ZIP (encoded)",
    ]
    importances = _model.feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feat_names, "Importance": importances})
        .sort_values("Importance", ascending=True)
    )
    fig_fi = px.bar(
        fi_df, x="Importance", y="Feature", orientation="h",
        title=f"Feature Importance  |  R²={metrics['r2']}  MAE=${metrics['mae']}/mo",
        color="Importance", color_continuous_scale="Blues",
    )
    fig_fi.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig_fi, use_container_width=True)
    col_a, col_b = st.columns(2)
    col_a.metric("Model R²", metrics["r2"])
    col_b.metric("MAE", f"${metrics['mae']}/mo")
