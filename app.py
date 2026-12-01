
import streamlit as st
import pandas as pd
import geopandas as gpd
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Indore Road Safety Intelligence",
    page_icon="🚦",
    layout="wide"
)

# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "scripts" / "data"

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_accidents():
    file_path = DATA / "indore_thana_accidents_2023.csv"

    if not file_path.exists():
        st.error(f"Dataset not found: {file_path}")
        st.stop()

    return pd.read_csv(file_path)


accidents = load_accidents()

# --------------------------------------------------
# 4. DASHBOARD HEADER
# --------------------------------------------------

st.title("🚦 Indore Road Safety Intelligence")
st.caption("Road Accident Hotspot & Emergency Risk Analytics")

# --------------------------------------------------
# 5. SIDEBAR FILTER
# --------------------------------------------------

st.sidebar.title("Navigation")

periods = ["All"] + sorted(
    accidents["period"].dropna().unique().tolist()
)

selected_period = st.sidebar.selectbox(
    "Reporting period",
    periods
)

if selected_period != "All":
    df = accidents[accidents["period"] == selected_period]
else:
    df = accidents.copy()

# --------------------------------------------------
# 6. KPI METRICS
# --------------------------------------------------

c1, c2, c3 = st.columns(3)

c1.metric(
    "Reported accidents",
    f"{df['total_accidents'].sum():,}"
)

c2.metric(
    "Persons killed",
    f"{df['persons_killed'].sum():,}"
)

c3.metric(
    "Persons injured",
    f"{df['total_injured'].sum():,}"
)

st.divider()

# --------------------------------------------------
# 7. POLICE STATION ANALYSIS
# --------------------------------------------------

station_data = (
    df.groupby("police_station", as_index=False)
    ["total_accidents"]
    .sum()
    .sort_values("total_accidents", ascending=False)
)

fig = px.bar(
    station_data.head(15),
    x="total_accidents",
    y="police_station",
    orientation="h",
    title="Police Stations with Highest Reported Accident Counts",
    labels={
        "total_accidents": "Reported accidents",
        "police_station": "Police station"
    }
)

fig.update_layout(
    yaxis={"categoryorder": "total ascending"}
)

st.plotly_chart(fig, width="stretch")

# --------------------------------------------------
# 8. ACCIDENT RECORDS
# --------------------------------------------------

st.subheader("Accident Records")

st.dataframe(
    df,
    width="stretch",
    hide_index=True
)
