from pathlib import Path
import json

import pandas as pd
import geopandas as gpd
import plotly.express as px
import streamlit as st

# ============================================================
# Risk Intelligence — Indore Road Safety Analytics
#
# Expected structure:
# project_root/
#   app.py
#   pages/5_Risk_Intelligence.py
#   scripts/data/indore_thana_accidents_2023.csv
#   scripts/event_log.xlsx
#   scripts/indore_roads.geojson
#   scripts/indore_hospitals.geojson
#   scripts/indore_weather.json
#
# IMPORTANT:
# Accident data is aggregated by police station. Traffic observations
# use R1-R4 IDs with no verified geographic mapping. These sources are
# intentionally NOT joined into a fabricated street-level risk score.
# ============================================================

st.set_page_config(
    page_title="Risk Intelligence | Indore Road Safety",
    page_icon="🧭",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BASE_DIR / "scripts"
DATA_DIR = SCRIPTS_DIR / "data"

ACCIDENT_PATH = DATA_DIR / "indore_thana_accidents_2023.csv"
TRAFFIC_PATH = SCRIPTS_DIR / "event_log.xlsx"
ROADS_PATH = SCRIPTS_DIR / "indore_roads.geojson"
HEALTH_PATH = SCRIPTS_DIR / "indore_hospitals.geojson"
WEATHER_PATH = SCRIPTS_DIR / "indore_weather.json"

st.title("🧭 Risk Intelligence")
st.caption(
    "An explainable road-safety screening dashboard combining available "
    "accident, traffic, road-infrastructure and healthcare indicators."
)

st.warning(
    "This dashboard does not predict crash probability or identify verified "
    "street-level hotspots. Accident counts are aggregated by police station; "
    "traffic road IDs R1–R4 are not geographically mapped. Indicators are "
    "reported separately unless a defensible geographic/time join exists."
)

# --------------------------- Loaders ---------------------------
@st.cache_data(show_spinner="Loading accident and traffic data...")
def load_accidents(path):
    return pd.read_csv(path)

@st.cache_data(show_spinner="Loading traffic observations...")
def load_traffic(path):
    return pd.read_excel(path)

@st.cache_data(show_spinner="Loading geospatial layers...")
def load_geo(path):
    frame = gpd.read_file(path)
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    return frame.to_crs("EPSG:4326")

@st.cache_data(show_spinner="Loading weather summary...")
def load_weather_summary(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj

# --------------------------- File checks ---------------------------
required = {
    "Accident CSV": ACCIDENT_PATH,
    "Traffic event log": TRAFFIC_PATH,
    "Road GeoJSON": ROADS_PATH,
    "Healthcare GeoJSON": HEALTH_PATH,
}
missing = [f"{label}: {path}" for label, path in required.items() if not path.exists()]
if missing:
    st.error("Some required project files are missing:")
    for item in missing:
        st.code(item)
    st.info(
        "Check that the files are in scripts/ and scripts/data/ as shown "
        "in the page header."
    )
    st.stop()

try:
    accidents = load_accidents(str(ACCIDENT_PATH))
    traffic_raw = load_traffic(str(TRAFFIC_PATH))
    roads = load_geo(str(ROADS_PATH))
    healthcare = load_geo(str(HEALTH_PATH))
except Exception as exc:
    st.error("A source dataset could not be loaded.")
    st.exception(exc)
    st.stop()

# --------------------------- Validate accidents ---------------------------
required_accident_cols = [
    "police_station",
    "period",
    "total_accidents",
    "persons_killed",
    "total_injured",
]
missing_accident_cols = [
    col for col in required_accident_cols if col not in accidents.columns
]
if missing_accident_cols:
    st.error(
        "Accident CSV is missing columns: "
        + ", ".join(missing_accident_cols)
    )
    st.stop()

for col in ["total_accidents", "persons_killed", "total_injured"]:
    accidents[col] = pd.to_numeric(accidents[col], errors="coerce")

accidents["police_station"] = accidents["police_station"].astype("string").str.strip()
accidents["period"] = accidents["period"].astype("string").str.strip()
accidents = accidents.dropna(
    subset=["police_station", "period", "total_accidents"]
).copy()

# --------------------------- Validate traffic ---------------------------
traffic = traffic_raw.copy()
traffic.columns = [str(c).strip() for c in traffic.columns]
traffic_required = ["road_id", "delay", "congestion", "timestamp"]
traffic_missing = [c for c in traffic_required if c not in traffic.columns]
if traffic_missing:
    st.error(
        "event_log.xlsx is missing required columns: "
        + ", ".join(traffic_missing)
    )
    st.stop()

traffic["road_id"] = traffic["road_id"].astype("string").str.strip()
traffic["delay"] = pd.to_numeric(traffic["delay"], errors="coerce")
traffic["congestion"] = (
    traffic["congestion"].astype("string").str.strip().str.upper()
)
traffic["timestamp"] = pd.to_datetime(traffic["timestamp"], errors="coerce")
traffic = traffic.dropna(
    subset=["road_id", "delay", "congestion", "timestamp"]
).copy()
traffic["date"] = traffic["timestamp"].dt.date.astype("string")
traffic["hour"] = traffic["timestamp"].dt.hour

# --------------------------- Road/health summaries ---------------------------
if "highway" in roads.columns:
    road_class_counts = (
        roads["highway"].fillna("unknown").astype(str)
        .value_counts()
        .rename_axis("road_class")
        .reset_index(name="feature_count")
    )
else:
    road_class_counts = pd.DataFrame(
        columns=["road_class", "feature_count"]
    )

healthcare = healthcare.copy()
healthcare["amenity_type"] = (
    healthcare["amenity"].fillna("unknown").astype(str).str.lower()
    if "amenity" in healthcare.columns
    else "unknown"
)
healthcare["healthcare_type"] = (
    healthcare["healthcare"].fillna("unknown").astype(str).str.lower()
    if "healthcare" in healthcare.columns
    else "unknown"
)
healthcare["emergency_tag"] = (
    healthcare["emergency"].fillna("").astype(str).str.lower()
    if "emergency" in healthcare.columns
    else ""
)
healthcare["emergency_tag_status"] = "Unknown — not tagged"
healthcare.loc[
    healthcare["emergency_tag"].isin(["yes", "designated"]),
    "emergency_tag_status"
] = "Emergency tag present"
healthcare.loc[
    healthcare["emergency_tag"].eq("no"),
    "emergency_tag_status"
] = "Tagged emergency=no"

# --------------------------- Sidebar ---------------------------
st.sidebar.header("Risk screening filters")

period_options = sorted(accidents["period"].dropna().unique().tolist())
selected_periods = st.sidebar.multiselect(
    "Accident reporting period",
    period_options,
    default=period_options,
)

station_options = sorted(accidents["police_station"].dropna().unique().tolist())
selected_stations = st.sidebar.multiselect(
    "Police stations",
    station_options,
    default=station_options,
)

traffic_roads = sorted(traffic["road_id"].dropna().unique().tolist())
selected_traffic_roads = st.sidebar.multiselect(
    "Traffic road IDs",
    traffic_roads,
    default=traffic_roads,
)

accident_view = accidents[
    accidents["period"].isin(selected_periods)
    & accidents["police_station"].isin(selected_stations)
].copy()

traffic_view = traffic[
    traffic["road_id"].isin(selected_traffic_roads)
].copy()

if accident_view.empty:
    st.warning("No accident records match the selected filters.")
    st.stop()
if traffic_view.empty:
    st.warning("No traffic records match the selected filters.")
    st.stop()

# --------------------------- KPI row ---------------------------
total_accidents = accident_view["total_accidents"].sum()
total_killed = accident_view["persons_killed"].sum()
total_injured = accident_view["total_injured"].sum()
station_count = accident_view["police_station"].nunique()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Reported accidents", f"{total_accidents:,.0f}")
k2.metric("Persons killed", f"{total_killed:,.0f}")
k3.metric("Persons injured", f"{total_injured:,.0f}")
k4.metric("Police stations represented", f"{station_count:,}")

st.caption(
    "KPIs sum the selected station-period rows. If multiple periods are selected, "
    "the result is a combined total for those reporting periods."
)

# --------------------------- Accident risk screening ---------------------------
st.divider()
st.subheader("1. Police-station accident burden")

station_summary = (
    accident_view.groupby("police_station", as_index=False)
    .agg(
        reported_accidents=("total_accidents", "sum"),
        persons_killed=("persons_killed", "sum"),
        persons_injured=("total_injured", "sum"),
    )
)
station_summary["deaths_per_100_reported_accidents"] = (
    station_summary["persons_killed"]
    / station_summary["reported_accidents"].replace(0, pd.NA)
    * 100
)

station_summary = station_summary.sort_values(
    "reported_accidents", ascending=False
)

c1, c2 = st.columns(2)
with c1:
    fig_acc = px.bar(
        station_summary.head(15).sort_values("reported_accidents"),
        x="reported_accidents",
        y="police_station",
        orientation="h",
        title="Top 15 stations by reported accident count",
        labels={
            "reported_accidents": "Reported accidents",
            "police_station": "Police station",
        },
        text_auto=True,
    )
    st.plotly_chart(fig_acc, width="stretch")

with c2:
    fig_killed = px.bar(
        station_summary.sort_values("persons_killed", ascending=False)
        .head(15).sort_values("persons_killed"),
        x="persons_killed",
        y="police_station",
        orientation="h",
        title="Top 15 stations by persons killed",
        labels={
            "persons_killed": "Persons killed",
            "police_station": "Police station",
        },
        text_auto=True,
    )
    st.plotly_chart(fig_killed, width="stretch")

fig_severity = px.scatter(
    station_summary,
    x="reported_accidents",
    y="persons_killed",
    size="persons_injured",
    hover_name="police_station",
    title="Accident burden vs fatalities by police station",
    labels={
        "reported_accidents": "Reported accidents",
        "persons_killed": "Persons killed",
        "persons_injured": "Persons injured (bubble size)",
    },
)
st.plotly_chart(fig_severity, width="stretch")

st.markdown("**Police-station screening table**")
st.dataframe(
    station_summary,
    width="stretch",
    hide_index=True,
)

st.caption(
    "These are absolute counts, not exposure-adjusted risk rates. Police-station "
    "population, road length, traffic volume and vehicle-kilometres are unavailable."
)

# --------------------------- Traffic risk indicators ---------------------------
st.divider()
st.subheader("2. Traffic congestion and delay indicators")

t1, t2, t3 = st.columns(3)
t1.metric("Traffic observations", f"{len(traffic_view):,}")
t2.metric("Mean recorded delay value", f"{traffic_view['delay'].mean():.2f}")
t3.metric("Most frequent congestion label", traffic_view["congestion"].mode().iloc[0])

st.caption(
    "Delay units and congestion-label generation rules are undocumented. "
    "Do not interpret the delay as seconds or minutes."
)

traffic_summary = (
    traffic_view.groupby("road_id", as_index=False)
    .agg(
        observations=("delay", "size"),
        mean_delay=("delay", "mean"),
        median_delay=("delay", "median"),
    )
)
traffic_labels = (
    traffic_view.groupby(["road_id", "congestion"])
    .size()
    .reset_index(name="observations")
)

tc1, tc2 = st.columns(2)
with tc1:
    fig_delay = px.bar(
        traffic_summary.sort_values("mean_delay"),
        x="road_id",
        y="mean_delay",
        text_auto=".2f",
        title="Mean recorded delay by supplied road ID",
        labels={"road_id": "Road ID", "mean_delay": "Recorded delay value"},
    )
    st.plotly_chart(fig_delay, width="stretch")
with tc2:
    fig_labels = px.bar(
        traffic_labels,
        x="road_id",
        y="observations",
        color="congestion",
        barmode="stack",
        title="Congestion labels by supplied road ID",
        labels={"road_id": "Road ID", "observations": "Observations"},
    )
    st.plotly_chart(fig_labels, width="stretch")

st.warning(
    "Traffic IDs R1–R4 have no verified real-world road names or coordinates. "
    "These observations cannot currently be assigned to police-station areas "
    "or joined to the accident records."
)

# --------------------------- Infrastructure context ---------------------------
st.divider()
st.subheader("3. Road infrastructure context")

r1, r2 = st.columns(2)
r1.metric("Mapped road features", f"{len(roads):,}")
r2.metric(
    "Road features with maxspeed tag",
    f"{int(roads['maxspeed'].notna().sum()):,}"
    if "maxspeed" in roads.columns else "Not available",
)

if not road_class_counts.empty:
    fig_roads = px.bar(
        road_class_counts.head(12).sort_values("feature_count"),
        x="feature_count",
        y="road_class",
        orientation="h",
        title="Mapped road features by OSM highway class",
        labels={
            "feature_count": "Feature count",
            "road_class": "OSM highway class",
        },
        text_auto=True,
    )
    st.plotly_chart(fig_roads, width="stretch")

tag_columns = [c for c in ["name", "maxspeed", "lanes", "oneway", "surface"] if c in roads.columns]
if tag_columns:
    rows = []
    for col in tag_columns:
        missing_count = int(roads[col].isna().sum())
        rows.append({
            "attribute": col,
            "missing_features": missing_count,
            "available_features": len(roads) - missing_count,
            "missing_percent": round(missing_count / max(len(roads), 1) * 100, 1),
        })
    tag_quality = pd.DataFrame(rows)
    st.markdown("**Road attribute completeness**")
    st.dataframe(tag_quality, width="stretch", hide_index=True)

# --------------------------- Healthcare context ---------------------------
st.divider()
st.subheader("4. Healthcare availability mapping context")

h1, h2, h3 = st.columns(3)
h1.metric("Mapped healthcare features", f"{len(healthcare):,}")
h2.metric(
    "Emergency tag present",
    f"{(healthcare['emergency_tag_status'] == 'Emergency tag present').sum():,}",
)
h3.metric(
    "Emergency status unknown",
    f"{(healthcare['emergency_tag_status'] == 'Unknown — not tagged').sum():,}",
)

health_status_counts = (
    healthcare["emergency_tag_status"].value_counts()
    .rename_axis("tag_status")
    .reset_index(name="facility_features")
)
fig_health = px.bar(
    health_status_counts,
    x="tag_status",
    y="facility_features",
    title="Healthcare features by emergency-tag status",
    labels={
        "tag_status": "OSM tag interpretation",
        "facility_features": "Mapped features",
    },
    text_auto=True,
)
st.plotly_chart(fig_health, width="stretch")

st.caption(
    "Emergency tags are mapping attributes. Missing tags mean unknown, not "
    "that emergency services are unavailable. Facility counts do not establish "
    "clinical capability, operating hours or bed capacity."
)

# --------------------------- Screening priorities ---------------------------
st.divider()
st.subheader("5. Explainable screening priorities")

st.markdown(
    """
    The following station ranking is a **descriptive prioritisation**, not a
    statistically validated risk score. It uses only observed accident counts
    and fatalities from the selected police-station reporting periods.
    """
)

priority = station_summary.copy()
if not priority.empty:
    # Rank-based labels avoid arbitrary numeric weights.
    priority["accident_rank"] = priority["reported_accidents"].rank(
        ascending=False, method="min"
    )
    priority["fatality_rank"] = priority["persons_killed"].rank(
        ascending=False, method="min"
    )
    priority["combined_descriptive_rank"] = (
        priority["accident_rank"] + priority["fatality_rank"]
    )
    priority = priority.sort_values(
        ["combined_descriptive_rank", "reported_accidents"],
        ascending=[True, False],
    )

    n = len(priority)
    # Equal-count groups: labels indicate relative rank in the current selection.
    if n >= 3:
        priority["screening_priority"] = pd.qcut(
            priority["combined_descriptive_rank"].rank(method="first"),
            q=min(3, n),
            labels=["Higher relative priority", "Middle relative priority", "Lower relative priority"],
        )
    else:
        priority["screening_priority"] = "Insufficient stations for grouping"

    st.dataframe(
        priority[
            [
                "police_station",
                "reported_accidents",
                "persons_killed",
                "persons_injured",
                "combined_descriptive_rank",
                "screening_priority",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download station screening table (CSV)",
        data=priority.to_csv(index=False).encode("utf-8"),
        file_name="indore_station_screening_priorities.csv",
        mime="text/csv",
    )

# --------------------------- Data limitations ---------------------------
st.divider()
st.subheader("6. Data integration status")

integration = pd.DataFrame([
    {
        "source": "Accident police-station summaries",
        "available": "Yes",
        "current use": "Station-level descriptive analysis",
        "integration limitation": "No exact crash coordinates or exposure denominator",
    },
    {
        "source": "Traffic event log",
        "available": "Yes",
        "current use": "R1–R4 descriptive analysis",
        "integration limitation": "Road IDs not mapped; units and label rules unverified",
    },
    {
        "source": "OSM road network",
        "available": "Yes",
        "current use": "Infrastructure context and routing prototype",
        "integration limitation": "Sparse speed, one-way and road-name attributes",
    },
    {
        "source": "OSM healthcare features",
        "available": "Yes",
        "current use": "Healthcare mapping context",
        "integration limitation": "Clinical/emergency capability not independently verified",
    },
    {
        "source": "Weather time series",
        "available": "File expected, not loaded on this page",
        "current use": "Not included in risk ranking",
        "integration limitation": "Single city-centre point; no crash-event temporal join",
    },
])
st.dataframe(integration, width="stretch", hide_index=True)

st.info(
    "The accident summaries cover 2023 reporting periods, while the supplied "
    "traffic observations are from 2026. They should not be combined into a "
    "causal or contemporaneous street-level risk score."
)

st.caption(
    "Project methodology: observed statistics, traffic indicators, infrastructure "
    "context and healthcare mapping are kept separate until verified spatial "
    "identifiers, compatible time periods and defensible exposure measures exist."
)
