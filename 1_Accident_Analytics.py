from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ============================================================
# Accident Analytics — Indore Road Safety Intelligence
# Expected location:
# project_root/
#   app.py
#   pages/1_Accident_Analytics.py
#   scripts/data/indore_thana_accidents_2023.csv
# ============================================================

st.set_page_config(
    page_title="Accident Analytics | Indore Road Safety",
    page_icon="🚑",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
ACCIDENTS_PATH = BASE_DIR / "scripts" / "data" / "indore_thana_accidents_2023.csv"


@st.cache_data(show_spinner="Loading accident records...")
def load_accidents(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Accident CSV not found: {path}")

    data = pd.read_csv(path)

    required = [
        "police_station",
        "period",
        "fatal_accidents",
        "persons_killed",
        "serious_accidents",
        "serious_injured",
        "minor_accidents",
        "minor_injured",
        "no_injury_accidents",
        "total_accidents",
        "total_injured",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing)
        )

    numeric_columns = [
        "fatal_accidents",
        "persons_killed",
        "serious_accidents",
        "serious_injured",
        "minor_accidents",
        "minor_injured",
        "no_injury_accidents",
        "total_accidents",
        "total_injured",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["police_station"] = data["police_station"].fillna("Unknown")
    data["period"] = data["period"].fillna("Unknown")
    return data


if not ACCIDENTS_PATH.exists():
    st.error(f"Accident dataset not found: {ACCIDENTS_PATH}")
    st.info(
        "Expected location: scripts/data/indore_thana_accidents_2023.csv "
        "inside the project folder."
    )
    st.stop()

try:
    accidents = load_accidents(str(ACCIDENTS_PATH))
except Exception as error:
    st.exception(error)
    st.stop()

# ----------------------------- Header -----------------------------
st.title("🚑 Accident Analytics")
st.caption(
    "Police-station-level analysis of reported road accidents, deaths and injuries."
)

st.info(
    "Geographic resolution: police station. These records do not contain "
    "verified crash coordinates, so this page does not identify individual "
    "crash locations or street-level hotspots."
)

# ----------------------------- Filters -----------------------------
st.sidebar.header("Accident filters")

available_periods = sorted(accidents["period"].dropna().unique().tolist())
selected_periods = st.sidebar.multiselect(
    "Reporting period",
    options=available_periods,
    default=available_periods,
)

available_stations = sorted(
    accidents["police_station"].dropna().unique().tolist()
)
selected_stations = st.sidebar.multiselect(
    "Police stations",
    options=available_stations,
    default=available_stations,
)

filtered = accidents[
    accidents["period"].isin(selected_periods)
    & accidents["police_station"].isin(selected_stations)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters. Change the filters to continue.")
    st.stop()

# ----------------------------- KPIs -----------------------------
total_accidents = int(filtered["total_accidents"].sum(skipna=True))
total_killed = int(filtered["persons_killed"].sum(skipna=True))
total_injured = int(filtered["total_injured"].sum(skipna=True))
station_count = int(filtered["police_station"].nunique())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Reported accidents", f"{total_accidents:,}")
k2.metric("Persons killed", f"{total_killed:,}")
k3.metric("Persons injured", f"{total_injured:,}")
k4.metric("Police stations", f"{station_count:,}")

st.divider()

# ----------------------------- Severity summaries -----------------------------
severity = pd.DataFrame(
    {
        "Accident category": [
            "Fatal",
            "Serious injury",
            "Minor injury",
            "No injury",
        ],
        "Reported accidents": [
            filtered["fatal_accidents"].sum(),
            filtered["serious_accidents"].sum(),
            filtered["minor_accidents"].sum(),
            filtered["no_injury_accidents"].sum(),
        ],
    }
)

left, right = st.columns(2)

with left:
    st.subheader("Reported accidents by severity category")
    severity_fig = px.bar(
        severity,
        x="Accident category",
        y="Reported accidents",
        color="Accident category",
        text_auto=",",
        title="Severity-category counts",
    )
    severity_fig.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Reported accidents",
    )
    st.plotly_chart(severity_fig, width="stretch")

with right:
    st.subheader("Accident category composition")
    severity_pie = px.pie(
        severity,
        names="Accident category",
        values="Reported accidents",
        hole=0.48,
    )
    st.plotly_chart(severity_pie, width="stretch")

# ----------------------------- Police station comparisons -----------------------------
station_summary = (
    filtered.groupby("police_station", as_index=False)
    .agg(
        accidents=("total_accidents", "sum"),
        killed=("persons_killed", "sum"),
        injured=("total_injured", "sum"),
        fatal_accidents=("fatal_accidents", "sum"),
        serious_accidents=("serious_accidents", "sum"),
        minor_accidents=("minor_accidents", "sum"),
        no_injury_accidents=("no_injury_accidents", "sum"),
    )
)

station_summary["deaths_per_100_reported_accidents"] = (
    station_summary["killed"]
    .div(station_summary["accidents"].replace(0, pd.NA))
    .mul(100)
)

st.divider()
st.subheader("Police-station comparisons")

chart_left, chart_right = st.columns(2)

top_accidents = station_summary.nlargest(10, "accidents").sort_values("accidents")
with chart_left:
    st.markdown("**Top 10 stations by reported accidents**")
    fig_accidents = px.bar(
        top_accidents,
        x="accidents",
        y="police_station",
        orientation="h",
        text_auto=",",
        labels={
            "accidents": "Reported accidents",
            "police_station": "Police station",
        },
    )
    st.plotly_chart(fig_accidents, width="stretch")

top_deaths = station_summary.nlargest(10, "killed").sort_values("killed")
with chart_right:
    st.markdown("**Top 10 stations by persons killed**")
    fig_deaths = px.bar(
        top_deaths,
        x="killed",
        y="police_station",
        orientation="h",
        text_auto=",",
        labels={"killed": "Persons killed", "police_station": "Police station"},
    )
    st.plotly_chart(fig_deaths, width="stretch")

injury_chart = station_summary.nlargest(15, "injured").sort_values("injured")
st.markdown("**Top 15 stations by persons injured**")
fig_injuries = px.bar(
    injury_chart,
    x="injured",
    y="police_station",
    orientation="h",
    text_auto=",",
    labels={"injured": "Persons injured", "police_station": "Police station"},
)
st.plotly_chart(fig_injuries, width="stretch")

st.markdown("**Fatality indicator by police station**")
st.caption(
    "Persons killed per 100 reported accidents. This is a descriptive ratio, "
    "not an exposure-adjusted risk rate; traffic volume and road-user exposure "
    "are not included."
)
fatality_data = station_summary.dropna(
    subset=["deaths_per_100_reported_accidents"]
).sort_values("deaths_per_100_reported_accidents", ascending=False).head(15)

fig_fatality = px.bar(
    fatality_data.sort_values("deaths_per_100_reported_accidents"),
    x="deaths_per_100_reported_accidents",
    y="police_station",
    orientation="h",
    labels={
        "deaths_per_100_reported_accidents": "Deaths per 100 reported accidents",
        "police_station": "Police station",
    },
)
st.plotly_chart(fig_fatality, width="stretch")

# ----------------------------- Period comparison -----------------------------
st.divider()
st.subheader("Reporting-period comparison")
period_summary = (
    filtered.groupby("period", as_index=False)
    .agg(
        accidents=("total_accidents", "sum"),
        killed=("persons_killed", "sum"),
        injured=("total_injured", "sum"),
    )
)

period_long = period_summary.melt(
    id_vars="period",
    value_vars=["accidents", "killed", "injured"],
    var_name="Measure",
    value_name="Count",
)
fig_period = px.bar(
    period_long,
    x="period",
    y="Count",
    color="Measure",
    barmode="group",
    title="Reported counts by period",
)
st.plotly_chart(fig_period, width="stretch")

st.warning(
    "Source-period verification required: two source PDFs have in-page headers "
    "that appear to say Jan–Mar despite previously assigned May/June labels. "
    "Treat period comparisons as provisional until those reporting periods are "
    "confirmed. The chart shows the labels currently stored in the CSV."
)

# ----------------------------- Data quality audit -----------------------------
st.divider()
st.subheader("Data quality checks")

audit = filtered.copy()
audit["accident_category_sum"] = (
    audit["fatal_accidents"]
    + audit["serious_accidents"]
    + audit["minor_accidents"]
    + audit["no_injury_accidents"]
)
audit["injury_category_sum"] = (
    audit["serious_injured"] + audit["minor_injured"]
)
audit["accident_total_mismatch"] = (
    audit["accident_category_sum"] != audit["total_accidents"]
)
audit["injury_total_mismatch"] = (
    audit["injury_category_sum"] != audit["total_injured"]
)

a1, a2, a3 = st.columns(3)
a1.metric(
    "Rows in current selection",
    f"{len(audit):,}",
)
a2.metric(
    "Accident-count mismatches",
    f"{int(audit['accident_total_mismatch'].sum()):,}",
)
a3.metric(
    "Injury-count mismatches",
    f"{int(audit['injury_total_mismatch'].sum()):,}",
)

mismatch_rows = audit[
    audit["accident_total_mismatch"] | audit["injury_total_mismatch"]
].copy()

if mismatch_rows.empty:
    st.success("No category-total mismatches were detected in the current selection.")
else:
    st.warning(
        "Some category totals do not reconcile with the reported totals. "
        "Original source values are preserved; this dashboard does not silently "
        "correct them."
    )
    audit_columns = [
        "police_station",
        "period",
        "accident_category_sum",
        "total_accidents",
        "injury_category_sum",
        "total_injured",
        "accident_total_mismatch",
        "injury_total_mismatch",
    ]
    st.dataframe(
        mismatch_rows[audit_columns],
        width="stretch",
        hide_index=True,
    )

# ----------------------------- Detailed records and export -----------------------------
st.divider()
st.subheader("Filtered accident records")
st.dataframe(filtered, width="stretch", hide_index=True)

csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered accident records (CSV)",
    data=csv_bytes,
    file_name="indore_filtered_accident_records.csv",
    mime="text/csv",
)

st.caption(
    "Interpretation note: police-station totals are administrative aggregates. "
    "They do not provide exact crash coordinates, vehicle-kilometres travelled, "
    "population exposure, or verified causal factors."
)
