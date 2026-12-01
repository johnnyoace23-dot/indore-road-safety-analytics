from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ============================================================
# Traffic Analytics — Indore Road Safety Intelligence
# Expected project structure:
# project_root/
#   app.py
#   pages/3_Traffic_Analytics.py
#   scripts/raw_traffic.xlsx
#   scripts/event_log.xlsx
#   scripts/ml_dataset.xlsx
# ============================================================

st.set_page_config(
    page_title="Traffic Analytics | Indore Road Safety",
    page_icon="🚦",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BASE_DIR / "scripts"

RAW_PATH = SCRIPTS_DIR / "raw_traffic.xlsx"
EVENT_PATH = SCRIPTS_DIR / "event_log.xlsx"
ML_PATH = SCRIPTS_DIR / "ml_dataset.xlsx"


# ----------------------------- Data loading -----------------------------
@st.cache_data(show_spinner="Loading traffic workbooks...")
def load_excel(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")
    return pd.read_excel(path)


def normalize_event_log(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize the event_log workbook."""
    required = ["road_id", "delay", "congestion", "timestamp"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "event_log.xlsx is missing required columns: "
            + ", ".join(missing)
        )

    result = data[required].copy()
    result["road_id"] = result["road_id"].astype("string").str.strip()
    result["delay"] = pd.to_numeric(result["delay"], errors="coerce")
    result["congestion"] = (
        result["congestion"].astype("string").str.strip().str.upper()
    )
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    result = result.dropna(subset=["road_id", "timestamp", "delay", "congestion"])
    result["date"] = result["timestamp"].dt.date.astype("string")
    result["hour"] = result["timestamp"].dt.hour
    return result


def normalize_ml_data(data: pd.DataFrame) -> pd.DataFrame:
    required = ["road_id", "hour", "day", "delay", "congestion"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "ml_dataset.xlsx is missing required columns: "
            + ", ".join(missing)
        )

    result = data[required].copy()
    result["road_id"] = result["road_id"].astype("string").str.strip()
    result["hour"] = pd.to_numeric(result["hour"], errors="coerce")
    result["delay"] = pd.to_numeric(result["delay"], errors="coerce")
    result["day"] = result["day"].astype("string").str.strip()
    result["congestion"] = (
        result["congestion"].astype("string").str.strip().str.upper()
    )
    return result


# ----------------------------- Header -----------------------------
st.title("🚦 Traffic Analytics")
st.caption(
    "Exploratory analysis of supplied traffic observations, delays and "
    "congestion labels."
)

missing_files = [
    str(path) for path in [RAW_PATH, EVENT_PATH, ML_PATH] if not path.exists()
]
if missing_files:
    st.error("Required traffic workbook(s) not found:")
    for filename in missing_files:
        st.code(filename)
    st.info("Place the three Excel files in the project's scripts/ folder.")
    st.stop()

try:
    raw = load_excel(str(RAW_PATH))
    event_raw = load_excel(str(EVENT_PATH))
    ml_raw = load_excel(str(ML_PATH))
    events = normalize_event_log(event_raw)
    ml_data = normalize_ml_data(ml_raw)
except Exception as error:
    st.exception(error)
    st.stop()

if events.empty:
    st.error("No valid traffic observations remain after parsing event_log.xlsx.")
    st.stop()

# ----------------------------- Source description -----------------------------
st.info(
    "The supplied traffic workbooks contain 437 observations for road IDs R1–R4. "
    "The provider, measurement units, sensor methodology and real-world road "
    "mapping have not been verified. Treat these as supplied traffic observations, "
    "not as independently validated citywide traffic measurements."
)

# ----------------------------- Sidebar filters -----------------------------
st.sidebar.header("Traffic filters")

road_options = sorted(events["road_id"].dropna().unique().tolist())
selected_roads = st.sidebar.multiselect(
    "Road IDs",
    options=road_options,
    default=road_options,
)

congestion_options = sorted(events["congestion"].dropna().unique().tolist())
selected_congestion = st.sidebar.multiselect(
    "Congestion category",
    options=congestion_options,
    default=congestion_options,
)

min_date = events["timestamp"].min().date()
max_date = events["timestamp"].max().date()
date_range = st.sidebar.date_input(
    "Observation date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

filtered = events[
    events["road_id"].isin(selected_roads)
    & events["congestion"].isin(selected_congestion)
].copy()

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = filtered[
        filtered["timestamp"].dt.date.between(start_date, end_date)
    ]

if filtered.empty:
    st.warning("No observations match the selected filters.")
    st.stop()

# ----------------------------- KPI cards -----------------------------
total_observations = len(filtered)
road_count = filtered["road_id"].nunique()
mean_delay = filtered["delay"].mean()
median_delay = filtered["delay"].median()
congestion_counts = filtered["congestion"].value_counts()
most_common = congestion_counts.index[0] if not congestion_counts.empty else "N/A"

k1, k2, k3, k4 = st.columns(4)
k1.metric("Observations", f"{total_observations:,}")
k2.metric("Road IDs", f"{road_count:,}")
k3.metric("Mean delay value", f"{mean_delay:.2f}")
k4.metric("Most frequent label", most_common)

st.caption(
    "Delay units are not documented in the supplied workbook. "
    "The dashboard therefore displays the recorded numeric value without "
    "assigning seconds, minutes or another unit."
)
st.divider()

# ----------------------------- Congestion distribution -----------------------------
left, right = st.columns(2)

with left:
    st.subheader("Congestion label distribution")
    label_counts = (
        filtered["congestion"]
        .value_counts()
        .rename_axis("Congestion")
        .reset_index(name="Observations")
    )
    label_fig = px.bar(
        label_counts,
        x="Congestion",
        y="Observations",
        color="Congestion",
        text_auto=True,
        title="Observations by supplied congestion label",
    )
    label_fig.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(label_fig, width="stretch")

with right:
    st.subheader("Recorded delay distribution")
    delay_fig = px.histogram(
        filtered,
        x="delay",
        color="road_id",
        nbins=30,
        marginal="box",
        title="Distribution of numeric delay values",
        labels={"delay": "Recorded delay value", "road_id": "Road ID"},
    )
    st.plotly_chart(delay_fig, width="stretch")

# ----------------------------- Time patterns -----------------------------
st.divider()
st.subheader("Traffic patterns over time")

time_left, time_right = st.columns(2)

daily = (
    filtered.assign(date=filtered["timestamp"].dt.floor("D"))
    .groupby("date", as_index=False)
    .agg(
        observations=("delay", "size"),
        mean_delay=("delay", "mean"),
    )
)

with time_left:
    st.markdown("**Daily average recorded delay**")
    daily_fig = px.line(
        daily,
        x="date",
        y="mean_delay",
        markers=True,
        labels={
            "date": "Date",
            "mean_delay": "Mean recorded delay value",
        },
    )
    st.plotly_chart(daily_fig, width="stretch")

hourly = (
    filtered.groupby("hour", as_index=False)
    .agg(
        mean_delay=("delay", "mean"),
        observations=("delay", "size"),
    )
    .sort_values("hour")
)

with time_right:
    st.markdown("**Average recorded delay by hour**")
    hourly_fig = px.bar(
        hourly,
        x="hour",
        y="mean_delay",
        text_auto=".2f",
        labels={
            "hour": "Hour of day (0–23)",
            "mean_delay": "Mean recorded delay value",
        },
    )
    st.plotly_chart(hourly_fig, width="stretch")

# ----------------------------- Road comparison -----------------------------
st.divider()
st.subheader("Road-wise comparison")

road_summary = (
    filtered.groupby("road_id", as_index=False)
    .agg(
        observations=("delay", "size"),
        mean_delay=("delay", "mean"),
        median_delay=("delay", "median"),
        min_delay=("delay", "min"),
        max_delay=("delay", "max"),
    )
)

road_left, road_right = st.columns(2)

with road_left:
    road_delay_fig = px.bar(
        road_summary.sort_values("mean_delay"),
        x="road_id",
        y="mean_delay",
        text_auto=".2f",
        title="Mean recorded delay by road ID",
        labels={"road_id": "Road ID", "mean_delay": "Mean delay value"},
    )
    st.plotly_chart(road_delay_fig, width="stretch")

with road_right:
    road_congestion = (
        filtered.groupby(["road_id", "congestion"])
        .size()
        .reset_index(name="observations")
    )
    road_congestion_fig = px.bar(
        road_congestion,
        x="road_id",
        y="observations",
        color="congestion",
        barmode="stack",
        title="Congestion labels by road ID",
        labels={
            "road_id": "Road ID",
            "observations": "Observations",
            "congestion": "Supplied label",
        },
    )
    st.plotly_chart(road_congestion_fig, width="stretch")

st.dataframe(road_summary, width="stretch", hide_index=True)

# ----------------------------- Cross-workbook checks -----------------------------
st.divider()
st.subheader("Workbook consistency checks")

# Compare event_log against raw_traffic.xlsx using the known source layout:
# Column1=road_id, Column2/3=numeric fields, Column4=delay, Column5=timestamp.
raw_check = raw.copy()
raw_columns = list(raw_check.columns)

raw_mapping_ok = len(raw_columns) >= 5
raw_comparison = pd.DataFrame()
if raw_mapping_ok:
    raw_comparison = raw_check.iloc[:, [0, 3, 4]].copy()
    raw_comparison.columns = ["road_id", "raw_delay", "raw_timestamp"]
    raw_comparison["road_id"] = (
        raw_comparison["road_id"].astype("string").str.strip()
    )
    raw_comparison["raw_delay"] = pd.to_numeric(
        raw_comparison["raw_delay"], errors="coerce"
    )
    raw_comparison["raw_timestamp"] = pd.to_datetime(
        raw_comparison["raw_timestamp"], errors="coerce"
    )

    event_compare = event_raw[["road_id", "delay", "timestamp"]].copy()
    event_compare["road_id"] = event_compare["road_id"].astype("string").str.strip()
    event_compare["delay"] = pd.to_numeric(event_compare["delay"], errors="coerce")
    event_compare["timestamp"] = pd.to_datetime(
        event_compare["timestamp"], errors="coerce"
    )

    # Row-order comparison is used because the inspected workbooks have matching
    # observation counts and timestamps. This is a consistency diagnostic.
    same_row_count = len(raw_comparison) == len(event_compare)
    if same_row_count:
        delay_equal = (
            raw_comparison["raw_delay"].round(6)
            == event_compare["delay"].round(6)
        )
        timestamp_equal = (
            raw_comparison["raw_timestamp"] == event_compare["timestamp"]
        )
        road_equal = raw_comparison["road_id"] == event_compare["road_id"]
        matched_rows = int((delay_equal & timestamp_equal & road_equal).sum())
    else:
        matched_rows = 0
else:
    same_row_count = False
    matched_rows = 0

c1, c2, c3 = st.columns(3)
c1.metric("Raw workbook rows", f"{len(raw):,}")
c2.metric("Event log rows", f"{len(event_raw):,}")
c3.metric(
    "Exact row matches",
    f"{matched_rows:,}" if same_row_count else "Not comparable",
)

if same_row_count and matched_rows == len(event_compare):
    st.success(
        "The selected raw workbook fields match the event log row-by-row "
        "for road ID, recorded delay and timestamp."
    )
elif same_row_count:
    st.warning(
        "Some raw_traffic.xlsx rows do not match event_log.xlsx exactly. "
        "Inspect source ordering and values before treating the workbooks "
        "as interchangeable."
    )
else:
    st.warning(
        "The raw and event workbooks have different row counts or an unexpected "
        "raw workbook layout; automatic row-by-row comparison was not performed."
    )

# Check whether ML dataset matches event log for fields that overlap.
ml_row_count_match = len(ml_data) == len(event_raw)
ml_overlap_matches = 0
if ml_row_count_match:
    ml_compare = ml_data[["road_id", "delay", "congestion"]].reset_index(drop=True)
    event_ml_compare = event_raw[
        ["road_id", "delay", "congestion"]
    ].copy().reset_index(drop=True)
    event_ml_compare["road_id"] = event_ml_compare["road_id"].astype("string").str.strip()
    event_ml_compare["delay"] = pd.to_numeric(
        event_ml_compare["delay"], errors="coerce"
    )
    event_ml_compare["congestion"] = (
        event_ml_compare["congestion"].astype("string").str.strip().str.upper()
    )
    ml_compare["congestion"] = ml_compare["congestion"].astype("string").str.upper()
    same = (
        (ml_compare["road_id"] == event_ml_compare["road_id"])
        & (ml_compare["delay"].round(6) == event_ml_compare["delay"].round(6))
        & (ml_compare["congestion"] == event_ml_compare["congestion"])
    )
    ml_overlap_matches = int(same.sum())

st.write(
    f"ML dataset rows: **{len(ml_data):,}** | "
    f"Rows matching event log on road ID, delay and congestion: "
    f"**{ml_overlap_matches:,}**"
    if ml_row_count_match
    else f"ML dataset rows: **{len(ml_data):,}** | "
         f"Event log rows: **{len(event_raw):,}**. Row counts differ."
)

st.warning(
    "The congestion labels may be derived from delay thresholds. Their "
    "generation rule has not been verified. If labels are calculated directly "
    "from delay, using delay to predict congestion would create target leakage."
)

# ----------------------------- Data quality -----------------------------
st.divider()
st.subheader("Data quality summary")

q1, q2, q3, q4 = st.columns(4)
q1.metric("Missing delay values (event log)", f"{event_raw['delay'].isna().sum():,}")
q2.metric("Missing timestamps (event log)", f"{pd.to_datetime(event_raw['timestamp'], errors='coerce').isna().sum():,}")
q3.metric("Unique road IDs", f"{events['road_id'].nunique():,}")
q4.metric("Unique congestion labels", f"{events['congestion'].nunique():,}")

st.markdown("**Observation coverage by road ID**")
coverage = (
    events.groupby("road_id", as_index=False)
    .agg(
        observations=("delay", "size"),
        first_observation=("timestamp", "min"),
        last_observation=("timestamp", "max"),
    )
)
st.dataframe(coverage, width="stretch", hide_index=True)

# ----------------------------- Filtered data export -----------------------------
st.divider()
st.subheader("Filtered traffic observations")
st.dataframe(
    filtered[
        ["road_id", "timestamp", "hour", "delay", "congestion"]
    ],
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Download filtered traffic observations (CSV)",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="indore_filtered_traffic_observations.csv",
    mime="text/csv",
)

st.caption(
    "Interpretation limits: the road IDs are not mapped to verified road names "
    "or coordinates; delay units and collection methodology are undocumented; "
    "the traffic observations are from 2026 while the supplied accident "
    "aggregates are from 2023. Do not infer that these traffic observations "
    "explain the earlier accident counts."
)
