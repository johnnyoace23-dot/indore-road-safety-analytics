from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Geospatial Explorer | Indore Road Safety",
    page_icon="🗺️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BASE_DIR / "scripts"

ROADS_PATH = SCRIPTS_DIR / "indore_roads.geojson"
HEALTHCARE_PATH = SCRIPTS_DIR / "indore_hospitals.geojson"


# ------------------------------------------------------------
# Data loading and preparation
# ------------------------------------------------------------
@st.cache_data(show_spinner="Loading road and healthcare layers...")
def load_geojson(path_string: str) -> gpd.GeoDataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Could not find: {path}")
    return gpd.read_file(path)


def find_column(frame: gpd.GeoDataFrame, candidates: list[str]):
    """Return the first available column name, case-insensitively."""
    lookup = {str(col).lower(): col for col in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


@st.cache_data(show_spinner=False)
def prepare_roads(path_string: str) -> gpd.GeoDataFrame:
    roads = load_geojson(path_string).copy()
    roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty]
    if roads.crs is None:
        roads = roads.set_crs("EPSG:4326")
    roads = roads.to_crs("EPSG:4326")

    highway_col = find_column(roads, ["highway", "road_type"])
    name_col = find_column(roads, ["name", "road_name"])

    if highway_col:
        roads["_road_type"] = roads[highway_col].astype("string").fillna("unknown")
    else:
        roads["_road_type"] = "unknown"

    if name_col:
        roads["_road_name"] = roads[name_col].astype("string").fillna("Unnamed road")
    else:
        roads["_road_name"] = "Unnamed road"

    # Simplify geometries for faster browser rendering. Tolerance is in degrees.
    roads.geometry = roads.geometry.simplify(
        tolerance=0.00008,
        preserve_topology=True,
    )
    return roads


@st.cache_data(show_spinner=False)
def prepare_healthcare(path_string: str) -> gpd.GeoDataFrame:
    facilities = load_geojson(path_string).copy()
    facilities = facilities[
        facilities.geometry.notna() & ~facilities.geometry.is_empty
    ]
    if facilities.crs is None:
        facilities = facilities.set_crs("EPSG:4326")
    facilities = facilities.to_crs("EPSG:4326")

    amenity_col = find_column(facilities, ["amenity"])
    healthcare_col = find_column(facilities, ["healthcare"])
    name_col = find_column(facilities, ["name"])
    emergency_col = find_column(facilities, ["emergency"])

    facilities["_amenity"] = (
        facilities[amenity_col].astype("string").fillna("unknown")
        if amenity_col else "unknown"
    )
    facilities["_healthcare"] = (
        facilities[healthcare_col].astype("string").fillna("unknown")
        if healthcare_col else "unknown"
    )
    facilities["_facility_name"] = (
        facilities[name_col].astype("string").fillna("Unnamed facility")
        if name_col else "Unnamed facility"
    )
    facilities["_emergency"] = (
        facilities[emergency_col].astype("string").str.lower().fillna("unknown")
        if emergency_col else "unknown"
    )

    # This is a descriptive OSM tag classification, not a verification
    # that a facility provides trauma or emergency treatment.
    facilities["_facility_type"] = facilities["_amenity"].where(
        facilities["_amenity"].isin(["hospital", "clinic"]),
        facilities["_healthcare"],
    )
    facilities["_facility_type"] = (
        facilities["_facility_type"].replace({"": "unknown"}).fillna("unknown")
    )
    facilities["_emergency_status"] = facilities["_emergency"].map(
        lambda value: "Tagged emergency=yes"
        if value == "yes"
        else ("Tagged emergency=no" if value == "no" else "Unknown / not tagged")
    )
    return facilities


# ------------------------------------------------------------
# Header and data checks
# ------------------------------------------------------------
st.title("🗺️ Geospatial Explorer")
st.caption(
    "Explore mapped road segments and OpenStreetMap healthcare features "
    "in the Indore study area."
)

missing_files = [
    str(path) for path in [ROADS_PATH, HEALTHCARE_PATH] if not path.exists()
]
if missing_files:
    st.error("Required GeoJSON file(s) not found:")
    for file_name in missing_files:
        st.code(file_name)
    st.info(
        "Expected both GeoJSON files in the project's scripts/ folder. "
        "Check the filenames and folder locations."
    )
    st.stop()

try:
    roads = prepare_roads(str(ROADS_PATH))
    facilities = prepare_healthcare(str(HEALTHCARE_PATH))
except Exception as exc:
    st.exception(exc)
    st.stop()

if roads.empty:
    st.error("The roads GeoJSON contains no usable geometries.")
    st.stop()

# ------------------------------------------------------------
# Sidebar filters
# ------------------------------------------------------------
st.sidebar.header("Map layers")

road_types = sorted(roads["_road_type"].dropna().unique().tolist())
selected_road_types = st.sidebar.multiselect(
    "Road classes",
    options=road_types,
    default=road_types,
    help="Filter road segments using their OpenStreetMap highway tag.",
)

facility_types = sorted(
    facilities["_facility_type"].dropna().unique().tolist()
)
selected_facility_types = st.sidebar.multiselect(
    "Healthcare feature types",
    options=facility_types,
    default=facility_types,
)

emergency_options = sorted(
    facilities["_emergency_status"].dropna().unique().tolist()
)
selected_emergency_status = st.sidebar.multiselect(
    "Emergency tag status",
    options=emergency_options,
    default=emergency_options,
)

show_roads = st.sidebar.checkbox("Show road network", value=True)
show_facilities = st.sidebar.checkbox("Show healthcare facilities", value=True)

filtered_roads = roads[roads["_road_type"].isin(selected_road_types)]
filtered_facilities = facilities[
    facilities["_facility_type"].isin(selected_facility_types)
    & facilities["_emergency_status"].isin(selected_emergency_status)
]

# ------------------------------------------------------------
# Summary metrics
# ------------------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric("Road segments in source", f"{len(roads):,}")
m2.metric("Healthcare features in source", f"{len(facilities):,}")
m3.metric("Facilities tagged emergency=yes", f"{(facilities['_emergency'].eq('yes')).sum():,}")

st.caption(
    "Counts describe features in the supplied GeoJSON files. "
    "They do not establish road safety, hospital quality, trauma capability, "
    "or real-time service availability."
)

# ------------------------------------------------------------
# Map extent and rendering
# ------------------------------------------------------------
bounds = roads.total_bounds  # minx, miny, maxx, maxy
center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]

map_col, info_col = st.columns([3, 1])

with map_col:
    fmap = folium.Map(
        location=center,
        zoom_start=11,
        tiles="CartoDB positron",
        control_scale=True,
    )

    if show_roads and not filtered_roads.empty:
        road_layer = folium.FeatureGroup(
            name=f"Road network ({len(filtered_roads):,})",
            show=True,
        )

        # Keep only the columns needed for the browser payload.
        road_geojson = filtered_roads[["_road_type", "_road_name", "geometry"]]
        folium.GeoJson(
            road_geojson,
            name="Road segments",
            style_function=lambda feature: {
                "color": "#52677D",
                "weight": 1.4,
                "opacity": 0.62,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["_road_name", "_road_type"],
                aliases=["Road:", "OSM highway class:"],
                sticky=True,
            ),
        ).add_to(road_layer)
        road_layer.add_to(fmap)

    if show_facilities and not filtered_facilities.empty:
        facility_layer = folium.FeatureGroup(
            name=f"Healthcare features ({len(filtered_facilities):,})",
            show=True,
        )
        cluster = MarkerCluster(
            name="Healthcare facilities",
            options={"maxClusterRadius": 35},
        )

        # GeoJSON points are expected; skip non-point geometries safely.
        point_facilities = filtered_facilities[
            filtered_facilities.geometry.geom_type.isin(["Point", "MultiPoint"])
        ]

        for _, row in point_facilities.iterrows():
            geom = row.geometry
            points = [geom] if geom.geom_type == "Point" else list(geom.geoms)
            for point in points:
                popup_html = (
                    f"<b>{str(row['_facility_name'])}</b><br>"
                    f"OSM type: {str(row['_facility_type'])}<br>"
                    f"Emergency tag: {str(row['_emergency_status'])}"
                )
                folium.Marker(
                    location=[point.y, point.x],
                    tooltip=str(row["_facility_name"]),
                    popup=folium.Popup(popup_html, max_width=300),
                    icon=folium.Icon(
                        color="red" if row["_facility_type"] == "hospital" else "blue",
                        icon="plus-sign",
                        prefix="glyphicon",
                    ),
                ).add_to(cluster)

        cluster.add_to(facility_layer)
        facility_layer.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])

    st_folium(
        fmap,
        use_container_width=True,
        height=680,
        returned_objects=[],
        key="indore_geospatial_explorer",
    )

with info_col:
    st.subheader("Map summary")
    st.write(f"**Road segments shown:** {len(filtered_roads):,}")
    st.write(f"**Healthcare features shown:** {len(filtered_facilities):,}")

    st.divider()
    st.markdown("**Healthcare emergency tags**")
    status_counts = (
        filtered_facilities["_emergency_status"]
        .value_counts()
        .rename_axis("Tag status")
        .reset_index(name="Features")
    )
    st.dataframe(status_counts, hide_index=True, width="stretch")

    st.warning(
        "An absent `emergency` tag means unknown/not tagged. "
        "It must not be interpreted as a facility without emergency services."
    )

# ------------------------------------------------------------
# Healthcare attribute table
# ------------------------------------------------------------
st.divider()
st.subheader("Healthcare facility records")

display_columns = [
    "_facility_name",
    "_facility_type",
    "_emergency_status",
]
for candidate in ["addr:street", "addr:city", "phone", "website", "beds", "ambulance", "opening_hours"]:
    if candidate in facilities.columns:
        display_columns.append(candidate)

table = filtered_facilities[display_columns].copy()
table = table.rename(
    columns={
        "_facility_name": "Facility name",
        "_facility_type": "Mapped type",
        "_emergency_status": "Emergency tag status",
    }
)
st.dataframe(table, width="stretch", hide_index=True)

st.caption(
    "Data source: supplied OpenStreetMap-derived GeoJSON files. "
    "OSM tags can be incomplete, outdated, or inconsistent. "
    "This map is an exploratory inventory, not an official hospital registry."
)
