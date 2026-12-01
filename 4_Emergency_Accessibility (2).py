from pathlib import Path
import json

import geopandas as gpd
import pandas as pd
import streamlit as st
import folium
import networkx as nx
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, GeometryCollection, Point
from shapely.ops import unary_union
from streamlit_folium import st_folium

# ============================================================
# Emergency Accessibility with NetworkX shortest-path routing
# Expected:
# project_root/
#   app.py
#   pages/4_Emergency_Accessibility.py
#   scripts/indore_roads.geojson
#   scripts/indore_hospitals.geojson
# ============================================================

st.set_page_config(
    page_title="Emergency Accessibility | Indore Road Safety",
    page_icon="🚑",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BASE_DIR / "scripts"
ROADS_PATH = SCRIPTS_DIR / "indore_roads.geojson"
HEALTH_PATH = SCRIPTS_DIR / "indore_hospitals.geojson"
PROJECTED_CRS = "EPSG:32643"

st.title("🚑 Emergency Accessibility & Route Analysis")
st.caption(
    "Shortest-path screening over a locally constructed road graph, "
    "using the supplied OpenStreetMap-derived road and healthcare layers."
)

st.warning(
    "Routes are computed from the supplied road geometry. They are not live "
    "navigation routes and do not represent actual ambulance response times, "
    "live traffic, dispatch delay, road closures or verified emergency-care capacity."
)

missing = [str(p) for p in [ROADS_PATH, HEALTH_PATH] if not p.exists()]
if missing:
    st.error("Required GeoJSON file(s) not found:")
    for item in missing:
        st.code(item)
    st.info("Place both GeoJSON files in the project's scripts/ folder.")
    st.stop()


@st.cache_data(show_spinner="Loading geospatial data...")
def load_layers(roads_path, health_path):
    roads = gpd.read_file(roads_path)
    health = gpd.read_file(health_path)
    if roads.crs is None:
        roads = roads.set_crs("EPSG:4326")
    if health.crs is None:
        health = health.set_crs("EPSG:4326")
    roads = roads.to_crs("EPSG:4326")
    health = health.to_crs("EPSG:4326")
    roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty].copy()
    health = health[health.geometry.notna() & ~health.geometry.is_empty].copy()
    return roads, health


def text_col(frame, candidates, default=""):
    for col in candidates:
        if col in frame.columns:
            return frame[col].fillna(default).astype(str).str.strip()
    return pd.Series(default, index=frame.index, dtype="string")


def line_parts(geom):
    """Recursively return LineStrings from a Shapely geometry."""
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        yield geom
    elif isinstance(geom, (MultiLineString, GeometryCollection)):
        for part in geom.geoms:
            yield from line_parts(part)


@st.cache_resource(show_spinner="Building routable graph from road intersections...")
def build_road_graph(roads_path, projected_crs):
    """
    Project road lines to metres, node crossings with unary_union, then build
    an undirected NetworkX graph. Every noded segment becomes a weighted edge.
    """
    road_gdf = gpd.read_file(roads_path)
    if road_gdf.crs is None:
        road_gdf = road_gdf.set_crs("EPSG:4326")
    road_gdf = road_gdf.to_crs(projected_crs)
    geometries = [
        geom for geom in road_gdf.geometry
        if geom is not None and not geom.is_empty
        and geom.geom_type in ("LineString", "MultiLineString")
    ]
    if not geometries:
        raise ValueError("No LineString or MultiLineString road geometries found.")

    # unary_union nodes geometric crossings and overlapping road segments.
    noded = unary_union(geometries)
    graph = nx.Graph()

    for line in line_parts(noded):
        coords = list(line.coords)
        for a, b in zip(coords[:-1], coords[1:]):
            u = (round(float(a[0]), 3), round(float(a[1]), 3))
            v = (round(float(b[0]), 3), round(float(b[1]), 3))
            if u == v:
                continue
            length_m = Point(u).distance(Point(v))
            if length_m <= 0:
                continue
            if graph.has_edge(u, v):
                if length_m < graph[u][v]["weight"]:
                    graph[u][v]["weight"] = length_m
            else:
                graph.add_edge(u, v, weight=length_m)

    if graph.number_of_edges() == 0:
        raise ValueError("Could not construct any road-network edges.")

    nodes = list(graph.nodes)
    tree = cKDTree(nodes)
    return graph, nodes, tree


def nearest_graph_node(point_metric, nodes, tree):
    distance, index = tree.query([point_metric.x, point_metric.y], k=1)
    return nodes[int(index)], float(distance)


def json_safe_geojson(gdf):
    """Convert pandas timestamps and other uncommon property values safely."""
    frame = gdf.copy()
    for col in frame.columns:
        if col == frame.geometry.name:
            continue
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            frame[col] = frame[col].map(
                lambda x: x.isoformat() if pd.notna(x) else None
            )
        elif frame[col].dtype == "object":
            frame[col] = frame[col].map(
                lambda x: x.isoformat() if isinstance(x, pd.Timestamp) else x
            )
    return json.loads(frame.to_json())


try:
    st.info("Loading road network and healthcare data...")

    with st.spinner("Reading road GeoJSON..."):
        roads, health = load_layers(
            str(ROADS_PATH),
            str(HEALTH_PATH)
        )

    st.success("Geospatial datasets loaded successfully!")

    st.write("Road features:", len(roads))
    st.write("Healthcare features:", len(health))

except Exception as exc:
    st.error("Data loading failed")
    st.exception(exc)
    st.stop()

# -------------------- Healthcare attributes --------------------
health = health.copy()
health["facility_name"] = text_col(
    health, ["name", "name:en", "name_en"], "Unnamed facility"
).replace("", "Unnamed facility")
health["amenity_type"] = text_col(health, ["amenity"], "unknown").str.lower()
health["healthcare_type"] = text_col(health, ["healthcare"], "unknown").str.lower()
health["emergency_tag"] = text_col(health, ["emergency"], "").str.lower()

health["facility_type"] = health["amenity_type"]
health.loc[
    health["facility_type"].isin(["", "unknown"]), "facility_type"
] = health["healthcare_type"]
health["facility_type"] = health["facility_type"].replace("", "unknown")

health["emergency_status"] = "Unknown — not tagged"
health.loc[
    health["emergency_tag"].isin(["yes", "designated"]),
    "emergency_status"
] = "Emergency tag present"
health.loc[
    health["emergency_tag"].eq("no"),
    "emergency_status"
] = "Tagged emergency=no"

health_points = health[
    health.geometry.notna()
    & ~health.geometry.is_empty
    & health.geometry.geom_type.isin(["Point", "MultiPoint"])
].copy()

if health_points.empty:
    st.error("No point healthcare facilities were found in the healthcare GeoJSON.")
    st.stop()

# -------------------- Filters --------------------
st.sidebar.header("Facility filters")
facility_types = sorted(health_points["facility_type"].dropna().unique().tolist())
selected_types = st.sidebar.multiselect(
    "Facility types", facility_types, default=facility_types
)
status_options = [
    "Emergency tag present",
    "Tagged emergency=no",
    "Unknown — not tagged",
]
selected_status = st.sidebar.multiselect(
    "Emergency tag status", status_options, default=status_options
)
assumed_speed = st.sidebar.slider(
    "Assumed average travel speed (km/h)",
    min_value=10, max_value=80, value=30, step=5,
    help="Illustrative speed only; not a measured ambulance speed or live traffic estimate.",
)
show_roads = st.sidebar.checkbox("Show full road layer", value=False)

filtered_health = health_points[
    health_points["facility_type"].isin(selected_types)
    & health_points["emergency_status"].isin(selected_status)
].copy()

if filtered_health.empty:
    st.warning("No healthcare facilities match the selected filters.")
    st.stop()

# Use a stable facility key so selectbox labels can be distinct.
filtered_health = filtered_health.reset_index(drop=True)
filtered_health["facility_key"] = filtered_health.index.astype(str)
filtered_health["facility_label"] = (
    filtered_health["facility_name"]
    + " | "
    + filtered_health["facility_type"]
    + " | "
    + filtered_health["facility_key"]
)

# -------------------- KPIs --------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Mapped point facilities", f"{len(filtered_health):,}")
k1.caption("After selected filters")
k2.metric(
    "Emergency tag present",
    f"{(filtered_health['emergency_status'] == 'Emergency tag present').sum():,}",
)
k3.metric(
    "Explicit emergency=no",
    f"{(filtered_health['emergency_status'] == 'Tagged emergency=no').sum():,}",
)
k4.metric(
    "Emergency status unknown",
    f"{(filtered_health['emergency_status'] == 'Unknown — not tagged').sum():,}",
)

st.caption(
    "OSM tags are mapping attributes, not independent confirmation of clinical capability."
)

# -------------------- Route input and graph build --------------------
st.divider()
st.subheader("Calculate and draw a road-network route")

left, right = st.columns([1, 1])
with left:
    origin_lat = st.number_input(
        "Origin latitude",
        min_value=22.0, max_value=24.0, value=22.7196, format="%.6f",
        help="Enter the starting location's latitude (WGS84).",
    )
with right:
    origin_lon = st.number_input(
        "Origin longitude",
        min_value=75.0, max_value=77.0, value=75.8577, format="%.6f",
        help="Enter the starting location's longitude (WGS84).",
    )

facility_choice = st.selectbox(
    "Destination healthcare facility",
    options=filtered_health["facility_label"].tolist(),
    index=0,
)
calculate = st.button("Find and draw shortest road route", type="primary")

if calculate:
    try:
        graph, graph_nodes, node_tree = build_road_graph(
            str(ROADS_PATH), PROJECTED_CRS
        )

        origin_wgs = gpd.GeoSeries(
            [Point(origin_lon, origin_lat)], crs="EPSG:4326"
        ).to_crs(PROJECTED_CRS).iloc[0]

        selected_row = filtered_health.loc[
            filtered_health["facility_label"] == facility_choice
        ].iloc[0]
        destination_geom = selected_row.geometry
        if destination_geom.geom_type == "MultiPoint":
            destination_geom = list(destination_geom.geoms)[0]

        destination_wgs = gpd.GeoSeries(
            [destination_geom], crs="EPSG:4326"
        ).to_crs(PROJECTED_CRS).iloc[0]

        origin_node, origin_snap_m = nearest_graph_node(
            origin_wgs, graph_nodes, node_tree
        )
        destination_node, destination_snap_m = nearest_graph_node(
            destination_wgs, graph_nodes, node_tree
        )

        if origin_snap_m > 1500 or destination_snap_m > 1500:
            st.warning(
                "At least one endpoint is more than 1.5 km from the nearest "
                "road-graph node. The route may be unsuitable; check coordinates "
                "and road coverage."
            )

        if not nx.has_path(graph, origin_node, destination_node):
            st.error(
                "No connected road route exists between the snapped endpoints. "
                "The road layer may contain disconnected components or incomplete coverage."
            )
            st.session_state.pop("emergency_route_result", None)
        else:
            route_nodes = nx.shortest_path(
                graph, origin_node, destination_node, weight="weight"
            )
            route_distance_m = nx.path_weight(
                graph, route_nodes, weight="weight"
            )

            # Convert projected route-node coordinates back to WGS84.
            route_gdf = gpd.GeoSeries(
                [LineString(route_nodes)], crs=PROJECTED_CRS
            ).to_crs("EPSG:4326")
            route_coords = [
                [coord[1], coord[0]]
                for coord in route_gdf.iloc[0].coords
            ]

            route_km = route_distance_m / 1000.0
            estimated_minutes = (route_km / assumed_speed) * 60.0

            st.session_state["emergency_route_result"] = {
                "coords": route_coords,
                "distance_km": route_km,
                "estimated_minutes": estimated_minutes,
                "origin_snap_m": origin_snap_m,
                "destination_snap_m": destination_snap_m,
                "facility_name": selected_row["facility_name"],
                "facility_type": selected_row["facility_type"],
                "emergency_status": selected_row["emergency_status"],
                "origin_lat": origin_lat,
                "origin_lon": origin_lon,
            }
    except Exception as exc:
        st.exception(exc)
        st.session_state.pop("emergency_route_result", None)

route_result = st.session_state.get("emergency_route_result")

if route_result:
    r1, r2, r3 = st.columns(3)
    r1.metric("Shortest road-network distance", f"{route_result['distance_km']:.2f} km")
    r2.metric(
        "Estimated travel-time scenario",
        f"{route_result['estimated_minutes']:.1f} min",
    )
    r3.metric(
        "Endpoint snap distance",
        f"{route_result['origin_snap_m']:.0f} m / {route_result['destination_snap_m']:.0f} m",
    )
    st.write(
        f"**Destination:** {route_result['facility_name']} "
        f"({route_result['facility_type']})"
    )
    st.write(f"**Emergency tag interpretation:** {route_result['emergency_status']}")
    st.caption(
        "Travel-time scenario = computed graph distance ÷ user-selected average speed. "
        "It is not a measured ambulance response time."
    )

# -------------------- Map --------------------
st.divider()
st.subheader("Road network, healthcare facilities and calculated route")

health_wgs = filtered_health.to_crs("EPSG:4326")
map_center = health_wgs.geometry.union_all().centroid
map_obj = folium.Map(
    location=[map_center.y, map_center.x],
    zoom_start=12,
    tiles="CartoDB positron",
    control_scale=True,
)

if show_roads:
    roads_wgs = roads.to_crs("EPSG:4326")
    folium.GeoJson(
        json_safe_geojson(roads_wgs),
        name="Road network",
        style_function=lambda feature: {
            "color": "#7b8794", "weight": 1, "opacity": 0.4
        },
    ).add_to(map_obj)

facility_group = folium.FeatureGroup(name="Healthcare facilities", show=True)
for _, row in filtered_health.iterrows():
    geom = row.geometry
    if geom.geom_type == "MultiPoint":
        geom = list(geom.geoms)[0]
    if geom is None or geom.is_empty:
        continue
    status = row["emergency_status"]
    marker_color = (
        "green" if status == "Emergency tag present"
        else "red" if status == "Tagged emergency=no"
        else "gray"
    )
    folium.CircleMarker(
        location=[geom.y, geom.x],
        radius=4,
        color=marker_color,
        fill=True,
        fill_opacity=0.8,
        tooltip=row["facility_name"],
        popup=(
            f"<b>{row['facility_name']}</b><br>"
            f"Type: {row['facility_type']}<br>"
            f"Emergency tag: {status}"
        ),
    ).add_to(facility_group)
facility_group.add_to(map_obj)

if route_result:
    folium.PolyLine(
        route_result["coords"],
        color="#e11d48",
        weight=6,
        opacity=0.9,
        tooltip=f"Shortest road route: {route_result['distance_km']:.2f} km",
    ).add_to(map_obj)

    folium.Marker(
        [route_result["origin_lat"], route_result["origin_lon"]],
        tooltip="Origin",
        popup="Selected origin",
        icon=folium.Icon(color="blue", icon="play"),
    ).add_to(map_obj)

    folium.Marker(
        route_result["coords"][-1],
        tooltip="Snapped road-network destination",
        popup=route_result["facility_name"],
        icon=folium.Icon(color="red", icon="flag"),
    ).add_to(map_obj)

folium.LayerControl(collapsed=False).add_to(map_obj)

if route_result:
    bounds = route_result["coords"]
    map_obj.fit_bounds(bounds)

st_folium(map_obj, width=None, height=650, returned_objects=[])

# -------------------- Facility inventory --------------------
st.divider()
st.subheader("Healthcare facility inventory")
inventory_cols = [
    col for col in [
        "facility_name", "facility_type", "amenity_type",
        "healthcare_type", "emergency_tag", "emergency_status"
    ] if col in filtered_health.columns
]
inventory = filtered_health[inventory_cols].copy()
st.dataframe(inventory, width="stretch", hide_index=True)
st.download_button(
    "Download filtered healthcare inventory (CSV)",
    data=inventory.to_csv(index=False).encode("utf-8"),
    file_name="indore_healthcare_facility_inventory.csv",
    mime="text/csv",
)

# -------------------- Methodology notes --------------------
st.divider()
st.subheader("Routing methodology and limitations")
st.markdown(
    """
    **How the route is produced**
    1. Road geometries are projected to a metric coordinate system (UTM zone 43N).
    2. Shapely `unary_union` nodes geometric road crossings.
    3. A NetworkX graph is built from the noded road segments, with segment length
       in metres as the edge weight.
    4. Origin and destination are snapped to their nearest graph nodes.
    5. NetworkX computes the shortest-distance path and the route is drawn in red.

    **Important limitations**
    - The graph is undirected: one-way restrictions are not applied.
    - Road class, speed limits, turn restrictions, access restrictions and closures
      are not incorporated into route cost.
    - Snapping to the nearest graph node is an approximation; the endpoint may not
      lie exactly on the road.
    - Geometric crossings are treated as connected after noding, even if a bridge,
      tunnel or grade separation means they are not connected in reality.
    - Travel time is a distance/speed scenario using the selected average speed.
    - Healthcare tags do not verify emergency treatment capability or availability.
    - This is a prototype routing analysis, not live navigation or ambulance dispatch.
    """
)
