import os
import math
import time
import json
import heapq
import hashlib
import logging
from urllib.parse import urlencode, quote

import pandas as pd
import requests
import gspread
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

# ---------------------------- SETTINGS ----------------------------

SPREADSHEET_NAME = "Logistics"
LOCATIONS_TAB = "Locations"
VEHICLES_TAB = "Vehicles"

SERVICE_ACCOUNT_FILE = "service_account.json"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "Put API here").strip()
CARTO_API_KEY = os.getenv("CARTO_API_KEY", "Put API here").strip()

ROUTING_MODE = "pickup"
SOLVER_TIME_LIMIT_SECONDS = 30
OSRM_REQUEST_TIMEOUT_SECONDS = 30
OSRM_BASE_URL = "http://router.project-osrm.org/table/v1/driving"
AVG_VEHICLE_SPEED_KMH=21.5

# Continuous polling interval (seconds)


# Penalty for skipping a customer location only when total demand > total fleet capacity
DROP_PENALTY = 100000

OUTPUT_TABS = {
    "routing": "Routing_Results",
    "dijkstra": "Dijkstra_Paths",
    "maps": "Map_Links",
    "summary": "Optimization_Summary",
    "inventory": "Inventory_Results",
    "ai": "AI_Report",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# Cache to prevent redundant Gemini API calls on 15-second loops when data hasn't changed
_LAST_DATA_HASH = None
_LAST_REPORT_TEXT = None


# ------------------------- GOOGLE SHEETS --------------------------

def connect_google_sheets():
    if not os.path.isfile(SERVICE_ACCOUNT_FILE):
        raise FileNotFoundError(
            f"'{SERVICE_ACCOUNT_FILE}' was not found. Put your Google service-account "
            "JSON file beside this Python script."
        )
    client = gspread.service_account(filename=SERVICE_ACCOUNT_FILE)
    return client.open(SPREADSHEET_NAME)


def read_tab(spreadsheet, tab_name):
    ws = spreadsheet.worksheet(tab_name)
    df = pd.DataFrame(ws.get_all_records())
    if df.empty:
        raise ValueError(f"Worksheet '{tab_name}' has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def write_dataframe(spreadsheet, tab_name, df):
    """Create an output tab if missing, then replace its contents."""
    try:
        ws = spreadsheet.worksheet(tab_name)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(
            title=tab_name,
            rows=max(100, len(df) + 10),
            cols=max(10, len(df.columns) + 3),
        )

    ws.clear()
    safe = df.copy().fillna("")
    values = [safe.columns.astype(str).tolist()]
    if not safe.empty:
        values.extend(safe.astype(object).values.tolist())
    ws.update(values=values, range_name="A1", value_input_option="USER_ENTERED")


# -------------------------- DATA VALIDATION -----------------------

def require_columns(df, required, tab_name):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"'{tab_name}' is missing columns {missing}. Required columns: {required}"
        )


def prepare_data(locations, vehicles):
    required_locations = [
        "location_id", "name", "demand_qty", "location_type",
        "initial_stock", "max_capacity", "minimum_safety_stock",
        "holding_cost", "service_time_min", "latitude", "longitude",
    ]
    require_columns(locations, required_locations, LOCATIONS_TAB)
    require_columns(vehicles, ["vehicle_id", "capacity", "available"], VEHICLES_TAB)

    locations = locations.copy()
    vehicles = vehicles.copy()

    locations["location_id"] = locations["location_id"].astype(str).str.strip()
    locations["name"] = locations["name"].astype(str).str.strip()
    locations["location_type"] = locations["location_type"].astype(str).str.strip().str.lower()

    numeric_location_cols = [
        "demand_qty", "initial_stock", "max_capacity",
        "minimum_safety_stock", "holding_cost", "service_time_min",
        "latitude", "longitude",
    ]
    for col in numeric_location_cols:
        locations[col] = pd.to_numeric(locations[col], errors="coerce")

    if locations[["location_id", "name"]].isna().any().any():
        raise ValueError("Every location must have a location_id and name.")
    if (locations["location_id"].str.strip() == "").any() or (locations["name"].str.strip() == "").any():
        raise ValueError("Location IDs and names cannot be blank.")
    if locations["location_id"].duplicated().any():
        dupes = locations.loc[locations["location_id"].duplicated(), "location_id"].tolist()
        raise ValueError(f"Duplicate location_id values: {dupes}")

    if locations[numeric_location_cols].isna().any().any():
        bad = locations[numeric_location_cols].columns[
            locations[numeric_location_cols].isna().any()
        ].tolist()
        raise ValueError(f"Blank/non-numeric values found in location columns: {bad}")

    if (locations[["demand_qty", "initial_stock", "max_capacity",
                   "minimum_safety_stock", "holding_cost", "service_time_min"]] < 0).any().any():
        raise ValueError("Demand, stock, capacity, safety stock, cost and service time cannot be negative.")

    depot_mask = locations["location_type"].isin(["depot", "warehouse", "central depot"])
    if int(depot_mask.sum()) != 1:
        raise ValueError("Exactly one location must have location_type='depot'.")

    vehicles["vehicle_id"] = vehicles["vehicle_id"].astype(str).str.strip()
    vehicles["capacity"] = pd.to_numeric(vehicles["capacity"], errors="coerce")
    available_values = vehicles["available"].astype(str).str.strip().str.lower()
    vehicles["available"] = available_values.isin(["true", "yes", "1", "available", "y"])
    vehicles = vehicles[vehicles["available"]].copy()

    if vehicles.empty:
        raise ValueError("No available vehicles were found in the Vehicles tab.")
    if vehicles["capacity"].isna().any() or (vehicles["capacity"] <= 0).any():
        raise ValueError("Every available vehicle must have a positive numeric capacity.")

    locations = locations.reset_index(drop=True)
    depot_index = int(locations.index[locations["location_type"].isin(
        ["depot", "warehouse", "central depot"]
    )][0])
    vehicles = vehicles.reset_index(drop=True)

    # A depot's demand is never counted as pickup demand.
    locations.loc[depot_index, "demand_qty"] = 0
    return locations, vehicles, depot_index


# ---------------------- OSRM DISTANCE MATRIX ----------------------

def get_osrm_matrix(locations):
    """Fetch road distance (km) and duration (min) matrices via OSRM Table API."""
    n = len(locations)
    coords = ";".join(
        f"{row['longitude']},{row['latitude']}" for _, row in locations.iterrows()
    )
    url = f"{OSRM_BASE_URL}/{coords}"
    params = {"annotations": "distance,duration"}

    response = requests.get(url, params=params, timeout=OSRM_REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()

    if payload.get("code") != "Ok":
        raise RuntimeError(
            f"OSRM API error: {payload.get('code')} - {payload.get('message', '')}"
        )

    raw_distances = payload.get("distances")
    raw_durations = payload.get("durations")
    if raw_distances is None or raw_durations is None:
        raise RuntimeError("OSRM response did not include distance/duration matrices.")

    distance_km = [[0] * n for _ in range(n)]
    duration_min = [[0] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                distance_km[i][j] = 0
                duration_min[i][j] = 0
                continue
            dist_m = raw_distances[i][j]
            dur_s = raw_durations[i][j]
            if dist_m is None or dur_s is None:
                raise RuntimeError(
                    f"No driving route found by OSRM from {locations.iloc[i]['location_id']} "
                    f"to {locations.iloc[j]['location_id']}."
                )
            dist_km_exact = dist_m / 1000.0
            distance_km[i][j] = int(math.ceil(dist_km_exact))
            duration_min[i][j] = int(math.ceil((dist_km_exact / AVG_VEHICLE_SPEED_KMH) * 60.0))
    return distance_km, duration_min


# ------------------------------- DIJKSTRA --------------------------

def dijkstra(graph, start):
    """Return shortest distances and predecessor nodes from start."""
    distances = {node: float("inf") for node in graph}
    previous = {node: None for node in graph}
    distances[start] = 0
    queue = [(0, start)]

    while queue:
        current_distance, node = heapq.heappop(queue)
        if current_distance != distances[node]:
            continue
        for neighbor, weight in graph[node].items():
            if weight < 0:
                raise ValueError("Dijkstra cannot use negative edge weights.")
            candidate = current_distance + weight
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(queue, (candidate, neighbor))
    return distances, previous


def reconstruct_path(previous, start, end):
    path = []
    node = end
    while node is not None:
        path.append(node)
        if node == start:
            break
        node = previous[node]
    if not path or path[-1] != start:
        return []
    return list(reversed(path))


def build_dijkstra_results(locations, distance_km):
    graph = {
        i: {j: int(distance_km[i][j]) for j in range(len(locations)) if j != i}
        for i in range(len(locations))
    }
    rows = []
    for start in range(len(locations)):
        distances, previous = dijkstra(graph, start)
        for end in range(len(locations)):
            if start == end:
                continue
            path = reconstruct_path(previous, start, end)
            rows.append({
                "source_id": locations.iloc[start]["location_id"],
                "source_name": locations.iloc[start]["name"],
                "destination_id": locations.iloc[end]["location_id"],
                "destination_name": locations.iloc[end]["name"],
                "shortest_distance_km": round(distances[end], 2),
                "path_location_ids": " -> ".join(locations.iloc[k]["location_id"] for k in path),
                "path_location_names": " -> ".join(locations.iloc[k]["name"] for k in path),
                "method_note": "Dijkstra on location-to-location OSRM road-distance graph",
            })
    return pd.DataFrame(rows)


# ----------------------------- OR-TOOLS VRP ------------------------

def optimize_routes(locations, vehicles, depot_index, distance_km, duration_min):
    node_count = len(locations)
    vehicle_count = len(vehicles)
    starts = [depot_index] * vehicle_count
    ends = [depot_index] * vehicle_count

    manager = pywrapcp.RoutingIndexManager(node_count, vehicle_count, starts, ends)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        a, b = manager.IndexToNode(from_index), manager.IndexToNode(to_index)
        return int(distance_km[a][b])

    distance_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(distance_idx)

    def time_callback(from_index, to_index):
        a, b = manager.IndexToNode(from_index), manager.IndexToNode(to_index)
        service = 0 if a == depot_index else int(round(locations.iloc[a]["service_time_min"]))
        return int(duration_min[a][b] + service)

    time_idx = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(time_idx, 0, 24 * 60, True, "Time")

    demands = locations["demand_qty"].round().astype(int).tolist()

    def demand_callback(from_index):
        node = manager.IndexToNode(from_index)
        return 0 if node == depot_index else int(demands[node])

    demand_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    capacities = vehicles["capacity"].round().astype(int).tolist()
    routing.AddDimensionWithVehicleCapacity(demand_idx, 0, capacities, True, "Load")

    # Allow dropping stops with a high penalty if total demand > total capacity
    for node in range(node_count):
        if node == depot_index:
            continue
        routing.AddDisjunction([manager.NodeToIndex(node)], DROP_PENALTY)

    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search.time_limit.seconds = SOLVER_TIME_LIMIT_SECONDS

    solution = routing.SolveWithParameters(search)
    if solution is None:
        total_demand = int(locations.loc[locations.index != depot_index, "demand_qty"].sum())
        max_total_capacity = int(sum(capacities))
        raise RuntimeError(
            "OR-Tools could not find a feasible solution. Check individual vehicle capacities, "
            f"total demand ({total_demand}) and total available capacity ({max_total_capacity}), "
            "and verify the input data."
        )

    visited_nodes = set()
    route_rows = []
    route_summaries = []
    for v in range(vehicle_count):
        index = routing.Start(v)
        route_nodes = [depot_index]
        while not routing.IsEnd(index):
            next_index = solution.Value(routing.NextVar(index))
            next_node = manager.IndexToNode(next_index)
            if next_node != depot_index:
                route_nodes.append(next_node)
                visited_nodes.add(next_node)
            index = next_index
        if len(route_nodes) == 1:
            continue
        route_nodes.append(depot_index)

        cumulative_load = 0
        route_distance = 0
        route_travel = 0
        for stop_no, node in enumerate(route_nodes):
            if stop_no > 0:
                prev = route_nodes[stop_no - 1]
                route_distance += distance_km[prev][node]
                route_travel += duration_min[prev][node]
            if node != depot_index:
                cumulative_load += demands[node]

            prev_node = route_nodes[stop_no - 1] if stop_no > 0 else None
            leg_km = distance_km[prev_node][node] if prev_node is not None else 0
            leg_min = duration_min[prev_node][node] if prev_node is not None else 0
            route_rows.append({
                "vehicle_id": vehicles.iloc[v]["vehicle_id"],
                "stop_number": stop_no,
                "location_id": locations.iloc[node]["location_id"],
                "location_name": locations.iloc[node]["name"],
                "location_type": locations.iloc[node]["location_type"],
                "pickup_qty": 0 if node == depot_index else demands[node],
                "cumulative_load": cumulative_load,
                "vehicle_capacity": capacities[v],
                "distance_from_previous_km": leg_km,
                "travel_time_from_previous_min": leg_min,
            })

        route_summaries.append({
            "vehicle_id": vehicles.iloc[v]["vehicle_id"],
            "stops_including_depot": len(route_nodes),
            "customer_stops": len(route_nodes) - 2,
            "total_pickup_qty": cumulative_load,
            "vehicle_capacity": capacities[v],
            "capacity_utilization_pct": round((cumulative_load / capacities[v]) * 100, 2),
            "route_distance_km": route_distance,
            "travel_time_min": route_travel,
            "route_location_ids": " -> ".join(locations.iloc[k]["location_id"] for k in route_nodes),
            "route_location_names": " -> ".join(locations.iloc[k]["name"] for k in route_nodes),
        })

    skipped_ids = [
        locations.iloc[n]["location_id"]
        for n in range(node_count)
        if n != depot_index and n not in visited_nodes
    ]

    route_df = pd.DataFrame(route_rows)
    route_summary_df = pd.DataFrame(route_summaries)
    summary = {
        "status": "OPTIMAL/FEASIBLE SOLUTION FOUND",
        "routing_mode": ROUTING_MODE,
        "distance_source": "OSRM (OpenStreetMap)",
        "locations_including_depot": len(locations),
        "customer_locations_visited": len(visited_nodes),
        "skipped_locations_count": len(skipped_ids),
        "skipped_location_ids": ", ".join(skipped_ids) if skipped_ids else "None",
        "available_vehicles": len(vehicles),
        "vehicles_used": len(route_summary_df),
        "total_pickup_quantity": int(route_summary_df["total_pickup_qty"].sum()) if not route_summary_df.empty else 0,
        "total_distance_km": int(route_summary_df["route_distance_km"].sum()) if not route_summary_df.empty else 0,
        "total_travel_time_min": int(route_summary_df["travel_time_min"].sum()) if not route_summary_df.empty else 0,
        "average_capacity_utilization_pct": round(route_summary_df["capacity_utilization_pct"].mean(), 2) if not route_summary_df.empty else 0,
        "solver_time_limit_seconds": SOLVER_TIME_LIMIT_SECONDS,
    }
    return route_df, route_summary_df, summary


# ---------------------------- MAP LINKS ----------------------------

def route_map_url(route_location_ids, locations):
    """Build a free Google Maps Directions URL using lat,lon coordinates (no API key needed)."""
    id_to_place = {
        str(row["location_id"]): f"{row['latitude']},{row['longitude']}"
        for _, row in locations.iterrows()
    }

    ids = [x.strip() for x in str(route_location_ids).split(" -> ") if x.strip()]
    places = [id_to_place[x] for x in ids if x in id_to_place]
    if len(places) < 2:
        return ""

    params = {
        "api": "1",
        "origin": places[0],
        "destination": places[-1],
        "travelmode": "driving",
    }
    if len(places) > 2:
        params["waypoints"] = "|".join(places[1:-1])
    return "https://www.google.com/maps/dir/?" + urlencode(params, safe=",:|")


def build_map_links(route_summary_df, locations):
    rows = []
    for _, row in route_summary_df.iterrows():
        rows.append({
            "vehicle_id": row["vehicle_id"],
            "route_location_names": row["route_location_names"],
            "route_distance_km": row["route_distance_km"],
            "travel_time_min": row["travel_time_min"],
            "directions_link": route_map_url(row["route_location_ids"], locations),
        })
    return pd.DataFrame(rows)


# ---------------------------- INVENTORY ----------------------------

def build_inventory_results(locations):
    inv = locations[[
        "location_id", "name", "initial_stock", "max_capacity",
        "demand_qty", "minimum_safety_stock", "holding_cost",
    ]].copy()
    inv = inv.rename(columns={"name": "location_name"})
    inv["stock_status"] = inv.apply(
        lambda r: "BELOW SAFETY STOCK"
        if r["initial_stock"] < r["minimum_safety_stock"] else "OK",
        axis=1,
    )
    inv["stock_gap_to_safety_level"] = (
        inv["minimum_safety_stock"] - inv["initial_stock"]
    ).clip(lower=0)
    return inv


# --------------------------- GEMINI AI REPORT ----------------------

def build_fallback_report(summary, route_summary_df, inventory_df):
    below = int((inventory_df["stock_status"] == "BELOW SAFETY STOCK").sum())
    lines = [
        "OPTIMIZATION REPORT",
        "",
        f"Status: {summary['status']}",
        f"Distance Source: {summary['distance_source']}",
        f"Customer locations visited: {summary['customer_locations_visited']}",
        f"Skipped locations: {summary['skipped_location_ids']}",
        f"Vehicles used: {summary['vehicles_used']} of {summary['available_vehicles']}",
        f"Total pickup quantity: {summary['total_pickup_quantity']}",
        f"Total route distance: {summary['total_distance_km']} km",
        f"Total driving time: {summary['total_travel_time_min']} minutes",
        f"Average vehicle capacity utilization: {summary['average_capacity_utilization_pct']}%",
        f"Locations below minimum safety stock: {below}",
        "",
        "Route details:",
    ]
    for _, r in route_summary_df.iterrows():
        lines.append(
            f"- {r['vehicle_id']}: {r['route_location_names']}; "
            f"{r['route_distance_km']} km; {r['travel_time_min']} min; "
            f"{r['capacity_utilization_pct']}% capacity utilization."
        )
    lines += [
        "",
        "Interpretation: OR-Tools generated a capacity-constrained pickup routing plan "
        "using the OSRM road-distance and travel-time matrix. Dijkstra results are "
        "reported separately as shortest paths through the location graph.",
        "Limitations: inventory status is a safety-stock check only. No replenishment "
        "quantity or multi-period inventory policy has been optimized.",
    ]
    return "\n".join(lines)


def generate_ai_report(summary, route_summary_df, inventory_df):
    fallback = build_fallback_report(summary, route_summary_df, inventory_df)
    if not GEMINI_API_KEY:
        logging.warning("GEMINI_API_KEY not set. Writing the built-in report instead of a Gemini report.")
        return "GEMINI REPORT NOT GENERATED (GEMINI_API_KEY missing)\n\n" + fallback

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        payload = {
            "optimization_summary": summary,
            "vehicle_routes": route_summary_df.to_dict(orient="records"),
            "inventory_below_safety_stock": inventory_df[
                inventory_df["stock_status"] == "BELOW SAFETY STOCK"
            ].to_dict(orient="records"),
        }

        system_instruction = (
            "You are an operations research analyst. Write a concise, professional "
            "project report with headings: Executive Summary, Routing Results, "
            "Dijkstra Shortest-Path Analysis, Inventory Status, Observations, "
            "Limitations and Recommendations. Use only supplied data. Do not invent "
            "savings, baseline comparisons, map observations, or optimality proofs. "
            "Explain that Dijkstra is applied to the location graph if relevant."
        )

        models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
        last_error = ""

        for model_name in models_to_try:
            for attempt in range(3):
                try:
                    logging.info(f"Trying Gemini model: {model_name} (attempt {attempt + 1})...")
                    response = client.models.generate_content(
                        model=model_name,
                        contents=f"Analyze these optimization results:\n{payload}",
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2,
                        ),
                    )
                    text = getattr(response, "text", None)
                    if text:
                        return text.strip()
                except Exception as exc:
                    last_error = f"{model_name}: {exc}"
                    logging.warning(f"Attempt failed for {model_name}: {exc}")
                    time.sleep(5)

        return f"Gemini report generation failed ({last_error}).\n\nBuilt-in report follows:\n\n{fallback}"
    except Exception as exc:
        logging.exception("Gemini report generation failed.")
        return f"Gemini report generation failed: {exc}\n\nBuilt-in report follows:\n\n{fallback}"


# --------------------------- SUMMARY & VISUALS ---------------------

def summary_to_dataframe(summary, route_summary_df):
    rows = [{"metric": k, "value": v} for k, v in summary.items()]
    rows.append({"metric": "route_count", "value": len(route_summary_df)})
    return pd.DataFrame(rows)


def build_report_visuals(route_summary_df, inventory_df):
    """Build text-based visual bar charts and QuickChart =IMAGE() formulas for Google Sheets."""
    lines = ["", "==================== VISUAL ANALYTICS ====================", ""]

    # 1. Text-based bar chart for Vehicle Capacity Utilization
    lines.append("VEHICLE CAPACITY UTILIZATION:")
    for _, r in route_summary_df.iterrows():
        pct = float(r["capacity_utilization_pct"])
        filled = int(round(pct / 5))
        bar = "鈻�" * filled + "鈻�" * max(0, 20 - filled)
        lines.append(
            f"{r['vehicle_id']:<8} | {bar} | {pct:>6.2f}% ({r['total_pickup_qty']}/{r['vehicle_capacity']})"
        )

    lines.append("")

    # 2. Text-based bar chart for Stock vs Safety Stock
    lines.append("INVENTORY vs. MINIMUM SAFETY STOCK:")
    max_val = max(
        inventory_df["initial_stock"].max(),
        inventory_df["minimum_safety_stock"].max(),
        1,
    )
    for _, r in inventory_df.iterrows():
        stock_blocks = int(round((r["initial_stock"] / max_val) * 20))
        bar = "鈻�" * stock_blocks
        flag = " [LOW]" if r["stock_status"] == "BELOW SAFETY STOCK" else ""
        lines.append(
            f"{r['location_id']:<8} | {bar:<20} | Stock: {int(r['initial_stock'])} / Safety: {int(r['minimum_safety_stock'])}{flag}"
        )

    # 3. Embedded Chart Image Formula for Google Sheets
    if not route_summary_df.empty:
        chart_config = {
            "type": "bar",
            "data": {
                "labels": route_summary_df["vehicle_id"].tolist(),
                "datasets": [
                    {
                        "label": "Capacity Utilization (%)",
                        "data": route_summary_df["capacity_utilization_pct"].tolist(),
                        "backgroundColor": "#4363d8",
                    },
                    {
                        "label": "Route Distance (km)",
                        "data": route_summary_df["route_distance_km"].tolist(),
                        "backgroundColor": "#3cb44b",
                    },
                ],
            },
            "options": {
                "title": {"display": True, "text": "Vehicle Utilization & Route Distance"}
            },
        }
        encoded = quote(json.dumps(chart_config))
        chart_url = f"https://quickchart.io/chart?w=600&h=300&c={encoded}"
        lines.append("")
        lines.append("LIVE CHART (Expand row height in Google Sheets to view):")
        lines.append(f'=IMAGE("{chart_url}")')

    return lines


def report_to_dataframe(report_text, route_summary_df=None, inventory_df=None):
    all_lines = report_text.splitlines()
    if route_summary_df is not None and inventory_df is not None:
        all_lines.extend(build_report_visuals(route_summary_df, inventory_df))
    return pd.DataFrame({"AI_Report": all_lines})


# ----------------------- LOCAL MAP & CHARTS ------------------------

def get_osrm_route_geometry(coords_list):
    """Fetch actual road-following coordinates between route stops from OSRM."""
    coord_str = ";".join(f"{lon},{lat}" for lat, lon in coords_list)
    url = f"http://router.project-osrm.org/route/v1/driving/{coord_str}"
    params = {"overview": "full", "geometries": "geojson"}
    try:
        resp = requests.get(url, params=params, timeout=15)
        data = resp.json()
        if data.get("code") == "Ok" and data.get("routes"):
            return [[pt[1], pt[0]] for pt in data["routes"][0]["geometry"]["coordinates"]]
    except Exception as exc:
        logging.warning(f"Could not fetch road geometry from OSRM, using straight lines: {exc}")
    return coords_list


def generate_visualizations(locations, depot_index, route_summary_df, inventory_df):
    """Generate an interactive Folium road map (HTML) using Carto Voyager tiles and summary charts (PNG)."""
    import folium
    import matplotlib.pyplot as plt

    depot_row = locations.iloc[depot_index]
    route_map = folium.Map(
        location=[depot_row["latitude"], depot_row["longitude"]],
        zoom_start=12,
        tiles=f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={CARTO_API_KEY}",
        attr="漏 OpenStreetMap contributors 漏 CARTO",
    )

    colors = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6"]
    id_to_row = {str(r["location_id"]): r for _, r in locations.iterrows()}

    folium.Marker(
        location=[depot_row["latitude"], depot_row["longitude"]],
        popup=f"<b>DEPOT: {depot_row['name']}</b><br>Stock: {depot_row['initial_stock']}",
        tooltip=f"Depot: {depot_row['name']}",
        icon=folium.Icon(color="black", icon="home", prefix="fa"),
    ).add_to(route_map)

    for idx, r in route_summary_df.iterrows():
        color = colors[idx % len(colors)]
        stop_ids = [s.strip() for s in str(r["route_location_ids"]).split(" -> ") if s.strip()]
        stop_coords = [
            [id_to_row[sid]["latitude"], id_to_row[sid]["longitude"]]
            for sid in stop_ids if sid in id_to_row
        ]

        road_path = get_osrm_route_geometry(stop_coords)
        folium.PolyLine(
            locations=road_path,
            color=color,
            weight=5,
            opacity=0.85,
            tooltip=(
                f"{r['vehicle_id']} | Distance: {r['route_distance_km']} km | "
                f"Load: {r['total_pickup_qty']}/{r['vehicle_capacity']} ({r['capacity_utilization_pct']}%)"
            ),
        ).add_to(route_map)

        for stop_order, sid in enumerate(stop_ids[1:-1], start=1):
            loc = id_to_row[sid]
            folium.CircleMarker(
                location=[loc["latitude"], loc["longitude"]],
                radius=8,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.9,
                popup=(
                    f"<b>{loc['name']} ({sid})</b><br>"
                    f"Vehicle: {r['vehicle_id']} (Stop #{stop_order})<br>"
                    f"Pickup Demand: {loc['demand_qty']}<br>"
                    f"Stock: {loc['initial_stock']} / Safety: {loc['minimum_safety_stock']}"
                ),
                tooltip=f"{r['vehicle_id']} #{stop_order}: {loc['name']}",
            ).add_to(route_map)

    map_file = "twin_route_map.html"
    route_map.save(map_file)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if not route_summary_df.empty:
        axes[0].bar(
            route_summary_df["vehicle_id"],
            route_summary_df["capacity_utilization_pct"],
            color=colors[:len(route_summary_df)],
        )
        axes[0].axhline(100, color="red", linestyle="--", linewidth=1, label="Max Capacity (100%)")
        axes[0].set_title("Vehicle Capacity Utilization (%)")
        axes[0].set_ylabel("Utilization (%)")
        axes[0].set_ylim(0, 115)
        axes[0].legend()

    cust_inv = inventory_df[inventory_df["location_id"] != depot_row["location_id"]]
    x = range(len(cust_inv))
    axes[1].bar(x, cust_inv["initial_stock"], width=0.4, label="Initial Stock", color="#4363d8")
    axes[1].bar([i + 0.4 for i in x], cust_inv["minimum_safety_stock"], width=0.4, label="Safety Stock", color="#f58231")
    axes[1].set_xticks([i + 0.2 for i in x])
    axes[1].set_xticklabels(cust_inv["location_id"], rotation=45)
    axes[1].set_title("Inventory Stock vs. Minimum Safety Stock")
    axes[1].set_ylabel("Units")
    axes[1].legend()

    plt.tight_layout()
    chart_file = "optimization_charts.png"
    plt.savefig(chart_file, dpi=150)
    plt.close(fig)

    return map_file, chart_file


# ----------------- GEMINI SCHEMATIC HUB-AND-SPOKE UI ---------------

def generate_schematic_dashboard(locations, depot_index, summary, route_summary_df):
    """Use Gemini API to generate a clean SVG/HTML hub-and-spoke schematic dashboard."""
    output_file = "route_schematic_dashboard.html"
    if not GEMINI_API_KEY:
        logging.warning("GEMINI_API_KEY not set. Skipping Gemini schematic dashboard.")
        return None

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)
    depot_name = locations.iloc[depot_index]["name"]

    dashboard_data = {
        "depot_name": depot_name,
        "kpis": {
            "vehicles_used": f"{summary['vehicles_used']} / {summary['available_vehicles']}",
            "total_distance_km": f"{summary['total_distance_km']} km",
            "total_pickup_qty": summary["total_pickup_quantity"],
            "skipped_stops": summary.get("skipped_locations_count", 0),
        },
        "routes": route_summary_df[[
            "vehicle_id",
            "route_location_ids",
            "customer_stops",
            "total_pickup_qty",
            "vehicle_capacity",
            "route_distance_km",
            "travel_time_min",
        ]].to_dict(orient="records"),
    }

    prompt = f"""
Create a complete, self-contained HTML + inline SVG dashboard matching a clean, modern logistics schematic UI:
1. Top KPI row with 4 light-beige rounded metric cards:
   - Vehicles Used: {dashboard_data['kpis']['vehicles_used']}
   - Total Distance: {dashboard_data['kpis']['total_distance_km']}
   - Total Pickup Qty: {dashboard_data['kpis']['total_pickup_qty']}
   - Skipped / Breaches: {dashboard_data['kpis']['skipped_stops']}
2. Center Hub-and-Spoke Schematic SVG Diagram (not to scale, radially arranged around a dark rounded rectangle in the center labeled "{depot_name}"):
   - Each vehicle route gets a distinct clean color (purple, green, orange-red, blue, gold, magenta).
   - Draw lines connecting the central depot out through each stop's circular node (labeled with its location_id) in exact sequence and back to the depot.
   - If a route's total_pickup_qty exceeds vehicle_capacity, draw its lines dashed; otherwise solid.
3. Below the SVG, render a clean, borderless summary table with columns:
   - Vehicle (with color swatch) | Stops (pickup sequence) | Stops Count | Pickup Qty | Dist km | Time min
4. Use clean sans-serif typography (Inter / system-ui), off-white background (#f7f6f2), and crisp spacing.
5. Output ONLY valid HTML code starting with <!DOCTYPE html> and no markdown fences.

Data:
{json.dumps(dashboard_data, indent=2)}
"""

    for model_name in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]:
        try:
            logging.info(f"Generating schematic visualization via Gemini ({model_name})...")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
            html_code = getattr(response, "text", "").strip()
            if html_code.startswith("```"):
                html_code = "\n".join(html_code.splitlines()[1:-1])
            if "<svg" in html_code.lower():
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(html_code)
                return output_file
        except Exception as exc:
            logging.warning(f"Schematic generation failed on {model_name}: {exc}")
            time.sleep(3)

    return None


# -------------------------------- MAIN -----------------------------

def compute_data_fingerprint(locations, vehicles):
    """Create a deterministic hash of input tables to detect sheet edits."""
    raw = locations.to_json() + "|" + vehicles.to_json()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def main():
    global _LAST_DATA_HASH, _LAST_REPORT_TEXT

    print("\n========== INVENTORY & VEHICLE ROUTING SYSTEM (OSRM) ==========")
    print("1. Connecting to Google Sheets...")
    spreadsheet = connect_google_sheets()

    print("2. Reading Locations and Vehicles tabs...")
    locations_raw = read_tab(spreadsheet, LOCATIONS_TAB)
    vehicles_raw = read_tab(spreadsheet, VEHICLES_TAB)
    locations, vehicles, depot_index = prepare_data(locations_raw, vehicles_raw)

    current_hash = compute_data_fingerprint(locations, vehicles)
    data_changed = current_hash != _LAST_DATA_HASH

    print(f"   Locations: {len(locations)} | Available vehicles: {len(vehicles)}")
    print(f"   Depot: {locations.iloc[depot_index]['name']}")

    print("3. Requesting OSRM road-distance and travel-time matrix...")
    distance_km, duration_min = get_osrm_matrix(locations)

    print("4. Running Dijkstra shortest-path analysis...")
    dijkstra_df = build_dijkstra_results(locations, distance_km)

    print("5. Running Google OR-Tools vehicle routing optimization...")
    routing_df, route_summary_df, summary = optimize_routes(
        locations, vehicles, depot_index, distance_km, duration_min
    )

    print("6. Checking inventory safety-stock status...")
    inventory_df = build_inventory_results(locations)

    print("7. Creating route map links...")
    map_links_df = build_map_links(route_summary_df, locations)

    if data_changed or _LAST_REPORT_TEXT is None:
        print("8. Input data changed (or initial run) 鈥� generating Gemini AI report...")
        report_text = generate_ai_report(summary, route_summary_df, inventory_df)
        _LAST_REPORT_TEXT = report_text
    else:
        print("8. Input data unchanged 鈥� reusing cached Gemini AI report to preserve API quota...")
        report_text = _LAST_REPORT_TEXT

    print("9. Writing all outputs to Google Sheets...")
    write_dataframe(spreadsheet, OUTPUT_TABS["routing"], routing_df)
    write_dataframe(spreadsheet, OUTPUT_TABS["dijkstra"], dijkstra_df)
    write_dataframe(spreadsheet, OUTPUT_TABS["maps"], map_links_df)
    write_dataframe(spreadsheet, OUTPUT_TABS["summary"], summary_to_dataframe(summary, route_summary_df))
    write_dataframe(spreadsheet, OUTPUT_TABS["inventory"], inventory_df)
    write_dataframe(
        spreadsheet,
        OUTPUT_TABS["ai"],
        report_to_dataframe(report_text, route_summary_df, inventory_df),
    )

    print("10. Generating local interactive Carto Voyager map and analytics charts...")
    map_file, chart_file = generate_visualizations(
        locations, depot_index, route_summary_df, inventory_df
    )

    schematic_file = "route_schematic_dashboard.html"
    if data_changed or not os.path.isfile(schematic_file):
        print("11. Generating Gemini hub-and-spoke schematic dashboard...")
        generated_schematic = generate_schematic_dashboard(
            locations, depot_index, summary, route_summary_df
        )
        if generated_schematic:
            schematic_file = generated_schematic
    else:
        print("11. Input data unchanged 鈥� keeping existing schematic dashboard...")

    _LAST_DATA_HASH = current_hash

    print("\n========== OPTIMIZATION SUMMARY ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n========== VEHICLE ROUTES ==========")
    if route_summary_df.empty:
        print("No vehicle routes were produced.")
    else:
        print(route_summary_df[[
            "vehicle_id", "customer_stops", "total_pickup_qty",
            "capacity_utilization_pct", "route_distance_km", "travel_time_min",
        ]].to_string(index=False))

    print("\nAll results were uploaded to Google Sheets and saved locally:")
    print(f" - Interactive Map:     {os.path.abspath(map_file)}")
    print(f" - Analytics Chart:     {os.path.abspath(chart_file)}")
    if os.path.isfile(schematic_file):
        print(f" - Schematic Dashboard: {os.path.abspath(schematic_file)}")

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        logging.exception("Program stopped.")
        print(f"\nERROR: {error}")
        print("Check the required sheet columns (including latitude & longitude), credentials, and internet connection.")
