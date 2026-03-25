import os
import math
import json
import time
from math import ceil
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer
import hdbscan
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
import folium
from folium.plugins import MarkerCluster
from sklearn.metrics import silhouette_score


def to_json_safe(obj):
    """Convert numpy types recursively to Python native types for JSON."""
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_json_safe(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    else:
        return obj



VEHICLE_CAPACITY = 800                
HDBSCAN_MIN_CLUSTER_SIZE = 15
HDBSCAN_MIN_SAMPLES = 5
GLS_TIME_LIMIT_SEC = 25                 
SCALE_EUCLIDEAN = 1.25             
DISTANCE_PENALTY_POWER = 1.03          

ROUTES_CSV = "improved_stops_routes.csv"
STOPS_CSV = "improved_stops.csv"
METRICS_JSON = "metrics_report.json"
METRICS_CSV = "metrics_report.csv"
MAP_HTML = "waste_routes_map.html"

transformer = Transformer.from_crs("epsg:4326", "epsg:3857", always_xy=True)
inv_transformer = Transformer.from_crs("epsg:3857", "epsg:4326", always_xy=True)


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def project_latlon_df(df: pd.DataFrame) -> pd.DataFrame:
    xs, ys = transformer.transform(df["lon"].values, df["lat"].values)
    df = df.copy()
    df["x"] = xs
    df["y"] = ys
    return df


def build_distance_matrix_haversine(latlon_list: List[Tuple[float, float]], scale: float = SCALE_EUCLIDEAN,
                                    power: float = DISTANCE_PENALTY_POWER) -> List[List[int]]:
    n = len(latlon_list)
    mat = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                mat[i][j] = 0
            else:
                d = haversine_m(latlon_list[i][0], latlon_list[i][1], latlon_list[j][0], latlon_list[j][1])
                val = (d * scale) ** power
                mat[i][j] = int(round(val))
    return mat



def solve_cvrp(distance_matrix: List[List[int]], demands: List[int], vehicle_capacity: int,
               time_limit_seconds: int = GLS_TIME_LIMIT_SEC):
    n = len(distance_matrix)
    total_demand = int(sum(demands))
    num_vehicles = max(1, ceil(total_demand / vehicle_capacity))

    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_index, to_index):
        f = manager.IndexToNode(from_index)
        t = manager.IndexToNode(to_index)
        return int(distance_matrix[f][t])

    transit_index = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_index)

    def demand_cb(from_index):
        f = manager.IndexToNode(from_index)
        return int(demands[f])

    demand_index = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(demand_index, 0, [vehicle_capacity] * num_vehicles, True, "Capacity")
    routing.AddDimension(transit_index, 0, 10 ** 9, True, "Distance")

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_parameters.time_limit.seconds = time_limit_seconds
    search_parameters.log_search = False

    solution = routing.SolveWithParameters(search_parameters)
    routes = []
    if solution:
        for v in range(num_vehicles):
            index = routing.Start(v)
            route_nodes = []
            load = 0
            dist_cost = 0
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                if node != 0:
                    route_nodes.append(node)
                    load += int(demands[node])
                prev = index
                index = solution.Value(routing.NextVar(index))
                dist_cost += routing.GetArcCostForVehicle(prev, index, v)
            if len(route_nodes) > 0:
                routes.append({"vehicle": v, "stops": route_nodes, "load": load, "distance_cost": dist_cost})
    return routes



def generate_synthetic_bins(n_points: int = 300, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    zone1 = np.random.normal(loc=[19.10, 72.85], scale=[0.01, 0.01], size=(n_points // 3, 2))
    zone2 = np.random.normal(loc=[19.20, 72.90], scale=[0.015, 0.015], size=(n_points // 3, 2))
    zone3 = np.random.normal(loc=[19.15, 72.80], scale=[0.012, 0.012], size=(n_points // 3, 2))
    coords = np.vstack([zone1, zone2, zone3])
    df = pd.DataFrame(coords, columns=["lat", "lon"])
    df["demand_kg"] = np.random.randint(10, 80, size=len(df))
    df["id"] = [f"bin_{i}" for i in range(len(df))]
    return df



def compute_cluster_compactness(bins_df: pd.DataFrame, areas: List[int]) -> dict:
    compact = {}
    for a in areas:
        subset = bins_df[bins_df["area_label"] == a]
        pts = list(zip(subset["lat"].values, subset["lon"].values))
        if len(pts) < 2:
            compact[a] = None
            continue
        s = 0.0
        cnt = 0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                s += haversine_m(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
                cnt += 1
        compact[a] = float(s / cnt) if cnt else None
    return compact


def compute_intercluster_separation(bins_df: pd.DataFrame, areas: List[int]) -> float:
    centroids = []
    for a in areas:
        subset = bins_df[bins_df["area_label"] == a]
        centroids.append((float(subset["lat"].mean()), float(subset["lon"].mean())))
    if len(centroids) < 2:
        return 0.0
    s = 0.0
    cnt = 0
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            s += haversine_m(centroids[i][0], centroids[i][1], centroids[j][0], centroids[j][1])
            cnt += 1
    return float(s / cnt) if cnt else 0.0


def compute_route_metrics(routes_output: List[dict], bins_df: pd.DataFrame) -> dict:
    loads = [r["load_kg"] for r in routes_output]
    dists = [r["distance_m"] for r in routes_output]
    if not loads:
        return {}
    mean_load = float(np.mean(loads))
    std_load = float(np.std(loads))
    load_var = std_load / mean_load if mean_load else None
    utilization = float(np.mean([min(1.0, l / VEHICLE_CAPACITY) for l in loads]))
    overloads = [l for l in loads if l > VEHICLE_CAPACITY]
    overload_penalty = float(sum([l - VEHICLE_CAPACITY for l in overloads])) if overloads else 0.0
    route_len_var = float(np.var(dists))
    total_distance_km = float(sum(dists) / 1000.0)
    return {
        "mean_load": mean_load,
        "std_load": std_load,
        "load_variance_ratio": load_var,
        "vehicle_utilization": utilization,
        "overload_penalty_kg": overload_penalty,
        "route_length_variance_m2": route_len_var,
        "total_distance_km": total_distance_km,
        "n_routes": len(loads)
    }


def compute_global_efficiency(cluster_compactness: dict, inter_sep: float, route_metrics: dict) -> dict:
    scores = {}
    compact_vals = [v for v in cluster_compactness.values() if v is not None]
    if compact_vals:
        mean_compact = float(np.mean(compact_vals))
        comp_score = max(0.0, 100.0 * (1 - mean_compact / 5000.0))
    else:
        comp_score = 50.0
    scores["cluster_compactness_score"] = round(comp_score, 2)

    sep_score = min(100.0, 100.0 * inter_sep / 10000.0)
    scores["intercluster_separation_score"] = round(sep_score, 2)

    util = route_metrics.get("vehicle_utilization", 0.0)
    scores["vehicle_utilization_score"] = round(util * 100.0, 2)

    op = route_metrics.get("overload_penalty_kg", 0.0)
    op_score = max(0.0, 100.0 * (1 - op / 1000.0))
    scores["overload_penalty_score"] = round(op_score, 2)

    rlv = route_metrics.get("route_length_variance_m2", 0.0)
    rlv_score = max(0.0, 100.0 * (1 - rlv / 1e7))
    scores["route_length_variance_score"] = round(rlv_score, 2)

    mean_load = route_metrics.get("mean_load", 0.0)
    cvrp_eff = ((mean_load / VEHICLE_CAPACITY) + util) / 2.0 if VEHICLE_CAPACITY else util
    scores["cvrp_efficiency_score"] = round(min(1.0, cvrp_eff) * 100.0, 2)

    weights = {
        "cluster_compactness_score": 0.15,
        "intercluster_separation_score": 0.10,
        "vehicle_utilization_score": 0.25,
        "overload_penalty_score": 0.20,
        "route_length_variance_score": 0.10,
        "cvrp_efficiency_score": 0.20,
    }
    total = 0.0
    for k, w in weights.items():
        total += scores.get(k, 50.0) * w
    global_eff = total
    scores["global_efficiency_percent"] = round(global_eff, 2)
    return scores


def main():
    print("Starting enhanced waste routing pipeline (OSRM-free)\n")

    if os.path.exists(STOPS_CSV):
        bins_df = pd.read_csv(STOPS_CSV)
        print(f"Loaded existing stops from {STOPS_CSV}")
    else:
        bins_df = generate_synthetic_bins(300, seed=42)
        print("Synthetic dataset created")

    if "id" not in bins_df.columns:
        bins_df["id"] = [f"bin_{i}" for i in range(len(bins_df))]
    if "demand_kg" not in bins_df.columns:
        bins_df["demand_kg"] = np.random.randint(10, 80, size=len(bins_df))

    bins_df = project_latlon_df(bins_df)

    coords = bins_df[["x", "y"]].values
    clusterer = hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE, min_samples=HDBSCAN_MIN_SAMPLES)
    labels = clusterer.fit_predict(coords)
    bins_df["area_label"] = labels

    cluster_validity = {}
    valid_labels = [l for l in np.unique(labels) if l != -1]
    if len(valid_labels) > 1:
        try:
            sil = silhouette_score(bins_df[bins_df["area_label"] != -1][["x", "y"]].values,
                                   bins_df[bins_df["area_label"] != -1]["area_label"].values)
            cluster_validity["silhouette_score"] = float(sil)
        except Exception:
            cluster_validity["silhouette_score"] = None
    else:
        cluster_validity["silhouette_score"] = None

    areas = [a for a in np.unique(labels) if a != -1]
    print("Areas found:", areas)

    depot_lat = float(bins_df["lat"].mean())
    depot_lon = float(bins_df["lon"].mean())

    routes_output = []
    summary_rows = []

    for area in areas:
        print(f"\n=== Solving VRP for Area {area} ===")
        area_df = bins_df[bins_df["area_label"] == area].copy().reset_index()
        n = len(area_df)
        total_demand = int(area_df["demand_kg"].sum())
        print(f"Area {area}: points={n} total_demand={total_demand}")

        latlon_list = [(depot_lat, depot_lon)] + [(float(r.lat), float(r.lon)) for r in area_df.itertuples(index=False)]
        distance_matrix = build_distance_matrix_haversine(latlon_list, scale=SCALE_EUCLIDEAN,
                                                          power=DISTANCE_PENALTY_POWER)
        demands = [0] + list(area_df["demand_kg"].astype(int).values)
        routes = solve_cvrp(distance_matrix, demands, VEHICLE_CAPACITY, time_limit_seconds=GLS_TIME_LIMIT_SEC)

        area_indices = list(area_df["index"].values)
        total_area_distance = 0
        loads = []
        for r in routes:
            stops_local = r["stops"]
            stops_global = [int(area_indices[node - 1]) for node in stops_local]
            routes_output.append({
                "area": int(area),
                "vehicle": int(r["vehicle"]),
                "stops": stops_global,
                "n_stops": len(stops_global),
                "load_kg": int(r["load"]),
                "distance_m": int(r["distance_cost"]),
            })
            total_area_distance += int(r["distance_cost"])
            loads.append(int(r["load"]))

        if loads:
            summary_rows.append({
                "area": int(area),
                "n_points": int(n),
                "n_vehicles": int(len(loads)),
                "total_demand": int(total_demand),
                "total_distance_km": round(total_area_distance / 1000.0, 3),
                "mean_load": float(np.mean(loads)),
                "std_load": float(np.std(loads)),
                "max_load": int(np.max(loads)),
                "min_load": int(np.min(loads)),
                "dm_source": "haversine_scaled",
            })

    if routes_output:
        rows = []
        for i, r in enumerate(routes_output):
            stop_ids = [bins_df.at[s, "id"] for s in r["stops"]]
            rows.append({
                "route_id": i,
                "area": r["area"],
                "vehicle": r["vehicle"],
                "stop_ids": "|".join(stop_ids),
                "n_stops": r["n_stops"],
                "load_kg": r["load_kg"],
                "distance_m": r["distance_m"],
            })
        pd.DataFrame(rows).to_csv(ROUTES_CSV, index=False)
        print("Saved routes ->", ROUTES_CSV)

    bins_df[["id", "lat", "lon", "demand_kg", "area_label"]].to_csv(STOPS_CSV, index=False)
    print("Saved stops ->", STOPS_CSV)

    summary_df = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame()
    overall_total_distance_km = float(round(summary_df["total_distance_km"].sum(), 3)) if not summary_df.empty else 0.0
    overall_total_vehicles = int(summary_df["n_vehicles"].sum()) if not summary_df.empty else 0

    cluster_compactness = compute_cluster_compactness(bins_df, areas)
    inter_sep = compute_intercluster_separation(bins_df, areas)

    route_records = [{
        "area": r["area"],
        "vehicle": r["vehicle"],
        "stops": r["stops"],
        "load_kg": r["load_kg"],
        "distance_m": r["distance_m"]
    } for r in routes_output]

    route_metrics = compute_route_metrics(route_records, bins_df)
    scores = compute_global_efficiency(cluster_compactness, inter_sep, route_metrics)

    report = {
        "overall": {
            "total_areas": int(summary_df.shape[0]) if not summary_df.empty else 0,
            "total_points": int(bins_df.shape[0]),
            "total_vehicles": int(overall_total_vehicles),
            "total_distance_km": overall_total_distance_km,
        },
        "per_area": summary_df.to_dict(orient="records"),
        "route_metrics": route_metrics,
        "cluster_compactness_m": cluster_compactness,
        "intercluster_separation_m": inter_sep,
        "scores": scores,
        "cluster_validity": cluster_validity,
        "generated_at": time.asctime(),
    }

    with open(METRICS_JSON, "w") as fh:
        json.dump(to_json_safe(report), fh, indent=2)
    summary_df.to_csv(METRICS_CSV, index=False)
    print("Saved metrics ->", METRICS_JSON, METRICS_CSV)

    print("\n=== Accuracy & Efficiency Summary (live) ===")
    print(f"Cluster silhouette score: {cluster_validity.get('silhouette_score')}")
    print(f"Cluster compactness (mean intra-cluster m): {np.mean([v for v in cluster_compactness.values() if v is not None]):.2f}")
    print(f"Inter-cluster separation (mean centroid m): {inter_sep:.2f}")
    print(f"CVRP mean load (kg): {route_metrics.get('mean_load')}")
    print(f"Vehicle utilization (avg fraction of capacity): {route_metrics.get('vehicle_utilization'):.3f}")
    print(f"Overload penalty (kg): {route_metrics.get('overload_penalty_kg')}")
    print(f"Route length variance (m^2): {route_metrics.get('route_length_variance_m2')}")
    print(f"Global efficiency score (%): {scores.get('global_efficiency_percent')}\n")

    try:
        if not summary_df.empty:
            plt.figure(figsize=(8, 4))
            plt.bar(summary_df["area"].astype(str), summary_df["total_distance_km"])
            plt.title("Total distance per area (km)")
            plt.xlabel("Area")
            plt.ylabel("Distance (km)")
            plt.tight_layout()
            plt.savefig("distance_per_area.png")

            plt.figure(figsize=(8, 4))
            plt.bar(summary_df["area"].astype(str), summary_df["load_variance_ratio"])
            plt.title("Load variance ratio (std/mean) per area")
            plt.xlabel("Area")
            plt.ylabel("std/mean")
            plt.tight_layout()
            plt.savefig("load_variance_per_area.png")
            print("Saved plots: distance_per_area.png, load_variance_per_area.png")
    except Exception:
        print("Plot saving failed; continue")

    try:
        mcenter = [float(bins_df["lat"].mean()), float(bins_df["lon"].mean())]
        m = folium.Map(location=mcenter, zoom_start=12)
        MarkerCluster().add_to(m)

        depot_xy = inv_transformer.transform(bins_df["x"].mean(), bins_df["y"].mean())
        folium.Marker(location=[depot_xy[1], depot_xy[0]], popup="Depot (centroid)", icon=folium.Icon(color="green")).add_to(m)

        palette = list(plt.cm.tab20.colors)
        for i, r in enumerate(routes_output):
            stops = r["stops"]
            if not stops:
                continue
            line = [depot_xy[::-1]]
            for stop_idx in stops:
                line.append((float(bins_df.at[stop_idx, "lat"]), float(bins_df.at[stop_idx, "lon"])))
            line.append(depot_xy[::-1])
            color = '#%02x%02x%02x' % tuple(int(c * 255) for c in palette[i % len(palette)][:3])
            folium.PolyLine(locations=line, color=color, weight=3, opacity=0.8,
                            tooltip=f'Area {r["area"]} | Vehicle {r["vehicle"]} | Load {r["load_kg"]}kg | Dist {r["distance_m"]}m').add_to(m)

        for idx, row in bins_df.iterrows():
            folium.CircleMarker(location=[row["lat"], row["lon"]], radius=3,
                                popup=f'ID: {row["id"]}<br>Demand: {row["demand_kg"]} kg<br>Area: {row["area_label"]}',
                                fill=True).add_to(m)

        m.save(MAP_HTML)
        print("Saved interactive map ->", MAP_HTML)
    except Exception as e:
        print("Map generation failed:", e)

    print("\nDone.")


if __name__ == '__main__':
    main()
