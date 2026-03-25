# Waste Route Optimization Project

A machine learning project for optimizing waste collection routes using clustering and vehicle routing algorithms.

## Overview

This project implements an intelligent waste collection routing system that:
- Clusters waste collection points using HDBSCAN
- Optimizes routes using Google OR-Tools
- Visualizes routes on interactive maps
- Generates performance metrics

## Features

- **Clustering**: HDBSCAN for grouping waste collection points
- **Route Optimization**: Vehicle Routing Problem (VRP) solver
- **Visualization**: Interactive maps using Folium
- **Metrics**: Performance tracking and reporting

## Requirements

- Python 3.12+
- numpy
- pandas
- matplotlib
- pyproj
- hdbscan
- ortools
- folium
- scikit-learn

## Installation

1. Clone this repository
2. Create and activate virtual environment:
   ```bash
   python -m venv .venv312
   .venv312\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib pyproj hdbscan ortools folium scikit-learn
   ```

## Usage

Run the main script:
```bash
python waste_route_project_final_v2.py
```

## Output Files

- `improved_stops_routes.csv` - Optimized routes
- `improved_stops.csv` - Processed stop data
- `metrics_report.json` - Performance metrics
- `metrics_report.csv` - Metrics in CSV format
- `waste_routes_map.html` - Interactive route visualization

## Configuration

Key parameters can be adjusted in the main script:
- `VEHICLE_CAPACITY`: Maximum vehicle capacity (default: 800)
- `HDBSCAN_MIN_CLUSTER_SIZE`: Minimum cluster size (default: 15)
- `GLS_TIME_LIMIT_SEC`: Route optimization time limit (default: 25s)

## License

This project is open source and available under the MIT License.
