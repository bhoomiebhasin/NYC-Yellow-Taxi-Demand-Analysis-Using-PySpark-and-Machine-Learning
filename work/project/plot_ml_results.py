"""Create charts for the PySpark ML demand outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Folder containing ML outputs")
    parser.add_argument("--output", required=True, help="Folder for PNG charts")
    args = parser.parse_args()
    results = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "text.color": "#0F172A",
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
    })
    blue = "#2563EB"
    orange = "#F59E0B"
    green = "#059669"
    grid = "#E2E8F0"

    test_rows = read_csv(results / "ml_citywide_hourly_test.csv")
    actual = [float(row["trip_count"]) for row in test_rows]
    predicted = [float(row["prediction"]) for row in test_rows]
    baseline = [float(row["lag_168"]) for row in test_rows]
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    ax.plot(actual, color="#0F172A", linewidth=1.5, label="Actual")
    ax.plot(predicted, color=blue, linewidth=1.4, label="Random Forest")
    ax.plot(baseline, color=orange, linewidth=1.2, alpha=0.9, label="Previous-week baseline")
    ax.set(
        title="Hourly Pickup Forecast Evaluation (January 25–31)",
        xlabel="Test hour (chronological order)",
        ylabel="Pickup trips",
    )
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(output / "ml_citywide_hourly_test.png", dpi=180)
    plt.close(fig)

    future_rows = read_csv(results / "ml_citywide_hourly_forecast_2025-02-01.csv")
    future_rows.sort(key=lambda row: int(row["pickup_hour"]))
    hours = [int(row["pickup_hour"]) for row in future_rows]
    forecast = [float(row["prediction"]) for row in future_rows]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.bar(hours, forecast, color=blue, width=0.78)
    ax.set(
        title="Predicted NYC Yellow Taxi Pickups by Hour (February 1, 2025)",
        xlabel="Pickup hour (New York local time)",
        ylabel="Predicted trips",
    )
    ax.set_xticks(range(0, 24, 2))
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(output / "ml_citywide_hourly_forecast.png", dpi=180)
    plt.close(fig)

    zone_rows = read_csv(results / "ml_zone_high_demand_forecast_2025-02-01.csv")
    zone_label = "Zone" if zone_rows and zone_rows[0].get("Zone") else "PULocationID"
    borough_present = bool(zone_rows and zone_rows[0].get("Borough"))
    grouped: dict[str, list[float]] = {}
    for row in zone_rows:
        key = row.get(zone_label, "")
        if borough_present:
            key = f"{key} ({row['Borough']})"
        grouped.setdefault(key, []).append(float(row["high_demand_probability"]))
    top_zones = sorted(
        ((name, sum(values) / len(values)) for name, values in grouped.items()),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    top_zones.reverse()
    labels = [item[0] for item in top_zones]
    probabilities = [item[1] for item in top_zones]
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    bars = ax.barh(labels, probabilities, color=green)
    ax.set(
        title="Zones with Highest Average Predicted High-Demand Probability (February 1)",
        xlabel="Average predicted probability",
        ylabel="Pickup zone",
        xlim=(0, 1),
    )
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, probabilities):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center")
    fig.savefig(output / "ml_zone_high_demand_forecast.png", dpi=180)
    plt.close(fig)

    print(f"Wrote 3 ML charts to {output}")


if __name__ == "__main__":
    main()
