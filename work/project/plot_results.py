"""Create report figures from the PySpark summary CSVs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Folder containing PySpark output CSVs")
    parser.add_argument("--benchmarks", required=True, help="Folder containing local-thread run summaries")
    parser.add_argument("--output", required=True, help="Folder for PNG charts")
    args = parser.parse_args()
    results = Path(args.results)
    benchmarks = Path(args.benchmarks)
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
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
    })
    blue = "#2563EB"
    dark = "#0F172A"
    grid = "#E2E8F0"

    hourly = read_csv(results / "demand_by_hour.csv")
    hour = [int(row["pickup_hour"]) for row in hourly]
    count = [int(row["trip_count"]) for row in hourly]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    peak = max(range(len(count)), key=count.__getitem__)
    colors = ["#F59E0B" if i == peak else blue for i in range(len(count))]
    ax.bar(hour, count, color=colors, width=0.78)
    ax.set(title="NYC Yellow Taxi Pickups by Hour", xlabel="Pickup hour (New York local time)", ylabel="Trips")
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, max(count) * 1.18)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(hour[peak], count[peak] + max(count) * 0.025, f"Peak {hour[peak]:02d}:00", ha="center",
            color=dark, fontweight="bold")
    fig.savefig(output / "hourly_demand.png", dpi=180)
    plt.close(fig)

    weekday_rows = read_csv(results / "demand_by_weekday.csv")
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_map = {row["weekday"]: float(row["avg_trips_per_day"]) for row in weekday_rows}
    weekday_vals = [weekday_map[name] for name in weekday_order]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    bars = ax.barh(weekday_order, weekday_vals, color=["#94A3B8" if d in ("Monday", "Sunday") else blue for d in weekday_order])
    ax.invert_yaxis()
    ax.set(title="Average Pickups per Day by Weekday", xlabel="Average trips per day", ylabel="")
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(weekday_vals) * 1.18)
    for bar, val in zip(bars, weekday_vals):
        ax.text(val + max(weekday_vals) * 0.012, bar.get_y() + bar.get_height()/2, f"{val:,.0f}", va="center", color=dark)
    fig.savefig(output / "weekday_average.png", dpi=180)
    plt.close(fig)

    zones = read_csv(results / "demand_by_zone.csv")[:10]
    zones.reverse()
    labels = [f"{row['Zone']} ({row['Borough']})" for row in zones]
    values = [int(row["trip_count"]) for row in zones]
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    bars = ax.barh(labels, values, color=blue)
    ax.set(title="Top 10 Pickup Zones", xlabel="Trips", ylabel="")
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(values) * 1.20)
    for bar, val in zip(bars, values):
        ax.text(val + max(values) * 0.012, bar.get_y() + bar.get_height()/2, f"{val:,}", va="center", color=dark)
    fig.savefig(output / "top_pickup_zones.png", dpi=180)
    plt.close(fig)

    local1 = json.loads((benchmarks / "local_1_thread.json").read_text(encoding="utf-8"))
    local2 = json.loads((benchmarks / "local_2_threads.json").read_text(encoding="utf-8"))
    labels = ["local[1]", "local[2]"]
    seconds = [local1["processing_seconds"], local2["processing_seconds"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    bars = ax.bar(labels, seconds, color=["#94A3B8", blue], width=0.55)
    ax.set(title="PySpark Processing Time: Local Threads", ylabel="Seconds (lower is faster)")
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(seconds) * 1.22)
    for bar, val in zip(bars, seconds):
        ax.text(bar.get_x()+bar.get_width()/2, val + max(seconds)*0.025, f"{val:.1f}s", ha="center", fontweight="bold", color=dark)
    fig.savefig(output / "local_thread_runtime.png", dpi=180)
    plt.close(fig)

    print(f"Wrote 4 charts to {output}")


if __name__ == "__main__":
    main()
