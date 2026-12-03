"""PySpark pipeline for NYC Yellow Taxi demand analysis (January 2025)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path


START = "2025-01-01 00:00:00"
END = "2025-02-01 00:00:00"


def write_small_csv(frame, path: Path) -> None:
    """Write compact aggregate results on the driver, avoiding Hadoop local FS permissions on Windows."""
    rows = frame.toLocalIterator()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=frame.columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.asDict(recursive=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Monthly TLC Parquet file")
    parser.add_argument("--zones", help="Optional TLC taxi_zone_lookup.csv for readable zone names")
    parser.add_argument("--output", required=True, help="Directory for analysis outputs")
    parser.add_argument("--master", default="local[*]", help="Spark master; defaults to local mode")
    parser.add_argument(
        "--shuffle-partitions", type=int, default=8,
        help="Spark SQL shuffle partitions; tuned for the one-month local run",
    )
    parser.add_argument(
        "--check-exact-duplicates", action="store_true",
        help="Run the slower full-row duplicate scan; off by default",
    )
    args = parser.parse_args()

    # Windows computer names can contain characters that Spark's RPC URL parser
    # rejects. The project runs in local mode, so bind the driver to loopback.
    if args.master.startswith("local"):
        os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"
        os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.master.startswith("local"):
        spark_temp = output / ".spark_tmp"
        spark_temp.mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = str(spark_temp)
        os.environ["TMP"] = str(spark_temp)
        tempfile.tempdir = str(spark_temp)

    # Import Spark after local temp paths are set so its Java gateway uses a
    # directory the current user can read and write.
    from pyspark import StorageLevel
    from pyspark.sql import SparkSession, functions as F

    builder = (
        SparkSession.builder.appName("NYC Yellow Taxi Demand - January 2025")
        .master(args.master)
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
    )
    if args.master.startswith("local"):
        builder = (
            builder.config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    started = time.perf_counter()
    raw = spark.read.parquet(args.input)
    trips = raw.select(
        "tpep_pickup_datetime", "PULocationID", "trip_distance", "passenger_count"
    )

    # Profile only fields used in the demand analysis. TLC files can include
    # records just outside their named month, so the period is filtered explicitly.
    quality = trips.agg(
        F.count(F.lit(1)).alias("input_rows"),
        F.sum(F.when(F.col("tpep_pickup_datetime").isNull(), 1).otherwise(0)).alias(
            "null_pickup_time"
        ),
        F.sum(F.when(F.col("PULocationID").isNull(), 1).otherwise(0)).alias(
            "null_pickup_zone"
        ),
        F.sum(
            F.when(
                (F.col("PULocationID") < 1) | (F.col("PULocationID") > 265), 1
            ).otherwise(0)
        ).alias("pickup_zone_out_of_range"),
        F.sum(
            F.when(
                (F.col("tpep_pickup_datetime") < F.to_timestamp(F.lit(START)))
                | (F.col("tpep_pickup_datetime") >= F.to_timestamp(F.lit(END))),
                1,
            ).otherwise(0)
        ).alias("pickup_time_outside_month"),
    ).first().asDict()

    filter_condition = (
        F.col("tpep_pickup_datetime").isNotNull()
        & F.col("PULocationID").between(1, 265)
        & (F.col("tpep_pickup_datetime") >= F.to_timestamp(F.lit(START)))
        & (F.col("tpep_pickup_datetime") < F.to_timestamp(F.lit(END)))
    )
    exact_duplicate_rows = None
    if args.check_exact_duplicates:
        clean_raw = raw.filter(filter_condition)
        filtered_rows = clean_raw.count()
        deduplicated = clean_raw.dropDuplicates()
        clean = deduplicated.select(
            "tpep_pickup_datetime", "PULocationID", "trip_distance", "passenger_count"
        )
    else:
        clean = trips.filter(filter_condition)
    clean = clean.withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
    clean = clean.withColumn("weekday", F.date_format("tpep_pickup_datetime", "EEEE"))
    clean = clean.withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
    clean = clean.persist(StorageLevel.MEMORY_ONLY)
    kept_rows = clean.count()
    if args.check_exact_duplicates:
        exact_duplicate_rows = filtered_rows - kept_rows

    by_hour = clean.groupBy("pickup_hour").agg(F.count("*").alias("trip_count"))
    by_zone = clean.groupBy("PULocationID").agg(F.count("*").alias("trip_count"))
    if args.zones and Path(args.zones).is_file():
        zones = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(args.zones)
            .select(F.col("LocationID").alias("PULocationID"), "Borough", "Zone")
        )
        by_zone = by_zone.join(zones, "PULocationID", "left")
    by_zone = by_zone.orderBy(F.desc("trip_count"))
    by_hour_zone = clean.groupBy("pickup_hour", "PULocationID").agg(
        F.count("*").alias("trip_count")
    )
    by_day = clean.groupBy("pickup_date", "weekday").agg(
        F.count("*").alias("trip_count")
    )
    by_weekday = by_day.groupBy("weekday").agg(
        F.sum("trip_count").alias("total_trips"),
        F.count("pickup_date").alias("days_in_month"),
        F.round(F.avg("trip_count"), 1).alias("avg_trips_per_day"),
    ).orderBy(F.desc("avg_trips_per_day"))

    # These grouped outputs are small (at most 24×265 rows). Collect them via
    # an iterator and write locally: Hadoop's WinUtils helper is not needed.
    # The reading, cleaning, and all aggregations are still executed by Spark.
    # Materialize outputs before stopping the timer so the reported duration
    # includes the read, filter, aggregation, and output writes.
    for name, frame in (
        ("demand_by_hour", by_hour.orderBy("pickup_hour")),
        ("demand_by_zone", by_zone),
        ("demand_by_hour_zone", by_hour_zone.orderBy("pickup_hour", "PULocationID")),
        ("demand_by_weekday", by_weekday),
        ("demand_by_day", by_day.orderBy("pickup_date")),
    ):
        write_small_csv(frame, output / f"{name}.csv")

    elapsed_seconds = time.perf_counter() - started
    quality["analysis_rows"] = kept_rows
    quality["excluded_rows"] = quality["input_rows"] - kept_rows
    quality["exact_duplicate_rows_removed"] = exact_duplicate_rows
    quality["exact_duplicate_check_ran"] = args.check_exact_duplicates
    quality["input_file_bytes"] = Path(args.input).stat().st_size
    quality["shuffle_partitions"] = args.shuffle_partitions
    quality["processing_seconds"] = round(elapsed_seconds, 3)
    quality["input_rows_per_second"] = round(quality["input_rows"] / elapsed_seconds, 1)
    (output / "run_summary.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    clean.unpersist()
    spark.stop()
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
