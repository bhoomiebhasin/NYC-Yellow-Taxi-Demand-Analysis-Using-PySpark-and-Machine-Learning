"""Two PySpark ML demand analyses for NYC Yellow Taxi (January 2025).

1. Forecast citywide pickups for every hour using RandomForestRegressor.
2. Classify high-demand pickup-zone/hour combinations using
   RandomForestClassifier.

Both evaluations use a chronological holdout: January 25-31. The first seven
days are omitted from model fitting because a complete 168-hour lag is needed.
The final output also includes a February 1 one-day forecast.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path


START_DATE = date(2025, 1, 1)
TEST_START = date(2025, 1, 25)
FORECAST_DATE = date(2025, 2, 1)


def write_small_csv(frame, path: Path) -> None:
    """Stream a compact Spark result to a local CSV without collecting all rows."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=frame.columns)
        writer.writeheader()
        for row in frame.toLocalIterator():
            writer.writerow(row.asDict(recursive=True))


def add_time_features(frame, F):
    """Add weekday and cyclical hour features used by both models."""
    return (
        frame.withColumn("weekday", F.date_format("pickup_date", "EEEE"))
        .withColumn(
            "hour_sin",
            F.sin(F.col("pickup_hour") * F.lit(2.0 * math.pi / 24.0)),
        )
        .withColumn(
            "hour_cos",
            F.cos(F.col("pickup_hour") * F.lit(2.0 * math.pi / 24.0)),
        )
    )


def add_lags(frame, F, Window, partition_columns):
    """Add same-period previous-day and previous-week trip counts."""
    if partition_columns:
        window = Window.partitionBy(*partition_columns).orderBy(
            "pickup_date", "pickup_hour"
        )
    else:
        window = Window.orderBy("pickup_date", "pickup_hour")
    return (
        frame.withColumn("lag_24", F.lag("trip_count", 24).over(window))
        .withColumn("lag_168", F.lag("trip_count", 168).over(window))
    )


def make_features_pipeline(Pipeline, StringIndexer, OneHotEncoder, VectorAssembler,
                           RandomForestRegressor, label_col, categorical_cols,
                           numeric_cols, model_kind):
    """Build feature encoding and an MLlib random-forest estimator."""
    stages = []
    indexed_cols = []
    encoded_cols = []
    for col_name in categorical_cols:
        indexed = f"{col_name}_index"
        encoded = f"{col_name}_vec"
        stages.append(
            StringIndexer(
                inputCol=col_name, outputCol=indexed, handleInvalid="keep"
            )
        )
        stages.append(
            OneHotEncoder(
                inputCol=indexed, outputCol=encoded, handleInvalid="keep"
            )
        )
        indexed_cols.append(indexed)
        encoded_cols.append(encoded)

    stages.append(
        VectorAssembler(
            inputCols=numeric_cols + encoded_cols,
            outputCol="features",
            handleInvalid="keep",
        )
    )
    if model_kind == "regression":
        estimator = RandomForestRegressor(
            labelCol=label_col,
            featuresCol="features",
            predictionCol="prediction",
            numTrees=60,
            maxDepth=8,
            seed=42,
        )
    else:
        from pyspark.ml.classification import RandomForestClassifier

        estimator = RandomForestClassifier(
            labelCol=label_col,
            featuresCol="features",
            predictionCol="prediction",
            rawPredictionCol="rawPrediction",
            probabilityCol="probability",
            numTrees=60,
            maxDepth=10,
            seed=42,
        )
    stages.append(estimator)
    return Pipeline(stages=stages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Monthly TLC Parquet file")
    parser.add_argument("--zones", help="Optional TLC taxi_zone_lookup.csv")
    parser.add_argument("--output", required=True, help="Directory for ML outputs")
    parser.add_argument("--master", default="local[2]", help="Spark master")
    parser.add_argument("--shuffle-partitions", type=int, default=8)
    args = parser.parse_args()

    if args.master.startswith("local"):
        os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"
        os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.master.startswith("local"):
        # Keep Spark's scratch files on local storage; a mounted Drive can be slow.
        if os.name == "nt":
            spark_temp = output / ".spark_tmp_ml"
        else:
            spark_temp = Path(tempfile.gettempdir()) / "nyc_taxi_spark_tmp_ml"
        spark_temp.mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = str(spark_temp)
        os.environ["TMP"] = str(spark_temp)
        tempfile.tempdir = str(spark_temp)

    from pyspark.sql import SparkSession, functions as F, types as T, Window
    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import (
        BinaryClassificationEvaluator,
        MulticlassClassificationEvaluator,
        RegressionEvaluator,
    )
    from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
    from pyspark.ml.functions import vector_to_array
    from pyspark.ml.regression import RandomForestRegressor

    builder = (
        SparkSession.builder.appName("NYC Taxi ML Demand Forecasts")
        .master(args.master)
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
    )
    if args.master.startswith("local"):
        builder = builder.config("spark.driver.host", "127.0.0.1").config(
            "spark.driver.bindAddress", "127.0.0.1"
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    raw = spark.read.parquet(args.input)
    trips = raw.select("tpep_pickup_datetime", "PULocationID")
    clean = trips.filter(
        F.col("tpep_pickup_datetime").isNotNull()
        & F.col("PULocationID").between(1, 265)
        & (F.col("tpep_pickup_datetime") >= F.to_timestamp(F.lit("2025-01-01 00:00:00")))
        & (F.col("tpep_pickup_datetime") < F.to_timestamp(F.lit("2025-02-01 00:00:00")))
    ).withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
    clean = clean.withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))

    # Generate a complete hourly calendar, including any hours with zero trips.
    calendar_dates = [
        (START_DATE + timedelta(days=offset),)
        for offset in range((FORECAST_DATE - START_DATE).days + 1)
    ]
    dates = spark.createDataFrame(
        calendar_dates,
        T.StructType([T.StructField("pickup_date", T.DateType(), False)]),
    )
    hours = spark.range(24).select(F.col("id").cast("int").alias("pickup_hour"))
    first_forecast_date = F.lit(FORECAST_DATE.isoformat()).cast("date")

    city_counts = clean.groupBy("pickup_date", "pickup_hour").agg(
        F.count(F.lit(1)).cast("double").alias("trip_count")
    )
    city_panel = dates.crossJoin(hours).join(
        city_counts, ["pickup_date", "pickup_hour"], "left"
    )
    city_panel = city_panel.withColumn(
        "trip_count",
        F.when(
            F.col("pickup_date") < first_forecast_date,
            F.coalesce(F.col("trip_count"), F.lit(0.0)),
        ).otherwise(F.lit(None).cast("double")),
    )
    city_panel = add_time_features(city_panel, F)
    city_panel = add_lags(city_panel, F, Window, [])
    model_rows = city_panel.filter(
        F.col("lag_24").isNotNull() & F.col("lag_168").isNotNull()
    )
    city_train = model_rows.filter(F.col("pickup_date") < F.lit(TEST_START).cast("date"))
    city_test = model_rows.filter(
        (F.col("pickup_date") >= F.lit(TEST_START).cast("date"))
        & (F.col("pickup_date") < first_forecast_date)
    )
    city_future = model_rows.filter(F.col("pickup_date") == first_forecast_date)

    city_pipeline = make_features_pipeline(
        Pipeline, StringIndexer, OneHotEncoder, VectorAssembler,
        RandomForestRegressor, "trip_count", ["weekday"],
        ["pickup_hour", "hour_sin", "hour_cos", "lag_24", "lag_168"],
        "regression",
    )
    city_model = city_pipeline.fit(city_train)
    city_test_predictions = city_model.transform(city_test).select(
        "pickup_date", "pickup_hour", "trip_count", "lag_168", "prediction"
    )
    city_future_predictions = city_model.transform(city_future).select(
        "pickup_date", "pickup_hour", "lag_24", "lag_168", "prediction"
    )

    regression_metrics = {}
    for metric in ("mae", "rmse"):
        evaluator = RegressionEvaluator(
            labelCol="trip_count", predictionCol="prediction", metricName=metric
        )
        regression_metrics[f"random_forest_{metric}"] = evaluator.evaluate(
            city_test_predictions
        )
    baseline_predictions = city_test_predictions.withColumn(
        "prediction", F.col("lag_168").cast("double")
    )
    for metric in ("mae", "rmse"):
        evaluator = RegressionEvaluator(
            labelCol="trip_count", predictionCol="prediction", metricName=metric
        )
        regression_metrics[f"previous_week_baseline_{metric}"] = evaluator.evaluate(
            baseline_predictions
        )
    regression_metrics["test_hours"] = city_test_predictions.count()

    write_small_csv(
        city_test_predictions.orderBy("pickup_date", "pickup_hour"),
        output / "ml_citywide_hourly_test.csv",
    )
    write_small_csv(
        city_future_predictions.orderBy("pickup_date", "pickup_hour"),
        output / "ml_citywide_hourly_forecast_2025-02-01.csv",
    )

    # Create a complete zone-hour panel so that absent trips are genuine zeros.
    zone_ids = spark.range(1, 266).select(
        F.col("id").cast("int").alias("PULocationID")
    )
    zone_counts = clean.groupBy("pickup_date", "pickup_hour", "PULocationID").agg(
        F.count(F.lit(1)).cast("double").alias("trip_count")
    )
    zone_panel = dates.crossJoin(hours).crossJoin(zone_ids).join(
        zone_counts, ["pickup_date", "pickup_hour", "PULocationID"], "left"
    )
    zone_panel = zone_panel.withColumn(
        "trip_count",
        F.when(
            F.col("pickup_date") < first_forecast_date,
            F.coalesce(F.col("trip_count"), F.lit(0.0)),
        ).otherwise(F.lit(None).cast("double")),
    )
    zone_panel = add_time_features(zone_panel, F)
    zone_panel = add_lags(zone_panel, F, Window, ["PULocationID"])
    zone_rows = zone_panel.filter(
        F.col("lag_24").isNotNull() & F.col("lag_168").isNotNull()
    )
    zone_train = zone_rows.filter(F.col("pickup_date") < F.lit(TEST_START).cast("date"))
    zone_test = zone_rows.filter(
        (F.col("pickup_date") >= F.lit(TEST_START).cast("date"))
        & (F.col("pickup_date") < first_forecast_date)
    )
    zone_future = zone_rows.filter(F.col("pickup_date") == first_forecast_date)

    # Define high demand as the top decile of positive training zone-hour counts.
    # The threshold is derived from training data only, avoiding test leakage.
    positive_counts = zone_train.filter(F.col("trip_count") > 0)
    threshold_values = positive_counts.approxQuantile("trip_count", [0.90], 0.01)
    if not threshold_values:
        raise ValueError("No positive training zone-hour counts; cannot define high demand.")
    high_threshold = float(threshold_values[0])
    zone_train = zone_train.withColumn(
        "is_high_demand",
        (F.col("trip_count") >= F.lit(high_threshold)).cast("double"),
    )
    zone_test = zone_test.withColumn(
        "is_high_demand",
        (F.col("trip_count") >= F.lit(high_threshold)).cast("double"),
    )

    zone_pipeline = make_features_pipeline(
        Pipeline, StringIndexer, OneHotEncoder, VectorAssembler,
        RandomForestRegressor, "is_high_demand",
        ["weekday", "PULocationID"],
        ["pickup_hour", "hour_sin", "hour_cos", "lag_24", "lag_168"],
        "classification",
    )
    zone_model = zone_pipeline.fit(zone_train)
    zone_test_predictions = zone_model.transform(zone_test)
    zone_future_predictions = zone_model.transform(zone_future)

    classifier_f1 = MulticlassClassificationEvaluator(
        labelCol="is_high_demand", predictionCol="prediction", metricName="f1"
    )
    classifier_auc = BinaryClassificationEvaluator(
        labelCol="is_high_demand",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    classification_metrics = {
        "high_demand_threshold_trips_per_zone_hour": high_threshold,
        "random_forest_f1": classifier_f1.evaluate(zone_test_predictions),
        "random_forest_area_under_roc": classifier_auc.evaluate(zone_test_predictions),
        "test_zone_hours": zone_test_predictions.count(),
    }
    persistence_baseline = zone_test.withColumn(
        "prediction", (F.col("lag_168") >= F.lit(high_threshold)).cast("double")
    )
    classification_metrics["previous_week_baseline_f1"] = classifier_f1.evaluate(
        persistence_baseline
    )

    zone_lookup = None
    if args.zones and Path(args.zones).is_file():
        zone_lookup = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(args.zones)
            .select("LocationID", "Borough", "Zone")
            .withColumnRenamed("LocationID", "PULocationID")
        )

    zone_test_output = zone_test_predictions.select(
        "pickup_date", "pickup_hour", "PULocationID", "trip_count",
        "is_high_demand", "prediction", "probability",
    ).withColumn(
        "predicted_high_demand", (F.col("prediction") >= 0.5).cast("int")
    ).withColumn(
        "high_demand_probability", vector_to_array("probability")[1]
    )
    zone_future_output = zone_future_predictions.select(
        "pickup_date", "pickup_hour", "PULocationID", "prediction", "probability"
    ).withColumn(
        "predicted_high_demand", (F.col("prediction") >= 0.5).cast("int")
    ).withColumn(
        "high_demand_probability", vector_to_array("probability")[1]
    )
    if zone_lookup is not None:
        zone_test_output = zone_test_output.join(zone_lookup, "PULocationID", "left")
        zone_future_output = zone_future_output.join(zone_lookup, "PULocationID", "left")

    write_small_csv(
        zone_test_output.orderBy(F.desc("prediction"), "pickup_date", "pickup_hour"),
        output / "ml_zone_high_demand_test.csv",
    )
    write_small_csv(
        zone_future_output.orderBy(F.desc("prediction"), "pickup_hour"),
        output / "ml_zone_high_demand_forecast_2025-02-01.csv",
    )

    metrics = {
        "scope": "January 2025, chronological holdout January 25-31",
        "training_dates_after_lag_warmup": "January 8-24, 2025",
        "test_dates": "January 25-31, 2025",
        "forecast_date": "2025-02-01",
        "spark_master": args.master,
        "shuffle_partitions": args.shuffle_partitions,
        "citywide_hourly_regression": regression_metrics,
        "zone_hour_high_demand_classification": classification_metrics,
        "caveat": (
            "One month is a proof-of-concept training period. Results are not a "
            "validated long-term operational forecast."
        ),
    }
    (output / "ml_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
