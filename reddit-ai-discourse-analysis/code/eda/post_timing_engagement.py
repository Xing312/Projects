#!/usr/bin/env python3
"""
Goal: Identify which posting times (hour of day, day of week, month) yield the
highest engagement for AI-related posts, measured by upvote score and num_comments.

"""

import argparse
import os
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    hour,
    dayofweek,
    date_format,
    avg,
    count,
    from_unixtime,
)


def build_spark(master_url):
    spark = (
        SparkSession.builder.appName("EDA_Post_Timing")
        .master(master_url)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.InstanceProfileCredentialsProvider",
        )
        .getOrCreate()
    )
    return spark


def parse_args():
    parser = argparse.ArgumentParser(description="Compute timing vs engagement and produce plots.")
    parser.add_argument("--master-url", required=True, help="Spark master URL, e.g., spark://10.0.1.100:7077")
    parser.add_argument("--input", required=True, help="Parquet path for filtered submissions (s3a://...)")
    parser.add_argument("--output-csv-dir", default="data/csv", help="Directory to write CSV outputs")
    parser.add_argument("--output-plot-dir", default="data/plots", help="Directory to write plot images")
    parser.add_argument("--start-date", default=None, help="Optional start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Optional end date (YYYY-MM-DD)")
    return parser.parse_args()


def main():
    args = parse_args()

    csv_dir = Path(args.output_csv_dir)
    plot_dir = Path(args.output_plot_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    spark = build_spark(args.master_url)

    try:
        df = spark.read.parquet(args.input)

        df = df.filter(col("score").isNotNull() & col("num_comments").isNotNull())

        ts = from_unixtime(col("created_utc"))

        df = df.withColumn("hour", hour(ts))
        df = df.withColumn("dayofweek", dayofweek(ts))
        df = df.withColumn("month", date_format(ts, "yyyy-MM"))

        if args.start_date:
            df = df.filter(date_format(ts, "yyyy-MM-dd") >= args.start_date)
        if args.end_date:
            df = df.filter(date_format(ts, "yyyy-MM-dd") <= args.end_date)

        hour_day = (
            df.groupBy("hour", "dayofweek")
            .agg(
                avg("score").alias("avg_score"),
                avg("num_comments").alias("avg_comments"),
                count("*").alias("post_count"),
            )
            .orderBy("dayofweek", "hour")
        )

        monthly = (
            df.groupBy("month")
            .agg(
                avg("score").alias("avg_score"),
                avg("num_comments").alias("avg_comments"),
                count("*").alias("post_count"),
            )
            .orderBy("month")
        )

        hour_day_pd = hour_day.toPandas()
        monthly_pd = monthly.toPandas()
        hour_day_csv = csv_dir / "eda_hour_day_engagement.csv"
        monthly_csv = csv_dir / "eda_monthly_engagement.csv"
        hour_day_pd.to_csv(hour_day_csv, index=False)
        monthly_pd.to_csv(monthly_csv, index=False)
        print(f"Wrote CSVs:\n  {hour_day_csv}\n  {monthly_csv}")

        try:
            import pandas as pd
            import seaborn as sns
            import matplotlib.pyplot as plt

            pivot = hour_day_pd.pivot_table(index="dayofweek", columns="hour", values="avg_score")
            plt.figure(figsize=(12, 6))
            sns.heatmap(pivot, cmap="coolwarm", annot=False)
            plt.title("Average Post Score by Hour and Day of Week (UTC)")
            plt.xlabel("Hour of Day (UTC)")
            plt.ylabel("Day of Week (1=Sun)")
            heatmap_path = plot_dir / "eda_post_timing_heatmap.png"
            plt.tight_layout()
            plt.savefig(heatmap_path, dpi=300)
            plt.close()

            pivot_counts = hour_day_pd.pivot_table(index="dayofweek", columns="hour", values="avg_comments", fill_value=0)
            plt.figure(figsize=(12, 6))
            sns.heatmap(pivot_counts, cmap="Blues", annot=False)
            plt.title("avg_comments by Hour and Day of Week (UTC)")
            plt.xlabel("Hour of Day (UTC)")
            plt.ylabel("Day of Week (1=Sun)")
            count_heatmap_path = plot_dir / "eda_post_avg_comments_heatmap.png"
            plt.tight_layout()
            plt.savefig(count_heatmap_path, dpi=300)
            plt.close()

            plt.figure(figsize=(11, 5))
            sns.lineplot(data=monthly_pd, x="month", y="avg_score", marker="o")
            plt.xticks(rotation=45, ha="right")
            plt.title("Monthly Average Post Score Trend")
            plt.xlabel("Month")
            plt.ylabel("Average Score")
            monthly_plot_path = plot_dir / "eda_post_timing_monthly.png"
            plt.tight_layout()
            plt.savefig(monthly_plot_path, dpi=300)
            plt.close()

            plt.figure(figsize=(11, 5))
            sns.lineplot(data=monthly_pd, x="month", y="avg_comments", marker="o")
            plt.xticks(rotation=45, ha="right")
            plt.title("Monthly avg_comments Count Trend")
            plt.xlabel("Month")
            plt.ylabel("avg_comments")
            monthly_count_plot_path = plot_dir / "eda_avg_comments_monthly.png"
            plt.tight_layout()
            plt.savefig(monthly_count_plot_path, dpi=300)
            plt.close()

            print(f"Wrote plots:\n  {heatmap_path}\n  {count_heatmap_path}\n  {monthly_plot_path}\n  {monthly_count_plot_path}")
        except Exception as e:
            print(f"Plotting skipped (missing libs or error): {e}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()


