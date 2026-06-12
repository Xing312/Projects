#!/usr/bin/env python3
"""
Reddit Exploratory Data Analysis (CLUSTER VERSION).

This script demonstrates how to:
1. Load filtered Reddit submissions from S3
2. Perform EDA analysis using PySpark
3. Generate summary tables and visualizations
4. Save output figures to s3 bucket

Author: yx390
"""
import os
import sys
import time
import logging
import matplotlib
matplotlib.use("Agg")  # For headless cluster
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, length, count
)

# Configure logging with basicConfig
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)

def _create_spark_session(
    master_url: str,
) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("Reddit_Data_Filter_Example")
        .master(master_url)
        .config("spark.executor.memory", "4g")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "6")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    logger.info("Spark session created successfully")
    return spark

def _read_filtered_data(spark: SparkSession, data_type: str, net_id: str):
    s3_path = f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet/{data_type}/"
    logger.info(f"Reading {data_type} data from {s3_path}")
    df = spark.read.parquet(s3_path)
    df = df.filter(col("score").isNotNull())
    print(f" Loaded {df.count():,} rows from {data_type}")
    return df

def _perform_eda(df, data_type: str, net_id: str, spark: SparkSession):
    print("\nPerforming EDA...")

    #  Feature engineering: text length
    df = df.withColumn("text_len", length(col("title")) + length(col("selftext")))

    #  Quantile thresholds
    q_high, q_low = df.approxQuantile("score", [0.9, 0.1], 0.01)
    df_high = df.filter(col("score") >= q_high)
    df_low = df.filter(col("score") <= q_low)

    total = df.count()
    high = df_high.count()
    low = df_low.count()

    summary_pd = pd.DataFrame({
        "Category": ["High-score posts", "Low-score posts"],
        "Score threshold": [round(q_high, 2), round(q_low, 2)],
        "Post count": [high, low],
        "Percent of total (%)": [round(100 * high / total, 2),
                                 round(100 * low / total, 2)]
    })
    print("\n Summary Table:\n", summary_pd, "\n")

    os.makedirs("output", exist_ok=True)
    local_csv_path = "output/score_summary.csv"
    summary_pd.to_csv(local_csv_path, index=False)

    summary_df = spark.createDataFrame(summary_pd)
    summary_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(
        f"s3a://{net_id}-dsan6000-datasets/output/score_summary/"
    )

    os.makedirs("img", exist_ok=True)

    #  Plot 1: Score distribution
    plt.figure(figsize=(8, 5))
    sample_scores = df.sample(fraction=0.01, seed=12).toPandas()["score"]
    sns.histplot(sample_scores, bins=70, log_scale=(True, False), alpha=0.7)
    plt.title("Distribution of Post Scores (Log Scale)")
    plt.xlabel("Score (log scale)")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("img/score_distribution_log.png", dpi=300)
    plt.close()

    # Plot 2: Text length histogram (sample)
    sample_df = df.sample(fraction=0.01, seed=12).toPandas()

    plt.figure(figsize=(8, 5))
    sns.kdeplot(
        data=sample_df[sample_df["score"] >= q_high],
        x="text_len",
        label="High-score",
        fill=True,
        alpha=0.4,
        color="green",
        log_scale=True
    )
    sns.kdeplot(
        data=sample_df[sample_df["score"] <= q_low],
        x="text_len",
        label="Low-score",
        fill=True,
        alpha=0.4,
        color="red",
        log_scale=True
    )
    plt.title("Text Length Distribution (High vs Low Score Posts)")
    plt.xlabel("Text Length (title + selftext)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("img/text_length_density.png", dpi=300)
    plt.close()

    #  Plot 3: URL-based engagement analysis
    df = df.withColumn("has_url", (col("url") != "") & col("url").isNotNull())
    df_url_stats = (
        df.groupBy("has_url")
          .agg({"score": "avg", "num_comments": "avg"})
          .withColumnRenamed("avg(score)", "avg_score")
          .withColumnRenamed("avg(num_comments)", "avg_comments")
          .toPandas()
    )

    plt.figure(figsize=(6, 5))
    sns.barplot(data=df_url_stats, x="has_url", y="avg_score")
    plt.title("Average Post Score by URL Presence")
    plt.xlabel("Has External URL")
    plt.ylabel("Average Score")
    plt.tight_layout()
    plt.savefig("img/avg_score_by_url.png", dpi=300)
    plt.close()

    df_url_stats.to_csv("output/url_engagement.csv", index=False)
    spark.createDataFrame(df_url_stats).coalesce(1).write.mode("overwrite").option("header", "true").csv(
        f"s3a://{net_id}-dsan6000-datasets/output/url_engagement/"
    )

    print(" EDA completed. Plots saved locally and CSVs uploaded to S3.")


def _comment_count_vs_score(spark: SparkSession, net_id: str):
    print("\nAnalyzing: comment count vs post score ...")

    comments_path = f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet/comments/"
    submissions_path = f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet/submissions/"

    comments = spark.read.parquet(comments_path).select("link_id")
    submissions = spark.read.parquet(submissions_path).select("id", "score")

    comment_counts = (
        comments.groupBy("link_id")
                .agg(count("*").alias("comment_count"))
                .withColumn("submission_id", col("link_id").substr(4, 20))
    )

    merged = (
        submissions.join(comment_counts, submissions.id == comment_counts.submission_id, "left")
                   .fillna({"comment_count": 0})
                   .select("id", "score", "comment_count")
    )

    corr = merged.stat.corr("comment_count", "score")
    print(f" Correlation(comment_count, score) = {corr:.4f}")

    os.makedirs("img", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    sample_pd = merged.sample(fraction=0.01, seed=12).toPandas()

    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=sample_pd, x="comment_count", y="score", alpha=0.5)
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Comment Count vs Post Score (log-log)")
    plt.xlabel("Comment Count (log scale)")
    plt.ylabel("Score (log scale)")
    plt.tight_layout()
    plt.savefig("img/comment_vs_score.png", dpi=300)
    plt.close()

    corr_pd = pd.DataFrame({"metric": ["corr(comment_count, score)"], "value": [corr]})
    corr_pd.to_csv("output/comment_vs_score_corr.csv", index=False)

    spark.createDataFrame(corr_pd).coalesce(1).write.mode("overwrite").option("header", "true").csv(
        f"s3a://{net_id}-dsan6000-datasets/output/comment_vs_score_corr/"
    )

    print("Done: comment count vs score (plot saved locally, corr CSV written to S3).")


def main():
    print("=" * 80)
    print("REDDIT EDA (CLUSTER MODE - SCORE, LENGTH, COMMENTS, URL)")
    print("=" * 80)

    if len(sys.argv) < 2:
        print("❌ Usage: python project_eda_cluster.py <NET_ID> [master_url]")
        return 1

    net_id = sys.argv[1]

    if len(sys.argv) > 2:
        master_url = sys.argv[2]
    else:
        master_private_ip = os.getenv("MASTER_PRIVATE_IP")
        if not master_private_ip:
            print("❌ Missing master URL or MASTER_PRIVATE_IP environment variable.")
            return 1
        master_url = f"spark://{master_private_ip}:7077"

    spark = _create_spark_session(master_url)

    try:
        start = time.time()
        df = _read_filtered_data(spark, "submissions", net_id)
        _perform_eda(df, "submissions", net_id, spark)
        _comment_count_vs_score(spark, net_id)
        print(f"\n✅ Total runtime: {time.time() - start:.1f}s")
        success = True
    except Exception as e:
        logger.exception("Error during EDA execution")
        print(f"❌ Error: {e}")
        success = False
    finally:
        spark.stop()
        logger.info("Spark session stopped")

    print("=" * 80)
    if success:
        print("✅ EDA COMPLETED SUCCESSFULLY!")
        print(f"Output CSVs uploaded to s3://{net_id}-dsan6000-datasets/output/")
    else:
        print("❌ EDA failed - check logs.")
    print("=" * 80)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
