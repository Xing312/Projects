#!/usr/bin/env python3
"""
Sentiment analysis over Reddit text using a lightweight lexicon approach (no external deps).
Pipeline:
- Read preprocessed data (from code/nlp/preprocess.py output)
- Compute sentiment score in [-1, 1] from simple positive/negative lexicons
- Aggregate by subreddit and date
- Save CSV and Parquet to project S3 nlp outputs
"""
from __future__ import annotations

import argparse
from typing import Literal

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, explode, lower, avg, to_date, from_unixtime, split, size, when
from pyspark.sql.types import IntegerType

from .utils_spark import (
    create_spark_session,
    path_project_nlp_base,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lexicon-based sentiment analysis on Reddit text.")
    p.add_argument("net_id", help="Your net-id, used to resolve S3 bucket paths")
    p.add_argument(
        "--master",
        dest="master",
        default=None,
        help="Spark master URL, e.g. spark://<master-ip>:7077 (default: from MASTER_PRIVATE_IP or local[*])",
    )
    p.add_argument(
        "--data-type",
        dest="data_type",
        choices=["comments", "submissions"],
        default="comments",
        help="Which dataset to process (default: comments)",
    )
    return p


POSITIVE = {
    "good", "great", "excellent", "amazing", "awesome", "positive", "love", "like", "nice",
    "happy", "fortunate", "correct", "super", "cool", "fantastic", "best", "win", "success",
}
NEGATIVE = {
    "bad", "terrible", "awful", "worst", "hate", "dislike", "negative", "angry",
    "sad", "wrong", "poor", "worse", "problem", "issue", "fail", "failure", "bug",
}


def read_preprocessed(spark: SparkSession, net_id: str, data_type: Literal["comments", "submissions"]) -> DataFrame:
    base = path_project_nlp_base(net_id)
    src = f"{base}preprocessed/{data_type}/"
    df = spark.read.parquet(src)
    # tokens_clean is produced by preprocess.py; created_utc exists in original schema
    return df


def compute_sentiment(df: DataFrame, data_type: str) -> DataFrame:
    # Use tokens_clean; fallback if missing
    tokens_col = "tokens_clean" if "tokens_clean" in df.columns else "tokens"
    df_tokens = df.withColumn("token", explode(col(tokens_col)))
    df_tokens = df_tokens.withColumn("token_lc", lower(col("token")))

    df_scored = (
        df_tokens
        .withColumn("pos", when(col("token_lc").isin(list(POSITIVE)), 1).otherwise(0))
        .withColumn("neg", when(col("token_lc").isin(list(NEGATIVE)), 1).otherwise(0))
        .groupBy("id")
        .sum("pos", "neg")
        .withColumnRenamed("sum(pos)", "pos_count")
        .withColumnRenamed("sum(neg)", "neg_count")
    )

    # Estimate total tokens for normalization
    df_len = df.withColumn(
        "token_len",
        size(split(col(tokens_col).cast("string"), ","))
    ).select("id", "token_len")

    joined = (
        df.select("id", "subreddit", "created_utc")
        .join(df_scored, on="id", how="left")
        .join(df_len, on="id", how="left")
        .fillna({"pos_count": 0, "neg_count": 0, "token_len": 1})
    )

    # Simple normalized polarity in [-1,1]
    result = joined.withColumn(
        "sentiment",
        (col("pos_count") - col("neg_count")) / col("token_len")
    )
    result = result.withColumn("date", to_date(from_unixtime(col("created_utc"))))
    return result


def save_outputs(net_id: str, data_type: str, df: DataFrame) -> None:
    base = path_project_nlp_base(net_id)
    out_parquet = f"{base}sentiment/{data_type}/parquet/"
    out_csv = f"{base}sentiment/{data_type}/csv/"

    df.write.mode("overwrite").parquet(out_parquet)
    (
        df.select("id", "subreddit", "date", "sentiment")
        .write.mode("overwrite")
        .option("header", True)
        .csv(out_csv)
    )

    # Aggregated (subreddit x date)
    agg = (
        df.groupBy("subreddit", "date")
        .agg(avg("sentiment").alias("avg_sentiment"))
        .orderBy("subreddit", "date")
    )
    agg_parquet = f"{base}sentiment/{data_type}/by_subreddit_date/parquet/"
    agg_csv = f"{base}sentiment/{data_type}/by_subreddit_date/csv/"
    agg.write.mode("overwrite").parquet(agg_parquet)
    agg.write.mode("overwrite").option("header", True).csv(agg_csv)


def main() -> int:
    args = build_arg_parser().parse_args()
    spark = create_spark_session(app_name="NLP_Sentiment", master_url=args.master)
    try:
        df = read_preprocessed(spark, args.net_id, args.data_type)
        out = compute_sentiment(df, args.data_type)
        save_outputs(args.net_id, args.data_type, out)
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())


