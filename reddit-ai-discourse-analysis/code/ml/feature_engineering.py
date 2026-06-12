#!/usr/bin/env python3
"""
Feature engineering for ML (classification) using NLP preprocessed outputs.
Reads:
  s3a://<net-id>-dsan6000-datasets/project/nlp/preprocessed/<data-type>/
Writes:
  Features: s3a://<net-id>-dsan6000-datasets/project/ml/features/<data-type>/
Label:
  Binary high_engagement = (score >= threshold), default threshold=10
"""
from __future__ import annotations

import argparse
from typing import Literal, Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, size, length
from pyspark.ml import Pipeline
from pyspark.ml.feature import CountVectorizer, IDF, VectorAssembler

from code.nlp.utils_spark import (
    create_spark_session,
    path_project_nlp_base,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build features from NLP preprocessed data.")
    p.add_argument("net_id", help="Your net-id")
    p.add_argument(
        "--master", dest="master", default=None,
        help="Spark master URL, e.g., spark://<master-ip>:7077 (default: env or local)"
    )
    p.add_argument(
        "--data-type", dest="data_type", choices=["comments", "submissions"], default="comments",
        help="Dataset type (default: comments)"
    )
    p.add_argument(
        "--score-threshold", dest="score_threshold", type=int, default=10,
        help="High engagement threshold on score (default: 10)"
    )
    return p


def read_preprocessed(spark: SparkSession, net_id: str, data_type: str) -> DataFrame:
    base = path_project_nlp_base(net_id)
    src = f"{base}preprocessed/{data_type}/"
    df = spark.read.parquet(src)
    # Expect these columns from preprocess: tokens_clean, clean_text, created_utc, subreddit, id
    if "tokens_clean" not in df.columns:
        raise ValueError("Expected 'tokens_clean' in preprocessed dataset. Run preprocess first.")
    if "score" not in df.columns:
        # Submissions/comments include score in original schema; if missing due to earlier pruning, stop.
        raise ValueError("Expected 'score' in dataset to build labels.")
    return df


def build_features(df: DataFrame, score_threshold: int) -> Tuple[DataFrame, Pipeline]:
    # Text-derived simple features
    with_lengths = (
        df.withColumn("token_len", size(col("tokens_clean")))
          .withColumn("clean_text_len", length(col("clean_text")))
    )

    # TF-IDF on tokens_clean
    cv = CountVectorizer(inputCol="tokens_clean", outputCol="tf", minDF=5, vocabSize=1_000_000)
    idf = IDF(inputCol="tf", outputCol="tfidf")

    # Assemble final features (concat tfidf with simple numeric features)
    assembler = VectorAssembler(
        inputCols=["tfidf", "token_len", "clean_text_len"],
        outputCol="features"
    )

    pipeline = Pipeline(stages=[cv, idf, assembler])
    model = pipeline.fit(with_lengths)
    out = model.transform(with_lengths)

    # Label
    labeled = out.withColumn("label", (col("score") >= score_threshold).cast("int"))
    # Select columns to persist
    final = labeled.select("id", "subreddit", "created_utc", "label", "features")
    return final, pipeline


def main() -> int:
    args = build_arg_parser().parse_args()
    spark = create_spark_session(app_name="ML_FeatureEngineering", master_url=args.master)
    try:
        df = read_preprocessed(spark, args.net_id, args.data_type)
        features_df, _ = build_features(df, args.score_threshold)

        out_base = f"s3a://{args.net_id}-dsan6000-datasets/project/ml/features/{args.data_type}/"
        features_df.write.mode("overwrite").parquet(out_base)
        print(f"Wrote features to {out_base}")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())


