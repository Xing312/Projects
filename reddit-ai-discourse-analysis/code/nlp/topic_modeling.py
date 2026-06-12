#!/usr/bin/env python3
"""
Topic modeling (LDA) over Reddit text using Spark ML.
Pipeline:
- Read preprocessed data (tokens_clean from preprocess.py)
- CountVectorizer -> LDA
- Save top terms per topic and document-topic distributions to S3
"""
from __future__ import annotations

import argparse
from typing import Literal

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import CountVectorizer
from pyspark.ml.clustering import LDA

from .utils_spark import (
    create_spark_session,
    path_project_nlp_base,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Spark LDA topic modeling on Reddit text.")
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
    p.add_argument(
        "--k",
        dest="k",
        type=int,
        default=10,
        help="Number of topics (default: 10)",
    )
    p.add_argument(
        "--max-iter",
        dest="max_iter",
        type=int,
        default=20,
        help="Max iterations for LDA (default: 20)",
    )
    p.add_argument(
        "--min-df",
        dest="min_df",
        type=int,
        default=5,
        help="Min document frequency for CountVectorizer (default: 5)",
    )
    return p


def read_preprocessed(spark: SparkSession, net_id: str, data_type: Literal["comments", "submissions"]) -> DataFrame:
    base = path_project_nlp_base(net_id)
    src = f"{base}preprocessed/{data_type}/"
    df = spark.read.parquet(src)
    if "tokens_clean" not in df.columns:
        raise ValueError("Expected 'tokens_clean' column. Run preprocess.py first.")
    return df


def run_lda(df: DataFrame, k: int, max_iter: int, min_df: int) -> tuple[DataFrame, CountVectorizer, LDA]:
    cv = CountVectorizer(inputCol="tokens_clean", outputCol="features", minDF=min_df, vocabSize=1_000_000)
    lda = LDA(k=k, maxIter=max_iter, featuresCol="features", seed=42)
    pipeline = Pipeline(stages=[cv, lda])
    model = pipeline.fit(df)
    cv_model = model.stages[0]
    lda_model = model.stages[1]

    transformed = model.transform(df.select("id", "subreddit", "tokens_clean"))
    return transformed, cv_model, lda_model


def extract_topics(cv_model: CountVectorizer, lda_model: LDA, k: int) -> DataFrame:
    vocab = cv_model.vocabulary
    topics = lda_model.describeTopics(maxTermsPerTopic=10)
    # Map term indices to actual words
    # Explode arrays and map in Spark would be more scalable; here we keep it simple by UDF-free selectExpr
    from pyspark.sql.functions import udf, array, lit
    from pyspark.sql.types import ArrayType, StringType

    def _terms_to_words(term_indices: list[int]) -> list[str]:
        return [vocab[i] for i in term_indices if 0 <= i < len(vocab)]

    to_words = udf(_terms_to_words, ArrayType(StringType()))
    return topics.select(
        col("topic"),
        to_words(col("termIndices")).alias("terms"),
        col("termWeights").alias("weights"),
    )


def save_outputs(net_id: str, data_type: str, topics_df: DataFrame, doc_df: DataFrame) -> None:
    base = path_project_nlp_base(net_id)
    topics_parquet = f"{base}topics/{data_type}/parquet/"
    topics_csv = f"{base}topics/{data_type}/csv/"
    docs_parquet = f"{base}doc_topics/{data_type}/parquet/"

    topics_df.write.mode("overwrite").parquet(topics_parquet)
    topics_df.write.mode("overwrite").option("header", True).csv(topics_csv)
    doc_df.write.mode("overwrite").parquet(docs_parquet)


def main() -> int:
    args = build_arg_parser().parse_args()
    spark = create_spark_session(app_name="NLP_TopicModeling", master_url=args.master)
    try:
        df = read_preprocessed(spark, args.net_id, args.data_type)
        doc_df, cv_model, lda_model = run_lda(df, k=args.k, max_iter=args.max_iter, min_df=args.min_df)
        topics_df = extract_topics(cv_model, lda_model, args.k)
        save_outputs(args.net_id, args.data_type, topics_df, doc_df)
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())


