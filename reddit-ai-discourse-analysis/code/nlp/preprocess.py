#!/usr/bin/env python3
"""
Preprocess Reddit text (comments or submissions) from the project S3 parquet outputs.
Steps:
- Read comments or submissions parquet from s3a://<net-id>-dsan6000-datasets/project/reddit/parquet/<type>/
- Clean text
- Tokenize
- Remove stopwords
- Save preprocessed dataset to s3a://<net-id>-dsan6000-datasets/project/nlp/preprocessed/<type>/
"""
from __future__ import annotations

import argparse
import re
from typing import Literal

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, udf
from pyspark.sql.types import StringType
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover

from .utils_spark import (
    create_spark_session,
    path_project_comments_parquet,
    path_project_submissions_parquet,
    path_project_nlp_base,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess Reddit text with PySpark.")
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


_CLEAN_RE_URL = re.compile(r"http\\S+")
_CLEAN_RE_MENTION = re.compile(r"@\\w+")
_CLEAN_RE_NONALNUM = re.compile(r"[^a-zA-Z\\s]")
_CLEAN_RE_WHITESPACE = re.compile(r"\\s+")


def _clean_text_py(text: str | None) -> str:
    if not text:
        return ""
    text = _CLEAN_RE_URL.sub("", text)
    text = _CLEAN_RE_MENTION.sub("", text)
    text = _CLEAN_RE_NONALNUM.sub(" ", text)
    text = text.lower()
    text = _CLEAN_RE_WHITESPACE.sub(" ", text).strip()
    return text


_clean_text_udf = udf(_clean_text_py, StringType())


def read_input(spark: SparkSession, net_id: str, data_type: Literal["comments", "submissions"]) -> tuple[DataFrame, str]:
    if data_type == "comments":
        src = path_project_comments_parquet(net_id)
        text_col = "body"
    else:
        src = path_project_submissions_parquet(net_id)
        text_col = "selftext"
    df = spark.read.parquet(src)
    # Ensure text column exists
    if text_col not in df.columns:
        raise ValueError(f"Expected text column '{text_col}' not found in source data.")
    return df, text_col


def preprocess(df: DataFrame, text_col: str) -> DataFrame:
    df = df.withColumn("clean_text", _clean_text_udf(col(text_col)))
    tokenizer = Tokenizer(inputCol="clean_text", outputCol="tokens")
    remover = StopWordsRemover(inputCol="tokens", outputCol="tokens_clean")
    pipeline = Pipeline(stages=[tokenizer, remover])
    model = pipeline.fit(df)
    return model.transform(df)


def main() -> int:
    args = build_arg_parser().parse_args()
    spark = create_spark_session(app_name="NLP_Preprocess", master_url=args.master)
    try:
        df, text_col = read_input(spark, args.net_id, args.data_type)
        out = preprocess(df, text_col)
        out_base = path_project_nlp_base(args.net_id)
        out_path = f"{out_base}preprocessed/{args.data_type}/"
        (
            out.select(
                *[c for c in out.columns if c not in {"tokens", "clean_text", "tokens_clean"}],
                "clean_text",
                "tokens_clean",
            )
            .write.mode("overwrite")
            .parquet(out_path)
        )
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())


