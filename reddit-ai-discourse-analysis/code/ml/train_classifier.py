#!/usr/bin/env python3
"""
Train a RandomForest classifier to predict LDA topics for documents.

Labels source:
  Uses the per-document topic assignments saved by topic_modeling.py:
  s3a://<net-id>-dsan6000-datasets/project/nlp/doc_topics/<data-type>/parquet/
  The trainer derives the dominant topic from 'topic' or argmax('topicDistribution').

Features source:
  s3a://<net-id>-dsan6000-datasets/project/ml/features/<data-type>/

Outputs:
  Metrics CSV (multiclass): s3a://<net-id>-dsan6000-datasets/project/ml/results/<data-type>/metrics/
  Confusion CSV:           s3a://<net-id>-dsan6000-datasets/project/ml/results/<data-type>/confusion/
  Model:                   s3a://<net-id>-dsan6000-datasets/project/ml/models/<data-type>/rf_topic/
"""
from __future__ import annotations

import argparse
from typing import Literal
import time

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, udf, posexplode, lower
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorIndexer
from pyspark import StorageLevel
from pyspark.ml.linalg import VectorUDT
from pyspark.sql.types import IntegerType
from pyspark.sql.functions import udf as spark_udf

from code.nlp.utils_spark import create_spark_session, path_project_nlp_base


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train RF classifier on engineered features.")
    p.add_argument("net_id", help="Your net-id")
    p.add_argument(
        "--master", dest="master", default=None,
        help="Spark master URL, e.g., spark://<master-ip>:7077 (default: env or local)"
    )
    p.add_argument(
        "--data-type", dest="data_type", choices=["comments", "submissions"], default="comments",
        help="Dataset type (default: comments)"
    )
    # Speed-leaning defaults (can be overridden)
    p.add_argument(
        "--trees", dest="num_trees", type=int, default=50,
        help="Number of trees (default: 50)"
    )
    p.add_argument(
        "--depth", dest="max_depth", type=int, default=10,
        help="Max depth (default: 10)"
    )
    p.add_argument(
        "--subsample", dest="subsample", type=float, default=0.7,
        help="Row subsampling rate per tree (default: 0.7)"
    )
    p.add_argument(
        "--feature-subset", dest="feature_subset", default="sqrt",
        help="Feature subset strategy (auto, all, sqrt, log2, onethird). Default: sqrt"
    )
    p.add_argument(
        "--sample-fraction", dest="sample_fraction", type=float, default=1.0,
        help="Use only a fraction of rows for faster runs (default: 1.0)"
    )
    p.add_argument(
        "--shuffle-partitions", dest="shuffle_partitions", type=int, default=200,
        help="spark.sql.shuffle.partitions (default: 200)"
    )
    # Labels are expected on S3 under nlp/doc_topics/<data-type>/parquet/ written by topic_modeling.py
    return p


def read_features(spark: SparkSession, net_id: str, data_type: str) -> DataFrame:
    src = f"s3a://{net_id}-dsan6000-datasets/project/ml/features/{data_type}/"
    df = spark.read.parquet(src)
    if "features" not in df.columns or "id" not in df.columns:
        raise ValueError("Features DF must contain 'id' and 'features'. Run feature_engineering first.")
    # Keep only the necessary columns to avoid label ambiguity from earlier labels
    return df.select("id", "features")


def read_preprocessed_tokens(spark: SparkSession, net_id: str, data_type: str) -> DataFrame:
    """
    Read preprocessed data to access tokens_clean for labeling.
    """
    base = path_project_nlp_base(net_id)  # s3a://<net-id>-dsan6000-datasets/project/nlp/
    src = f"{base}preprocessed/{data_type}/"
    df = spark.read.parquet(src)
    if "id" not in df.columns or "tokens_clean" not in df.columns:
        raise ValueError("Preprocessed dataset must contain 'id' and 'tokens_clean'.")
    return df.select("id", "tokens_clean")


def labels_from_topics_parquets(spark: SparkSession, net_id: str, data_type: str) -> DataFrame:
    """
    Build document topic labels by scoring token overlap against topics summaries
    saved as multiple parquets under:
      s3a://<net-id>-dsan6000-datasets/project/nlp/topics/<data-type>/parquets/
    or (depending on how they were written):
      s3a://<net-id>-dsan6000-datasets/project/nlp/topics/<data-type>/parquet/
    Each parquet is expected to have columns: topic (int), terms (array<string>), weights (array<double>)
    """
    base = path_project_nlp_base(net_id)
    t_src1 = f"{base}topics/{data_type}/parquets/"
    t_src2 = f"{base}topics/{data_type}/parquet/"
    # Try 'parquets/' first, then fallback to 'parquet/'
    topics = None
    for candidate in (t_src1, t_src2):
        try:
            topics = spark.read.parquet(candidate).select("topic", "terms", "weights")
            break
        except Exception:
            topics = None
            continue
    if topics is None:
        raise ValueError(
            f"Topics path not found. Tried: {t_src1} and {t_src2}. "
            "Ensure topic_modeling.py outputs were synced to S3."
        )

    # Explode to long form (topic, term, weight), lowercase terms
    long = topics.select(
        col("topic").cast("int").alias("topic"),
        posexplode(col("terms")).alias("pos", "term"),
        col("weights"),
    ).select(
        col("topic"),
        lower(col("term")).alias("term"),
        col("weights")[col("pos")].cast("double").alias("weight"),
    )

    # Collect small mapping: term -> [(topic, weight)]
    pairs = long.na.drop(subset=["term"]).collect()
    term_to_tw: dict[str, list[tuple[int, float]]] = {}
    for r in pairs:
        term = (r["term"] or "").strip()
        if term:
            term_to_tw.setdefault(term, []).append((int(r["topic"]), float(r["weight"])))
    bmap = spark.sparkContext.broadcast(term_to_tw)

    toks = read_preprocessed_tokens(spark, net_id, data_type)

    def choose_topic(tokens: list[str]) -> int | None:
        mp = bmap.value
        if not tokens:
            return None
        scores: dict[int, float] = {}
        matched = 0
        for tok in tokens:
            k = (tok or "").strip().lower()
            if not k:
                continue
            for t, w in mp.get(k, []):
                scores[t] = scores.get(t, 0.0) + w
                matched += 1
        if not scores or matched == 0:
            return None
        return int(max(scores.items(), key=lambda kv: kv[1])[0])

    topic_udf = spark_udf(choose_topic, IntegerType())
    labeled = toks.withColumn("label", topic_udf(col("tokens_clean"))).dropna(subset=["label"])
    return labeled.select("id", "label")


def train_and_evaluate(
    df: DataFrame,
    num_trees: int,
    max_depth: int,
    subsample: float,
    feature_subset: str,
) -> tuple[RandomForestClassifier, DataFrame, dict]:
    start = time.time()

    # Repartition and cache to reduce repeated I/O and improve parallelism
    df = df.repartition(200).persist(StorageLevel.MEMORY_AND_DISK)
    train, test = df.randomSplit([0.8, 0.2], seed=42)
    train = train.persist(StorageLevel.MEMORY_AND_DISK)
    test = test.persist(StorageLevel.MEMORY_AND_DISK)

    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        numTrees=num_trees,
        maxDepth=max_depth,
        subsamplingRate=subsample,
        featureSubsetStrategy=feature_subset,
        seed=42,
    )
    model = rf.fit(train)

    preds = model.transform(test)
    # Multiclass metrics
    mc_acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction")
    acc = mc_acc.evaluate(preds)

    mc_f1 = MulticlassClassificationEvaluator(metricName="f1", labelCol="label", predictionCol="prediction")
    f1 = mc_f1.evaluate(preds)

    # Confusion matrix (label, prediction) counts
    cm = preds.groupBy("label", "prediction").count()
    metrics = {"accuracy": acc, "f1": f1, "train_seconds": float(time.time() - start)}

    # Cleanup
    train.unpersist()
    test.unpersist()
    df.unpersist()
    return model, cm, metrics


def save_results(net_id: str, data_type: str, model, cm: DataFrame, metrics: dict) -> None:
    base = f"s3a://{net_id}-dsan6000-datasets/project/ml/"
    # Model
    model_path = f"{base}models/{data_type}/rf_topic/"
    model.write().overwrite().save(model_path)
    # Metrics
    from pyspark.sql import Row
    rows = [Row(metric=k, value=float(v)) for k, v in metrics.items()]
    spark = cm.sparkSession
    metrics_df = spark.createDataFrame(rows)
    metrics_out = f"{base}results/{data_type}/metrics/"
    metrics_df.coalesce(1).write.mode("overwrite").option("header", True).csv(metrics_out)
    # Confusion
    conf_out = f"{base}results/{data_type}/confusion/"
    cm.coalesce(1).write.mode("overwrite").option("header", True).csv(conf_out)


def main() -> int:
    args = build_arg_parser().parse_args()
    spark = create_spark_session(app_name="ML_TrainClassifier", master_url=args.master)
    try:
        # Reduce shuffle pressure for small clusters if requested
        spark.conf.set("spark.sql.shuffle.partitions", args.shuffle_partitions)

        features_df = read_features(spark, args.net_id, args.data_type)
        # Read labels by deriving from topics parquets using token–term overlap
        labels_df = labels_from_topics_parquets(spark, net_id=args.net_id, data_type=args.data_type)
        # Join on id and replace label
        df = features_df.join(labels_df, on="id", how="inner")
        # Guard against empty labeled dataset
        if df.head(1) == []:
            raise ValueError(
                "No labeled rows after join. Ensure organized topics terms overlap with tokens "
                "and that preprocessed data exists for this net_id. Consider lowering --min-overlap."
            )

        # Optional sampling for quick iterations
        if args.sample_fraction < 1.0:
            df = df.sample(withReplacement=False, fraction=args.sample_fraction, seed=42)

        model, cm, metrics = train_and_evaluate(
            df,
            num_trees=args.num_trees,
            max_depth=args.max_depth,
            subsample=args.subsample,
            feature_subset=args.feature_subset,
        )
        save_results(args.net_id, args.data_type, model, cm, metrics)
        print(f"Metrics: {metrics}")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())


