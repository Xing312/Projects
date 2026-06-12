#!/usr/bin/env python3
"""
Utilities for creating a SparkSession configured for S3 (s3a) access on the DSAN6000 clusters.
"""
from __future__ import annotations

import os
from typing import Optional

from pyspark.sql import SparkSession


def create_spark_session(
    app_name: str,
    master_url: Optional[str] = None,
    executor_memory: str = "4g",
    driver_memory: str = "4g",
    executor_cores: int = 2,
    total_cores: int = 6,
) -> SparkSession:
    """
    Build a SparkSession tuned for our workloads and configured for S3A.
    master_url:
      - If provided, used directly (e.g., spark://10.0.0.10:7077)
      - Else if MASTER_PRIVATE_IP is set, uses spark://<ip>:7077
      - Else falls back to 'local[*]' (helpful for quick tests)
    """
    resolved_master = master_url
    if not resolved_master:
        master_private_ip = os.getenv("MASTER_PRIVATE_IP")
        if master_private_ip:
            resolved_master = f"spark://{master_private_ip}:7077"
        else:
            resolved_master = "local[*]"

    builder = (
        SparkSession.builder.appName(app_name)
        .master(resolved_master)
        .config("spark.executor.memory", executor_memory)
        .config("spark.driver.memory", driver_memory)
        .config("spark.executor.cores", str(executor_cores))
        .config("spark.cores.max", str(total_cores))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # S3A configuration
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.InstanceProfileCredentialsProvider",
        )
        .config("spark.hadoop.fs.s3a.requester.pays.enabled", "true")
    )
    return builder.getOrCreate()


def path_project_comments_parquet(net_id: str) -> str:
    return f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet/comments/"


def path_project_submissions_parquet(net_id: str) -> str:
    return f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet/submissions/"


def path_project_nlp_base(net_id: str) -> str:
    return f"s3a://{net_id}-dsan6000-datasets/project/nlp/"


