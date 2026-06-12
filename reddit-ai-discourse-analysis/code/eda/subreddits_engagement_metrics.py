##############################################
        # EDA - business question1
##############################################
import os
import subprocess
import sys
import time
import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    year, month, dayofmonth,
    avg, count, max as spark_max, min as spark_min,
    col, when,
    date_trunc, from_unixtime,
    expr, ceil, percentile_approx
)
import pandas as pd


spark = (
        SparkSession.builder
        .appName("EDA_business_question1")

        # Cluster Configuration
        .master("spark://172.31.95.33:7077")  # Connect to Spark cluster

        # Memory Configuration
        .config("spark.executor.memory", "4g")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")

        # Executor Configuration
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "6")  # Use all available cores across cluster

        # S3 Configuration - Use S3A for AWS S3 access
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", "com.amazonaws.auth.InstanceProfileCredentialsProvider")

        # Performance settings for cluster execution
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")

        # Serialization
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")

        # Arrow optimization for Pandas conversion
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")

        .getOrCreate()
)

s3_path = f"s3a://mw1296-dsan6000-datasets/project/reddit/parquet/comments/"

df = spark.read.parquet(s3_path)

row_count = df.count()
print(f"Total: {row_count:,} rows in the data")

# comments count by subreddits
comments_by_subreddits = (df
    .withColumn("creation_hour", date_trunc("hour", from_unixtime(col("created_utc"))))
    .groupBy("subreddit")
    .agg(
        count("*").alias("num_comments"),
        avg("controversiality").alias("mean_controversiality"),
        avg("score").alias("mean_score"),
        spark_max("created_utc").alias("max_creation_time"),
        spark_min("created_utc").alias("min_creation_time"),
        spark_max("creation_hour").alias("max_creation_hour"),
        spark_min("creation_hour").alias("min_creation_hour"),
    )
    .withColumn(
        "time_range_hours",
        (col("max_creation_time") - col("min_creation_time")) / 3600
    )
    .withColumn(
        "comments_per_hour",
        when(col("time_range_hours") > 0, col("num_comments") / col("time_range_hours"))
        .otherwise(0)
    )
)

comments_by_subreddits  = comments_by_subreddits.orderBy(
    "num_comments",
    ascending=False
)
comments_by_subreddits.show(5)
comments_by_subreddits.toPandas().to_csv('subreddits_engagement_metrics.csv')

spark.stop()
print("Spark session stopped")
