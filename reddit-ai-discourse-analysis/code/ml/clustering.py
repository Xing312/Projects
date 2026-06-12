import argparse
import logging
import os
from typing import Optional
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator


# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- Copied from code/nlp/utils_spark.py ---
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

def parse_args():
    parser = argparse.ArgumentParser(description="Perform User Segmentation via K-Means Clustering")
    parser.add_argument("--master-url", help="Spark master URL (optional if env var set)")
    parser.add_argument("--input", required=True, help="S3 path to filtered COMMENTS parquet")
    parser.add_argument("--output-dir", required=True, help="S3 path to save results")
    parser.add_argument("--k-clusters", type=int, default=5, help="Number of clusters to find (k)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Use the shared utility function
    spark = create_spark_session(
        app_name="Reddit_User_Clustering",
        master_url=args.master_url
    )
    
    logger.info(f"Loading data from {args.input}")
    
    # Load Data
    df = spark.read.parquet(args.input)

    # Feature Engineering: Aggregate to Author Level
    logger.info("Aggregating data by author...")
    
    # Filter out [deleted] users to avoid skewing data
    df_clean = df.filter(F.col("author") != "[deleted]")

    user_features = df_clean.groupBy("author").agg(
        F.count("id").alias("total_comments"),
        F.avg("score").alias("avg_score"),
        F.stddev("score").alias("std_dev_score"),
        F.avg("controversiality").alias("controversiality_rate"),
        F.avg(F.length("body")).alias("avg_comment_length"),
        F.countDistinct("subreddit").alias("unique_subreddits")
    )

    user_features = user_features.fillna(0)

    # Filter for active users only
    user_features = user_features.filter(F.col("total_comments") >= 5)

    logger.info(f"Number of active authors to cluster: {user_features.count()}")

    # Vector Assembly & Scaling
    feature_cols = [
        "total_comments", 
        "avg_score", 
        "std_dev_score", 
        "controversiality_rate", 
        "avg_comment_length", 
        "unique_subreddits"
    ]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    df_vector = assembler.transform(user_features)

    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)
    scaler_model = scaler.fit(df_vector)
    df_scaled = scaler_model.transform(df_vector)

    # Train K-Means Model
    logger.info(f"Training K-Means with k={args.k_clusters}...")
    
    kmeans = KMeans(featuresCol="features", k=args.k_clusters, seed=42)
    model = kmeans.fit(df_scaled)

    # Evaluation
    predictions = model.transform(df_scaled)
    
    evaluator = ClusteringEvaluator()
    silhouette = evaluator.evaluate(predictions)
    logger.info(f"Silhouette Score with k={args.k_clusters}: {silhouette}")

    centers = model.clusterCenters()
    logger.info("Cluster Centers (Scaled):")
    for center in centers:
        logger.info(center)

    # Save the predictions
    output_preds = f"{args.output_dir}/predictions"
    logger.info(f"Saving predictions to {output_preds}")
    predictions.select("author", "prediction", *feature_cols).write.mode("overwrite").parquet(output_preds)

    # Save the centers
    center_data = [tuple(c.tolist()) for c in centers]
    df_centers = spark.createDataFrame(center_data, schema=feature_cols)
    
    output_centers = f"{args.output_dir}/centers"
    logger.info(f"Saving centers to {output_centers}")
    df_centers.write.mode("overwrite").csv(output_centers, header=True)

    spark.stop()

if __name__ == "__main__":
    main()