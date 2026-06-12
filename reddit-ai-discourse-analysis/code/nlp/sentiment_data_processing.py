# -----------------------------
# 0) Load packages
# -----------------------------
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, concat_ws, expr, coalesce, element_at, lit
from pyspark.sql.functions import sum as spark_sum
import os, glob, shutil
from pyspark.sql.functions import col, when, count as spark_count
import sparknlp
from sparknlp.base import DocumentAssembler, Finisher
from sparknlp.annotator import Tokenizer, Normalizer, ViveknSentimentModel
from pyspark.ml import Pipeline

# -----------------------------
# 1) Build SparkSession
# -----------------------------
with open("cluster-ips.txt") as f:
    for line in f:
        if line.startswith("MASTER_PRIVATE_IP"):
            master_ip = line.split("=")[1].strip()
master_url = f"spark://{master_ip}:7077"
builder = (
    SparkSession.builder
    .appName("News_Sentiment_Analysis")
    .config("spark.executor.memory", "4g")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.cores", "2")
    .config("spark.cores.max", "6")
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    .config("spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.InstanceProfileCredentialsProvider")
    .config("spark.hadoop.fs.s3a.request.payer", "requester")
    .config("spark.jars.packages", "com.johnsnowlabs.nlp:spark-nlp_2.12:5.1.3")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
)
builder = builder.master(master_url)
spark = builder.getOrCreate()

# -----------------------------
# 2) Load dataset
# -----------------------------
sample_path = "s3a://mw1296-dsan6000-datasets/project/reddit/parquet/comments/"
df = spark.read.parquet(sample_path)
df = df.filter(col("body").isNotNull()).filter(col("body") != "")


# -----------------------------
# 3) Build Spark NLP pipeline
# -----------------------------
print("\n[INFO] Building Spark NLP pipeline ...")

document_assembler = DocumentAssembler().setInputCol("body").setOutputCol("document")
tokenizer = Tokenizer().setInputCols(["document"]).setOutputCol("token")
normalizer = Normalizer().setInputCols(["token"]).setOutputCol("normalized")
sentiment = ViveknSentimentModel.pretrained("sentiment_vivekn") \
                                .setInputCols(["document", "normalized"]) \
                                .setOutputCol("sentiment")
finisher = (
    Finisher()
    .setInputCols(["sentiment"])
    .setOutputCols(["sentiment_label"])
    .setIncludeMetadata(True)
    .setCleanAnnotations(False)
)
nlp_pipeline = Pipeline(stages=[document_assembler, tokenizer, normalizer, sentiment, finisher])

model = nlp_pipeline.fit(df)
result = model.transform(df)
result.printSchema()
print("[SUCCESS] Sentiment prediction complete.")

# -----------------------------
# 4) Output sentiment
# -----------------------------
df_flat = (
    result
    # 1) Flatten sentiment_label (Finisher creates an array)
    .withColumn("sentiment_label", col("sentiment_label")[0])
    # 2) Extract confidence from metadata map of the first sentiment annotator
    .withColumn(
        "confidence",
        coalesce(
            element_at(col("sentiment").getItem(0).metadata, "confidence").cast("double"),
            lit(0.0)
        )
    )
    # 3) Compute signed sentiment score
    .withColumn(
        "sentiment_score",
        when(col("sentiment_label") == "positive",  col("confidence"))
        .otherwise(-col("confidence"))
    )
)
# Keep only the desired columns
df_flat = df_flat.select(
    "subreddit",
    "author",
    "body",
    "score",
    "parent_id",
    "link_id",
    "date",
    "sentiment",
    "sentiment_label",
    "confidence",
    "sentiment_score"
)
df_flat = df_flat.filter(col("sentiment_label") != "na")
# df_flat.printSchema()
# print("\n[INFO] Sentiment distribution sample:")
# df_flat.show(5, truncate=False)
# print("\n[INFO] Save Sentiment sample csv file:")
# df_flat.limit(50).toPandas().to_csv("sentiment_sample.csv", index=False)

# -----------------------------
# 5) Save as Parquet files
# -----------------------------
output_path = "s3a://mw1296-dsan6000-datasets/project/reddit/parquet/comments_sentiment/"
df_flat.write.mode("overwrite").parquet(output_path)
print(f"[SUCCESS] Saved sentiment results to {output_path}")

spark.stop()