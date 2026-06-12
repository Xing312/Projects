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
import matplotlib.pyplot as plt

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
    .appName("sentiment_distributions_plots")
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
# 1) Plot sentiment score distribution
# -----------------------------

path = "s3a://mw1296-dsan6000-datasets/project/reddit/parquet/comments_sentiment/"
df = spark.read.parquet(path)
# Number of bins
num_bins = 40
bin_width = 2.0 / num_bins  # sentiment_score ranges from -1 to 1

# Compute bin index
df_hist = (
    df
    .withColumn("bin", ((col("sentiment_score") + 1) / bin_width).cast("integer"))
    .groupBy("bin")
    .count()
    .orderBy("bin")
)

# Collect to Pandas
pdf_hist = df_hist.toPandas()
# Convert bin index to bin center for plotting
pdf_hist["bin_center"] = -1 + pdf_hist["bin"] * bin_width + bin_width/2

# Create a color array: negative = greenish, positive = reddish
colors = ['green' if x < 0 else 'red' for x in pdf_hist["bin_center"]]

plt.figure(figsize=(10,6))
plt.bar(
    pdf_hist["bin_center"],
    pdf_hist["count"],
    width=bin_width*0.9,
    color=colors,
    alpha=0.6  # transparency
)
plt.xlabel("Sentiment Score (-1 = negative, +1 = positive)")
plt.ylabel("Count")
plt.title("Sentiment Score Distribution")
plt.grid(True, linestyle='--', alpha=0.5)

# Save figure
plt.savefig('./sentiment_distributions_colored.png', dpi=300, bbox_inches='tight')
print("[SUCCESS] Graph saved")


# -----------------------------
# 7) Plot sentiment score distribution by top subreddits
# -----------------------------

path = "s3a://mw1296-dsan6000-datasets/project/reddit/parquet/comments_sentiment/"
df = spark.read.parquet(path)

# -----------------------------
# 7.1) List of subreddits to plot
# -----------------------------
subreddits = [
    "CharacterAI",
    "ChatGPT",
    "agi",
    "GoogleGeminiAI",
    "SelfDrivingCars",
    "aiwars",
    "OpenAI",
    "waymo"
]

# -----------------------------
# 7.2) Histogram parameters
# -----------------------------
num_bins = 40
bin_width = 2.0 / num_bins  # sentiment_score ranges from -1 to 1

# -----------------------------
# 7.3) Create figure with 6 subplots (2 rows x 3 columns)
# -----------------------------
fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=True)
axes = axes.flatten()  # flatten 2D array to 1D for easy indexing

# -----------------------------
# 7.4) Loop through subreddits and plot
# -----------------------------
for i, subreddit in enumerate(subreddits):
    # Filter Spark dataframe
    df_sub = df.filter(col("subreddit") == subreddit)

    # Compute histogram bins
    df_hist = (
        df_sub
        .withColumn("bin", ((col("sentiment_score") + 1) / bin_width).cast("integer"))
        .groupBy("bin")
        .count()
        .orderBy("bin")
    )

    # Collect to Pandas
    pdf_hist = df_hist.toPandas()
    pdf_hist["bin_center"] = -1 + pdf_hist["bin"] * bin_width + bin_width/2

    # Assign colors: negative = green, positive = red
    colors = ['#4CAF50' if x < 0 else '#F44336' for x in pdf_hist["bin_center"]]

    # Plot on the corresponding subplot
    axes[i].bar(pdf_hist["bin_center"], pdf_hist["count"], width=bin_width*0.9, color=colors, alpha=0.6)
    axes[i].set_title(subreddit)
    axes[i].grid(True, linestyle='--', alpha=0.4)
    ymax = pdf_hist["count"].max() * 1.1  # 10% higher than max count
    axes[i].set_ylim(0, ymax)


# -----------------------------
# 7.5) Set common labels
# -----------------------------
for ax in axes:
    ax.set_xlabel("Sentiment Score (-1 = negative, +1 = positive)")
    ax.set_ylabel("Count")

fig.suptitle("Sentiment Score Distribution By Subreddits", fontsize=18, y=1.02)

plt.tight_layout()
plt.savefig("sentiment_distribution_subreddits.png", dpi=300, bbox_inches='tight')
plt.show()
print("[SUCCESS] 6-subplot figure saved as sentiment_distribution_subreddits.png")


spark.stop()