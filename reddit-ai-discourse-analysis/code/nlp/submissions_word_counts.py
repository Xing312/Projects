##############################################
        # NLP: business questions1
##############################################
import os
import subprocess
import sys
import time
from pyspark.sql.functions import explode
import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    from_unixtime,
    length,
    when,
    lit,
    round,
    coalesce,
    concat,
    element_at,
    udf,
    to_date,
    explode,
    lower,
    regexp_replace,
    size
)
import pandas as pd
import posixpath
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.sql.types import ArrayType, StringType

######## config master url ##########
with open("cluster-ips.txt") as f:
    for line in f:
        if line.startswith("MASTER_PRIVATE_IP"):
            master_ip = line.split("=")[1].strip()

master_url = f"spark://{master_ip}:7077"
print(master_url)

####### setup spark session #######
spark = (
        SparkSession.builder
        .appName("NLP_business_question1")

        # Cluster Configuration
        .master(master_url)  # Connect to Spark cluster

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
# Ensure Hadoop picks up s3a
hadoop_conf = spark._jsc.hadoopConfiguration()
hadoop_conf.set("fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
hadoop_conf.set("fs.s3a.aws.credentials.provider",
                "com.amazonaws.auth.InstanceProfileCredentialsProvider")


######### load data ##########
s3_path_submissions = f"s3a://mw1296-dsan6000-datasets/project/reddit/parquet/submissions/"
df_submissions = spark.read.parquet(s3_path_submissions)
top_subreddits = ["ChatGPT", "technology", "CharacterAI", "Futurology", "StableDiffusion", "LocalLLaMA", "OpenAI",
                  "programming","aiwars", "datascience", "MachineLearning", "artificial", "learnmachinelearning"
                  "SelfDrivingCars", "robotics", "analytics", "ChatGPTCoding", "deeplearning", "LangChain", "ChatGPTPromptGenius"]
# Filter df_submissions
df_submissions_top_subreddits = df_submissions.filter(col("subreddit").isin(top_subreddits))

# Show first few rows
#df_submissions_top_subreddits.show(10)
#row_count = df_submissions.count()
#print(f"Total: {row_count:,} rows in the data")

######### word counts for submissions ##########
def compute_word_counts(dataset, inputCol):
    """
    Runs the NLP pipeline (tokenize → clean → remove stopwords → explode → count)
    for either 'title' or 'selftext'.
    Saves the resulting CSV and returns the Spark DataFrame.
    """

    ### Step 1: tokenize
    tokenizer = Tokenizer(inputCol=inputCol, outputCol="words")
    df_tokens = tokenizer.transform(dataset)

    ### Step 2: clean tokens inside the array
    def clean_tokens(tokens):
        import re
        return [re.sub(r"[^a-z0-9]", "", t.lower())
                for t in tokens
                if re.sub(r"[^a-z0-9]", "", t.lower()) != ""]

    clean_udf = udf(clean_tokens, ArrayType(StringType()))
    df_tokens_clean = df_tokens.withColumn("clean_words", clean_udf(col("words")))

    ### Step 3: remove stopwords
    remover = StopWordsRemover()
    default_stopwords = remover.getStopWords()
    custom_words = ["im", "already", "btw", "think", "one", "get", "know",
                    "even", "ive", "may", "doesnt", "didnt", "youre", "use", "using", "take",
                    "removed", "dont", "also", "1","2","need", "3","see"]
    all_stopwords = default_stopwords + custom_words

    remover = StopWordsRemover(
        inputCol="clean_words",
        outputCol="filtered",
        caseSensitive=False
    ).setStopWords(all_stopwords)

    df_no_stopwords = remover.transform(df_tokens_clean)

    ### Step 4: explode — one word per row
    df_final = df_no_stopwords.select(
        "subreddit",
        explode("filtered").alias("word")
    )

    ### Step 5: count
    word_counts = df_final.groupBy("word").count()

    # Save output
    output_path = f"nlp_submissions_word_counts_{inputCol}.csv"
    word_counts.orderBy(col("count").desc()).limit(501) \
               .toPandas() \
               .to_csv(output_path, index=False)

    return word_counts

# ######### word counts for submissions for all subreddits ##########
# word_counts_title = compute_word_counts(df_submissions, "title")
# word_counts_selftext = compute_word_counts(df_submissions, "selftext")

######### word counts for submissions by top 10 subreddits ##########
top_subreddits_word_counts_title = compute_word_counts(df_submissions_top_subreddits, "title")
top_subreddits_word_counts_selftext = compute_word_counts(df_submissions_top_subreddits, "selftext")


spark.stop()
print("Spark session stopped")
