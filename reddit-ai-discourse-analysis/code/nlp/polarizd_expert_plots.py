#!/usr/bin/env python3
"""
NLP ANALYSIS (Local)
------------------------------
This script performs TWO analyses:

1) Topic Polarization (Local sklearn LDA)
   Inputs:
      - sentiment parquet (doc_id, sentiment)
      - tokens_clean parquet (doc_id, tokens_clean)
   Outputs:
      - topic_terms.csv
      - polarization.png

2) Comment Length vs Sentiment
   Input:
      - sentiment parquet 
   Outputs:
      - length_sentiment_boxplot.png
"""

import boto3
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt

# CONFIG

NET_ID = "yx390"
BUCKET = f"{NET_ID}-dsan6000-datasets"
BASE = f"project/nlp/comments"

# LDA configuration
N_TOPICS = 12
N_SAMPLE = 50000  

SENTIMENT_PREFIX = "project/nlp/sentiment/comments/parquet/"
TOKENS_PREFIX    = "project/nlp/preprocessed/comments/"

s3 = boto3.client("s3")



# HELPERS
def read_parquet_s3(bucket, key):
    """Read an S3 parquet file into pandas."""
    obj = s3.get_object(Bucket=bucket, Key=key)
    table = pq.read_table(pa.BufferReader(obj["Body"].read()))
    return table.to_pandas()

# LOAD DATA

# get first parquet chunk for each
sentiment_key = [
    o["Key"] for o in s3.list_objects_v2(
        Bucket=BUCKET, Prefix=SENTIMENT_PREFIX
    )["Contents"] if o["Key"].endswith(".parquet")
][0]

tokens_key = [
    o["Key"] for o in s3.list_objects_v2(
        Bucket=BUCKET, Prefix=TOKENS_PREFIX
    )["Contents"] if o["Key"].endswith(".parquet")
][0]

# load
sentiment_df = read_parquet_s3(BUCKET, sentiment_key)
tokens_df    = read_parquet_s3(BUCKET, tokens_key)

# rename and select
sentiment_df = sentiment_df.rename(columns={"id": "doc_id"})
tokens_df = tokens_df.rename(columns={"id": "doc_id"})[["doc_id", "tokens_clean"]]

# join
df = sentiment_df.merge(tokens_df, on="doc_id", how="inner")
df = df[df["tokens_clean"].notnull()]

# PART 1 — TOPIC POLARIZATION

sample_df = df.sample(min(N_SAMPLE, len(df)), random_state=123)

docs = [" ".join(toks) for toks in sample_df["tokens_clean"]]

# vectorize
cv = CountVectorizer(max_features=30000, min_df=5)
X = cv.fit_transform(docs)

# LDA
lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    max_iter=15,
    learning_method="batch",
    random_state=123
)

doc_topics = lda.fit_transform(X)
terms = cv.get_feature_names_out()



# TOPIC TERMS
topic_terms = []
for tid, comp in enumerate(lda.components_):
    idx = comp.argsort()[-12:][::-1]
    words = [terms[i] for i in idx]
    topic_terms.append((tid, words))

pd.DataFrame(topic_terms, columns=["topic_id", "top_terms"]).to_csv(
    "topic_terms.csv", index=False
)


# TOPIC POLARIZATION PLOT

sample_df["dominant_topic"] = doc_topics.argmax(axis=1)

polar = (
    sample_df.groupby("dominant_topic")["sentiment"]
    .agg(["mean", "var"])
    .sort_values("var", ascending=False)
)

plt.figure(figsize=(10,5))
plt.bar(polar.index, polar["var"])
plt.title("Topic Polarization (Sentiment Variance)")
plt.xlabel("Topic ID")
plt.ylabel("Variance")
plt.tight_layout()
plt.savefig("polarization.png")
plt.close()


# PART 2 — LENGTH VS SENTIMENT

df2 = sentiment_df.dropna(subset=["sentiment", "token_len"])

# boxplots

df2["length_bin"] = pd.cut(
    df2["token_len"],
    bins=[0, 10, 30, 60, 120, 2000],
    labels=["1-10", "11-30", "31-60", "61-120", "120+"]
)

plt.figure(figsize=(10,6))
df2.boxplot(column="sentiment", by="length_bin")
plt.title("Sentiment by Comment Length")
plt.suptitle("")
plt.xlabel("Length Bin")
plt.ylabel("Sentiment")
plt.tight_layout()
plt.savefig("length_sentiment_boxplot.png")
plt.close()

