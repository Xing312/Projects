### NLP scripts (PySpark)

These scripts operate on the filtered Reddit dataset written by your cluster jobs to:
`s3a://<net-id>-dsan6000-datasets/project/reddit/parquet/{comments,submissions}/`

- `utils_spark.py`: helper to create a Spark session with S3A enabled.
- `preprocess.py`: cleans text and creates tokens using Spark ML.
- `sentiment.py`: computes a lightweight lexicon-based sentiment score and aggregates by subreddit/date.
- `topic_modeling.py`: trains an LDA topic model (Spark ML) and saves topics and document-topic distributions.

All scripts can run either on your cluster or locally. By default, each reads from S3A and writes results back to:
`s3a://<net-id>-dsan6000-datasets/project/nlp/...`

#### Common Arguments
- `net_id`: your net-id, used to resolve your S3 bucket.
- `--master`: Spark master URL (e.g., `spark://<master-ip>:7077`). If omitted, it will use `MASTER_PRIVATE_IP` or fallback to `local[*]`.
- `--data-type`: `comments` (default) or `submissions`.

#### Quick start on master using uv (recommended)
From your Spark master:

```bash
cd ~/spark-cluster

# ensure packages
touch code/__init__.py code/nlp/__init__.py

# env
source cluster-ips.txt
export NET_ID=your-net-id

# run with module syntax (fixes ImportError)
uv run python -m code.nlp.preprocess "$NET_ID" --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"
uv run python -m code.nlp.sentiment "$NET_ID" --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"
uv run python -m code.nlp.topic_modeling "$NET_ID" --data-type comments --k 12 --max-iter 20 --master "spark://$MASTER_PRIVATE_IP:7077"
```

If S3A classes are missing, set (only if needed) before running:
```bash
export PYSPARK_SUBMIT_ARGS="--packages org.apache.hadoop:hadoop-aws:3.3.6,com.amazonaws:aws-java-sdk-bundle:1.12.776 pyspark-shell"
```

#### Preprocess
Reads: `project/reddit/parquet/<data-type>/`
Writes: `project/nlp/preprocessed/<data-type>/`

#### Sentiment
Reads: `project/nlp/preprocessed/<data-type>/`
Writes:
- `project/nlp/sentiment/<data-type>/parquet/`
- `project/nlp/sentiment/<data-type>/csv/`
- `project/nlp/sentiment/<data-type>/by_subreddit_date/{parquet,csv}/`

#### Topic Modeling (LDA)
Reads: `project/nlp/preprocessed/<data-type>/`
Writes:
- `project/nlp/topics/<data-type>/{parquet,csv}/`
- `project/nlp/doc_topics/<data-type>/parquet/`

Optional args:
- `--k`: number of topics (default 10)
- `--max-iter`: max iterations (default 20)
- `--min-df`: min doc frequency for CountVectorizer (default 5)

Notes:
- These scripts rely only on PySpark and built-in MLlib components. No external NLP packages are required.
- Ensure your cluster has S3A configured; if using IAM roles, the scripts will pick them up automatically. If you use keys, set Spark S3A provider accordingly when submitting.


