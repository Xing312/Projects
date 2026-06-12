### ML scripts (PySpark)

These scripts operate on NLP outputs in:
`s3a://<net-id>-dsan6000-datasets/project/nlp/`

They create ML features and train a classification model to predict high‑engagement (binary) from text features.

- `feature_engineering.py`: reads `preprocessed/<data-type>/` and builds features (TF‑IDF + simple text stats) and a binary label from `score`.
- `train_classifier.py`: trains a RandomForest classifier, evaluates on a test split, saves metrics and the model.

Outputs (S3):
- Features: `s3a://<net-id>-dsan6000-datasets/project/ml/features/<data-type>/`
- Metrics CSV: `s3a://<net-id>-dsan6000-datasets/project/ml/results/<data-type>/metrics/`
- Confusion Matrix CSV: `s3a://<net-id>-dsan6000-datasets/project/ml/results/<data-type>/confusion/`
- Model: `s3a://<net-id>-dsan6000-datasets/project/ml/models/<data-type>/rf/`

#### Quick start on master using uv
```bash
cd ~/spark-cluster
touch code/__init__.py code/ml/__init__.py  # ensure packages
source cluster-ips.txt
export NET_ID="spm122"

# 1) Feature engineering (comments)
uv run python -m code.ml.feature_engineering "$NET_ID" --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"

# 2) Train classifier (comments)
uv run python -m code.ml.train_classifier "$NET_ID" --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"
```

Notes:
- If S3A classes are missing, set (only if needed):
```bash
export PYSPARK_SUBMIT_ARGS="--packages org.apache.hadoop:hadoop-aws:3.3.6,com.amazonaws:aws-java-sdk-bundle:1.12.776 pyspark-shell"
```


