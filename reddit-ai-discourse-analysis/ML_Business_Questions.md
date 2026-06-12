# ML Business Questions and Findings

Project: DSAN6000 Reddit Analysis  
Team: 12 
Dataset: Reddit comments/submissions (filtered to AI/tech subreddits), stored in `s3://<net-id>-dsan6000-datasets/project/...`

---

## Question 1: Can we predict which comments will receive high engagement?

Analysis Type: ML (binary classification)

Business value: Surface content likely to gain traction; guide curation and moderation focus.

Technical approach:
- Data:
  - Inputs from NLP preprocessing in `code/nlp/preprocess.py` written to `s3a://<net-id>-dsan6000-datasets/project/nlp/preprocessed/comments/`.
  - Feature set produced by `code/ml/feature_engineering.py` → `s3a://<net-id>-dsan6000-datasets/project/ml/features/comments/`.
- Features (see `feature_engineering.py`):
  - TF‑IDF vector over `tokens_clean`.
  - Simple text stats: `token_len`, `clean_text_len`.
- Label:
  - High engagement = 1 if `score >= 10`, else 0 (configurable via `--score-threshold`).
- Model and training (see `train_classifier.py`):
  - Spark ML RandomForestClassifier (defaults tuned for speed: trees≈50, depth≈10, subsampling≈0.7, feature subset=sqrt).
  - Cluster run via `uv run python -m code.ml.train_classifier <net-id> --data-type comments --master spark://<master-ip>:7077`.
  - Results written to:
    - Metrics: `s3a://<net-id>-dsan6000-datasets/project/ml/results/comments/metrics/`
    - Confusion: `s3a://<net-id>-dsan6000-datasets/project/ml/results/comments/confusion/`
- Visualization:
  - Local sync + plotting with `ml_plots.py` → `ml_insights.png`.

Results (from `classifiermetrics.png`):
- AUC ≈ 0.59
- Accuracy ≈ 0.90
- F1 ≈ 0.86
- Confusion matrix shows most predictions concentrated in a single class, indicating class imbalance and a conservative decision boundary.

Figure: classifier metrics and confusion matrix

![Classifier metrics](./classifiermetrics.png)

Commentary:
- The ROC AUC (~0.59) indicates limited ranking power beyond chance, consistent with a highly imbalanced label where the majority class dominates.
- Accuracy and F1 are high largely because the model predicts the majority class correctly; per‑class precision/recall would clarify minority performance.
- The confusion matrix shows predictions collapsed into a single column (one predicted class), reinforcing that class weighting/thresholding is needed.
- Action: introduce `classWeightCol` or re‑balance the training set; sweep the decision threshold (PR/ROC curves) and report macro‑averaged metrics.

Interpretation:
- The high accuracy and F1 together with modest AUC suggest the dataset is imbalanced and the model is strong at identifying the majority class but only moderately discriminative overall.
- For business use, the current model can act as a coarse filter, but recall/precision by class should be reported to ensure we aren’t missing many high‑engagement items.

Next steps (short‑term improvements):
- Balance the classes (downsample majority, or use `classWeightCol`) and report per‑class precision/recall.
- Add richer features (e.g., subreddit, hour‑of‑day, author history) and calibrate probabilities.
- Log top TF‑IDF terms via feature importance (export vocabulary indices to human‑readable terms) to explain drivers.

---

## Question 2: Can we map comments to discussion topics and train a topic classifier?

Analysis Type: ML (multi‑class classification; experimental)

Business value: Route content by topic, enable topic‑specific dashboards and targeted interventions.

Technical approach:
- Topic discovery (`code/nlp/topic_modeling.py`):
  - LDA runs on preprocessed text; outputs:
    - Topic summaries: `s3a://<net-id>-dsan6000-datasets/project/nlp/topics/comments/{parquet|parquets}/`
    - (Preferred) Document topics: `s3a://<net-id>-dsan6000-datasets/project/nlp/doc_topics/comments/parquet/` with `id` and `topicDistribution`.
- Topic labeling for training (`code/ml/train_classifier.py`, two modes):
  1) Recommended: use `doc_topics` to derive the dominant topic per document (true multi‑class labels).
  2) Heuristic: derive labels by weighted overlap of document tokens with topic keywords from the topic summaries (fallback when `doc_topics` is unavailable).
- Features: same TF‑IDF + text stats from `feature_engineering.py`.
- Outputs: metrics, confusion matrix, and a saved RF model under `s3a://<net-id>-dsan6000-datasets/project/ml/...`.

Current status:
- Initial heuristic labeling produced sparse overlaps in our run, yielding few labeled rows and a degenerate confusion matrix. This indicates summary terms did not sufficiently match tokenized text at scale.

Plan to productionize:
1) Prefer `doc_topics` labels from LDA (dominant topic via argmax of `topicDistribution`) to guarantee multi‑class labels.
2) If heuristic labeling is required, re‑run LDA with:
   - Lower minDF (include more common terms),
   - Larger k if needed,
   - Normalize/case‑fold/strip punctuation consistently across topic terms and tokens.
3) Report k×k confusion matrix and macro/micro F1 for a reliable multi‑class assessment.

---

## Question 3: How do distinct user archetypes shape the quality and controversy of AI discussions?

Analysis Type: ML (Unsupervised / Clustering)

Business Value:
In assessing market reception of AI, aggregate metrics are misleading because they treat all users as equal. A negative comment from a leading expert impacts brand trust differently than spam from a bot. By segmenting users into behavioral archetypes, organizations can:

- **Separate Signal from Noise:** Filter out automated traffic to measure genuine human sentiment.
- **Identify Influence Nodes:** Locate the small minority of users who actually drive technical consensus.
- **Contextualize Controversy:** Determine if polarization is widespread or driven by a group of professional debaters.

Technical Approach:
- Data: Aggregated user history from AI-focused subreddits.
- Feature Engineering: Constructed multidimensional user vectors based on:
  - **Activity Volume:** Total comments.
  - **Credits:** Average score (community trust).
  - **Effort:** Average text length (not necessaraily but proxy for technical depth).
  - **Conflict Index:** Controversiality rate and subreddit diversity.
- Modeling:
  - Applied Z-Score Standardization to normalize disparate scales.
  - Utilized Spark MLlib K-Means Clustering (k=5) to isolate hidden behavioral patterns.

Results:
The model successfully disentangled the community into five distinct strata, defined by specific statistical outliers:

- **Automated Agents(The Noise):**
  - *Key Stat:* +550 SD in comment volume and +14 SD in unique subreddits.
  - *Finding:* The smagnitude of activity and breadth proves these are highly suspicious (news bots, aggregators). They inflate volume metrics.

- **Experts (The Signal):**
  - *Key Stat:* +10 SD in Average Score.
  - *Finding:* A rare segment (<1%) that posts infrequently but garners massive community approval. These can be seen as some technical trust.

- **Technical Educators (The Depth):**
  - *Key Stat:* +2.1 SD in Comment Length.
  - *Finding:* Users who invest significant effort in long-form explanations, anchoring the community's educational value.

- **Critics:**
  - *Key Stat:* +1.2 SD in Controversiality.
  - *Finding:* Users defined by polarized engagement across diverse subreddits. This confirms that "toxicity" is a specific behavioral mode, not a general community trait.

- **Normal people (The Baseline):**
  - *Key Stat:* Near Zero Z-Scores.
  - *Finding:* The "Silent Majority" who consume content but exert minimal influence on the direction of discourse.

Figure: User Persona Feature Distributions

![User Personas](./data/plots/ml_ai_personas_plot.png)

Business Insights:
The clustering reveals that the AI ecosystem is a hierarchy where influence is highly concentrated. Three key strategic insights emerge:

1. **Engagement Metrics could be Heavily Inflated:** The discovery of the "Automated Agent" cluster (+550 SD volume) proves that raw "Discussion Volume" might be a flawed metric for measuring market interest. Organizations must try and learn how to filter them out to avoid mistaking bot activity for human hype.

2. **"Micro-Elite":** The  "Educator" clusters represent less than 5% of the user base but generate the vast majority of high-value content. For AI adoption strategies, winning over this technical elite is more critical than broad marketing.

3. **Controversy:** Polarization is concentrated in the specific "Critic" cluster. This suggests that the general public is not inherently hostile toward AI; rather, pushback is being driven by a vocal minority of activists. Companies should not mistake high controversiality metrics for broad consumer rejection.

---

## Reproducibility (commands)

On the master node:
```bash
# Environment
cd ~/spark-cluster
source cluster-ips.txt
export NET_ID="<your-net-id>"

# 1) NLP preprocessing (if needed)
uv run python -m code.nlp.preprocess "$NET_ID" --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"

# 2) Feature engineering
uv run python -m code.ml.feature_engineering "$NET_ID" --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"

# 3a) High‑engagement classifier (binary)
uv run python -m code.ml.train_classifier "$NET_ID" \
  --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"

# 3b) Topic classifier (preferred labels from doc_topics)
uv run python -m code.nlp.topic_modeling "$NET_ID" \
  --data-type comments --k 12 --max-iter 20 --master "spark://$MASTER_PRIVATE_IP:7077"
uv run python -m code.ml.train_classifier "$NET_ID" \
  --data-type comments --master "spark://$MASTER_PRIVATE_IP:7077"
```

Local plotting:
```bash
NET_ID="<your-net-id>"
aws s3 sync s3://$NET_ID-dsan6000-datasets/project/ml/results/comments/ ./data/csv/ml/results/comments/ --delete
python3 ml_plots.py   # writes ml_insights.png
```

---

## Summary
- We built a scalable binary classifier for high‑engagement prediction with solid Accuracy/F1 and modest AUC; addressing imbalance and expanding features should lift AUC and minority‑class recall.
- A robust multi‑class topic classifier requires per‑document labels (`doc_topics`). Using those labels will yield a true k×k confusion matrix and actionable topic predictions at scale. 

