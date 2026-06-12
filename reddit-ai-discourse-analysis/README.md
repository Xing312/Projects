# Distributed Reddit NLP Analytics

Large-scale NLP and forecasting analysis of Reddit AI discourse using PySpark on AWS, covering topic modeling and discussion trend detection across a 13-month archive.

## Overview

**Research question:** What drives engagement, sentiment, and emerging discussion patterns in AI communities on Reddit?

The pipeline processes Reddit comments and submissions across 100+ AI-focused subreddits (r/MachineLearning, r/ChatGPT, r/LocalLLaMA, r/AIEthics, etc.) using distributed Spark jobs on AWS. Analysis spans EDA, NLP, and ML.

## Key Results

**EDA**
- r/technology, r/CharacterAI, and r/ChatGPT lead in activity volume
- Posts with URLs score ~2× higher; comment count is the strongest predictor of score
- Peak engagement: Tuesday–Friday, 11:00–14:00 UTC; activity climbed steadily into May 2024

**NLP**
- Generative AI terminology dominates across all communities; consumer-facing subreddits skew positive, AGI/safety communities skew negative
- AI + geopolitics and company-specific threads show the highest sentiment polarization

**ML**
- Topic modeling surfaced 6 user discussion archetypes (practical, technical, societal, enthusiast, product-critical, creative)
- Random Forest engagement predictor trained on subreddit metadata and timing features; identified class imbalance as key limitation

## Tech Stack

| Layer | Tools |
|---|---|
| Compute | PySpark on AWS EC2 cluster |
| Storage | Amazon S3 (data lake) |
| Optimization | Partition tuning, skew mitigation |
| NLP | VADER sentiment, LDA topic modeling |
| ML | PySpark MLlib (Random Forest, K-Means) |
| Reporting | Quarto (rendered to GitHub Pages) |

## Repository Structure

```
reddit-ai-discourse-analysis/
├── code/
│   ├── eda/        PySpark scripts for exploratory analysis
│   ├── nlp/        Sentiment analysis, topic modeling, word frequency
│   └── ml/         Feature engineering, clustering, classification
├── website-source/ Quarto source files
└── docs/           Rendered website (GitHub Pages)
```

---

> **Group project** — completed as part of Georgetown DSAN 6000 (Fall 2025) with a team of 4.
