#!/usr/bin/env python3
"""
Generate NLP sentiment insights plots from local CSV outputs.
Inputs (expected):
  data/csv/nlp/sentiment/comments/by_subreddit_date/csv/*.csv
Outputs:
  nlp_sentiment_insights.png  (top-level)
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import List

import pandas as pd
import matplotlib.pyplot as plt


def load_sentiment_by_subreddit_date(csv_dir: Path) -> pd.DataFrame:
    files = sorted(csv_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under: {csv_dir}")
    frames: List[pd.DataFrame] = []
    for f in files:
        df = pd.read_csv(f)
        # Expect columns: subreddit, date, avg_sentiment
        # Normalize column names just in case
        df.columns = [c.strip() for c in df.columns]
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["subreddit", "date"])
    return out


def make_plots(df: pd.DataFrame, out_path: Path) -> None:
    # Compute average sentiment by subreddit
    by_sub = df.groupby("subreddit", as_index=False)["avg_sentiment"].mean()
    by_sub = by_sub.dropna(subset=["avg_sentiment"])
    # Top 10 positive / bottom 10 negative
    top10 = by_sub.sort_values("avg_sentiment", ascending=False).head(10)
    bottom10 = by_sub.sort_values("avg_sentiment", ascending=True).head(10)

    # Choose top 5 subreddits by number of observations for trend plot
    counts = df.groupby("subreddit")["avg_sentiment"].count().sort_values(ascending=False)
    top5_names = list(counts.head(5).index)

    # Monthly trend for top 5 subreddits
    df_month = (
        df.assign(month=df["date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["subreddit", "month"], as_index=False)["avg_sentiment"].mean()
    )
    df_month = df_month[df_month["subreddit"].isin(top5_names)]

    # Plot
    plt.figure(figsize=(14, 6))

    # Left: bar chart of top/bottom sentiment
    ax1 = plt.subplot(1, 2, 1)
    bars_top = top10.sort_values("avg_sentiment")
    bars_bottom = bottom10.sort_values("avg_sentiment")
    # Stack top and bottom vertically with spacing
    all_bars = pd.concat([bars_bottom, bars_top], ignore_index=True)
    ax1.barh(all_bars["subreddit"], all_bars["avg_sentiment"], color=["#d95f02"] * len(bars_bottom) + ["#1b9e77"] * len(bars_top))
    ax1.set_title("Avg Sentiment by Subreddit (Bottom 10 vs Top 10)")
    ax1.set_xlabel("Average Sentiment (-1 to 1)")
    ax1.axvline(0, color="k", linewidth=0.8)

    # Right: monthly sentiment trends for top 5 subreddits
    ax2 = plt.subplot(1, 2, 2)
    for name in top5_names:
        subset = df_month[df_month["subreddit"] == name].sort_values("month")
        ax2.plot(subset["month"], subset["avg_sentiment"], marker="o", label=name)
    ax2.set_title("Monthly Avg Sentiment Trends (Top 5 by volume)")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Average Sentiment")
    ax2.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax2.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> int:
    csv_dir = Path("data/csv/nlp/sentiment/comments/by_subreddit_date/csv")
    out_path = Path("nlp_sentiment_insights.png")
    df = load_sentiment_by_subreddit_date(csv_dir)
    make_plots(df, out_path)
    print(f"Wrote plot to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


