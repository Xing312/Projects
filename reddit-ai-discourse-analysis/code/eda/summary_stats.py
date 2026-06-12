#!/usr/bin/env python3
import argparse
from typing import List, Tuple
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F, types as T

def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.auth.IAMInstanceCredentialsProvider")
        .getOrCreate()
    )

def add_created_ts(df: DataFrame, ts_col: str = "created_utc") -> DataFrame:
    dtype = dict(df.dtypes).get(ts_col, "")
    ts = F.to_timestamp(F.from_unixtime(F.col(ts_col))) if dtype in ("int","bigint","long","short") \
         else F.col(ts_col).cast("timestamp")
    return df.withColumn("created_ts", ts).withColumn("year_month", F.date_format("created_ts", "yyyy-MM"))

def numeric_cols(df: DataFrame) -> List[str]:
    num_types = {"tinyint","smallint","int","bigint","float","double","decimal","long","short"}
    return [c for c, t in df.dtypes if t.lower() in num_types]

def write_csv(df: DataFrame, out_path: str) -> None:
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(out_path)

def null_counts(df: DataFrame) -> DataFrame:
    total = df.count()
    exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    row = df.agg(*exprs)
    tall = row.select(
        F.explode(
            F.map_from_arrays(
                F.array([F.lit(c) for c in df.columns]),
                F.array([F.col(c) for c in df.columns]),
            )
        ).alias("key", "value")  # explode(map) => 2 columns
    )
    return tall.select(
        F.col("key").alias("column"),
        F.col("value").cast("long").alias("null_count"),
        (F.col("value") / F.lit(total)).alias("null_pct"),
    )

def approx_q(df: DataFrame, col: str, probs=(0.25,0.5,0.75), relerr=0.01) -> Tuple[float,float,float]:
    qs = df.approxQuantile(col, list(probs), relerr)
    if not qs or len(qs) < 3:
        return (None, None, None)
    return tuple(float(x) if x is not None else None for x in qs)  # type: ignore[return-value]

def numeric_summary(df: DataFrame) -> DataFrame:
    cols = numeric_cols(df)
    schema = T.StructType([
        T.StructField("column", T.StringType(), False),
        T.StructField("stat", T.StringType(), False),
        T.StructField("value", T.DoubleType(), True),
    ])
    rows = []
    for c in cols:
        agg = df.agg(
            F.count(c).alias("count"),
            F.mean(c).alias("mean"),
            F.stddev(c).alias("stddev"),
            F.min(c).alias("min"),
            F.max(c).alias("max"),
        ).first()
        q25, med, q75 = approx_q(df, c)
        rows += [
            (c, "count", float(agg["count"]) if agg["count"] is not None else None),
            (c, "mean", float(agg["mean"]) if agg["mean"] is not None else None),
            (c, "stddev", float(agg["stddev"]) if agg["stddev"] is not None else None),
            (c, "min", float(agg["min"]) if agg["min"] is not None else None),
            (c, "q25", q25), (c, "median", med), (c, "q75", q75),
            (c, "max", float(agg["max"]) if agg["max"] is not None else None),
        ]
    return df.sql_ctx.createDataFrame(rows, schema)

def textlen_summary(df: DataFrame, cols: List[str]) -> DataFrame:
    keep = [c for c in cols if c in df.columns]
    schema = T.StructType([
        T.StructField("column", T.StringType(), False),
        T.StructField("stat", T.StringType(), False),
        T.StructField("value", T.DoubleType(), True),
    ])
    rows = []
    for c in keep:
        s = df.select(F.length(F.col(c)).alias("len"))
        agg = s.agg(
            F.count("len").alias("count"),
            F.mean("len").alias("mean"),
            F.stddev("len").alias("stddev"),
            F.min("len").alias("min"),
            F.max("len").alias("max"),
        ).first()
        q25, med, q75 = approx_q(s, "len")
        rows += [
            (c, "count", float(agg["count"]) if agg["count"] is not None else None),
            (c, "mean", float(agg["mean"]) if agg["mean"] is not None else None),
            (c, "stddev", float(agg["stddev"]) if agg["stddev"] is not None else None),
            (c, "min", float(agg["min"]) if agg["min"] is not None else None),
            (c, "q25", q25), (c, "median", med), (c, "q75", q75),
            (c, "max", float(agg["max"]) if agg["max"] is not None else None),
        ]
    return df.sql_ctx.createDataFrame(rows, schema) if rows else df.sql_ctx.createDataFrame([], schema)

def overall_coverage(df: DataFrame) -> DataFrame:
    exprs = [
        F.count(F.lit(1)).alias("total_rows"),
        F.min("created_ts").alias("start_ts"),
        F.max("created_ts").alias("end_ts"),
    ]
    if "subreddit" in df.columns:
        exprs.append(F.approx_count_distinct("subreddit").alias("approx_distinct_subreddits"))
    if "author" in df.columns:
        exprs.append(F.approx_count_distinct("author").alias("approx_distinct_authors"))
    out = df.agg(*exprs).withColumn("start_date", F.to_date("start_ts")).withColumn("end_date", F.to_date("end_ts"))
    keep = ["total_rows", "start_ts", "end_ts", "start_date", "end_date"]
    if "approx_distinct_subreddits" in out.columns: keep.append("approx_distinct_subreddits")
    if "approx_distinct_authors" in out.columns: keep.append("approx_distinct_authors")
    return out.select(*keep)

def by_subreddit(df: DataFrame) -> DataFrame:
    if "subreddit" not in df.columns:
        return df.limit(0)
    nums = [c for c in ["score","num_comments","controversiality","gilded"] if c in df.columns]
    aggs = [F.count(F.lit(1)).alias("rows")]
    for c in nums:
        aggs += [F.mean(c).alias(f"{c}_mean"),
                 F.expr(f"percentile_approx({c}, 0.5, 10000)").alias(f"{c}_median")]
    for t in [t for t in ["body","title","selftext"] if t in df.columns]:
        aggs.append(F.mean(F.length(F.col(t))).alias(f"{t}_len_mean"))
    return df.groupBy("subreddit").agg(*aggs).orderBy(F.desc("rows"))

def monthly(df: DataFrame) -> DataFrame:
    return df.groupBy("year_month").agg(F.count(F.lit(1)).alias("rows")).orderBy("year_month")

def infer_text_cols(df: DataFrame, dataset: str) -> List[str]:
    return (["body"] if dataset == "comments" else [c for c in ["title","selftext"] if c in df.columns])

def main():
    p = argparse.ArgumentParser(description="Summary stats over filtered Reddit data (cluster-ready)")
    p.add_argument("--dataset", choices=["comments","submissions"], required=True, help="Which filtered dataset")
    p.add_argument("--in", dest="in_path", required=True, help="Input parquet path (s3a://...)")
    p.add_argument("--out", dest="out_dir", required=True, help="Output dir (s3a://...)")
    args = p.parse_args()

    spark = build_spark(f"Summary Stats - {args.dataset}")
    df = spark.read.parquet(args.in_path)
    df = add_created_ts(df)

    write_csv(overall_coverage(df), f"{args.out_dir}/overall")
    write_csv(null_counts(df), f"{args.out_dir}/nulls")
    write_csv(numeric_summary(df), f"{args.out_dir}/numeric_stats")
    write_csv(textlen_summary(df, infer_text_cols(df, args.dataset)), f"{args.out_dir}/textlen_stats")
    write_csv(by_subreddit(df), f"{args.out_dir}/by_subreddit")
    write_csv(monthly(df), f"{args.out_dir}/monthly_counts")

    spark.stop()

if __name__ == "__main__":
    main()