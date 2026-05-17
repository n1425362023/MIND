# coding: utf-8
import math
from collections import defaultdict

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, split, explode, regexp_extract, lit, count, desc, coalesce
)
from pyspark.sql.types import DoubleType
from pyspark.sql import functions as F


TRAIN_NEWS_PATH = "hdfs:///mind/raw/train/news.tsv"
TRAIN_BEHAVIORS_PATH = "hdfs:///mind/raw/train/behaviors.tsv"
DEV_BEHAVIORS_PATH = "hdfs:///mind/raw/dev/behaviors.tsv"

DEFAULT_OUTPUT_BASE = "hdfs:///mind/output/spark_baseline_split"

# 为了在虚拟机上可接受，默认抽样。
# 想跑更多，直接改大；想全量，可把 limit 相关代码删掉。
SAMPLE_TRAIN_BEHAVIORS = 30000
SAMPLE_DEV_BEHAVIORS = 5000

SHUFFLE_PARTITIONS = 4


def create_spark(app_name):
    spark = SparkSession.builder \
        .appName(app_name) \
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS)) \
        .config("spark.default.parallelism", str(SHUFFLE_PARTITIONS)) \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def log(msg):
    print("\n========== " + msg + " ==========\n", flush=True)


def read_news(spark):
    news = spark.read.option("sep", "\t").csv(TRAIN_NEWS_PATH)
    return news.toDF(
        "news_id",
        "category",
        "subcategory",
        "title",
        "abstract",
        "url",
        "title_entities",
        "abstract_entities"
    )


def read_behaviors(spark, path, sample_num=None):
    df = spark.read.option("sep", "\t").csv(path)
    df = df.toDF(
        "impression_id",
        "user_id",
        "time",
        "history",
        "impressions"
    )
    if sample_num is not None:
        df = df.limit(sample_num)
    return df


def build_train_positive(spark):
    log("Build train positive interactions")

    behaviors = read_behaviors(
        spark,
        TRAIN_BEHAVIORS_PATH,
        SAMPLE_TRAIN_BEHAVIORS
    ).cache()

    print("sample train behaviors:", behaviors.count(), flush=True)

    items = behaviors.select(
        "user_id",
        explode(split(col("impressions"), " ")).alias("item")
    )

    interactions = items.select(
        col("user_id"),
        regexp_extract(col("item"), r"(N\d+)-[01]", 1).alias("news_id"),
        regexp_extract(col("item"), r"N\d+-([01])", 1).cast("int").alias("label")
    ).filter(col("news_id") != "")

    positive = interactions.filter(col("label") == 1) \
        .select("user_id", "news_id") \
        .dropDuplicates() \
        .repartition(SHUFFLE_PARTITIONS) \
        .cache()

    print("positive interactions:", positive.count(), flush=True)

    return positive


def build_dev_candidates(spark):
    log("Build official dev ranking candidates")

    dev = read_behaviors(
        spark,
        DEV_BEHAVIORS_PATH,
        SAMPLE_DEV_BEHAVIORS
    ).cache()

    print("sample dev behaviors:", dev.count(), flush=True)

    candidates = dev.select(
        "impression_id",
        "user_id",
        "history",
        explode(split(col("impressions"), " ")).alias("item")
    ).select(
        "impression_id",
        "user_id",
        "history",
        regexp_extract(col("item"), r"(N\d+)-[01]", 1).alias("news_id"),
        regexp_extract(col("item"), r"N\d+-([01])", 1).cast("int").alias("label")
    ).filter(col("news_id") != "")

    return dev, candidates


def explode_dev_history(dev):
    history = dev.select(
        "impression_id",
        "user_id",
        explode(split(col("history"), " ")).alias("history_news_id")
    ).filter(col("history_news_id") != "")
    return history


def auc_score(labels, scores):
    pos = []
    neg = []
    for y, s in zip(labels, scores):
        if y == 1:
            pos.append(s)
        else:
            neg.append(s)
    if len(pos) == 0 or len(neg) == 0:
        return None

    total = 0
    correct = 0.0
    for p in pos:
        for n in neg:
            total += 1
            if p > n:
                correct += 1.0
            elif p == n:
                correct += 0.5

    return correct / total if total > 0 else None


def mrr_score(labels, scores):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    for rank, idx in enumerate(order, start=1):
        if labels[idx] == 1:
            return 1.0 / rank
    return 0.0


def dcg_score(labels, scores, k):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    dcg = 0.0
    for rank, idx in enumerate(order, start=1):
        if labels[idx] == 1:
            dcg += 1.0 / math.log2(rank + 1)
    return dcg


def ndcg_score(labels, scores, k):
    ideal_scores = labels[:]
    ideal = dcg_score(labels, ideal_scores, k)
    if ideal == 0:
        return 0.0
    return dcg_score(labels, scores, k) / ideal


def evaluate_scored_candidates(scored_df, output_path, model_name):
    """
    scored_df columns:
    impression_id, news_id, label, score
    """
    log("Collect scored candidates and evaluate")

    rows = scored_df.select(
        "impression_id", "news_id", "label", "score"
    ).collect()

    group = defaultdict(lambda: {"labels": [], "scores": []})

    for r in rows:
        group[r["impression_id"]]["labels"].append(int(r["label"]))
        group[r["impression_id"]]["scores"].append(float(r["score"] or 0.0))

    aucs = []
    mrrs = []
    ndcg5s = []
    ndcg10s = []

    for _, obj in group.items():
        labels = obj["labels"]
        scores = obj["scores"]

        if len(labels) <= 1 or sum(labels) == 0:
            continue

        auc = auc_score(labels, scores)
        if auc is not None:
            aucs.append(auc)

        mrrs.append(mrr_score(labels, scores))
        ndcg5s.append(ndcg_score(labels, scores, 5))
        ndcg10s.append(ndcg_score(labels, scores, 10))

    def mean(x):
        return float(sum(x) / len(x)) if len(x) > 0 else 0.0

    result = [(
        model_name,
        mean(aucs),
        mean(mrrs),
        mean(ndcg5s),
        mean(ndcg10s),
        len(group)
    )]

    spark = scored_df.sparkSession
    result_df = spark.createDataFrame(
        result,
        ["model", "AUC", "MRR", "nDCG@5", "nDCG@10", "eval_impressions"]
    )

    result_df.coalesce(1).write.mode("overwrite").option("header", True).csv(output_path)

    print("===== Evaluation Result =====", flush=True)
    result_df.show(truncate=False)
    print("Saved metrics to:", output_path, flush=True)

    return result_df
