# coding: utf-8
"""
spark_preprocess_mind.py
用 Spark 负责 MIND 预处理，输出给本地 PyTorch 训练脚本使用。

本机运行：
spark-submit spark_preprocess_mind.py \
  --train_news dataset/MINDsmall_train/news.tsv \
  --train_behaviors dataset/MINDsmall_train/behaviors.tsv \
  --dev_news dataset/MINDsmall_dev/news.tsv \
  --dev_behaviors dataset/MINDsmall_dev/behaviors.tsv \
  --output output_spark_preprocess

集群运行：
spark-submit --master spark://node1:7077 spark_preprocess_mind.py \
  --train_news hdfs:///mind/raw/train/news.tsv \
  --train_behaviors hdfs:///mind/raw/train/behaviors.tsv \
  --dev_news hdfs:///mind/raw/dev/news.tsv \
  --dev_behaviors hdfs:///mind/raw/dev/behaviors.tsv \
  --output hdfs:///mind/output/preprocess_for_pytorch

如果输出到 HDFS：
hdfs dfs -get /mind/output/preprocess_for_pytorch ./output_spark_preprocess
"""
import argparse
import json
import math
import re
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, split, explode, regexp_extract


def tokenize(text):
    if text is None:
        return []
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip().split()


def pad_or_truncate(ids, max_len):
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [0] * (max_len - len(ids))


def parse_impressions(impressions):
    positives, negatives = [], []
    for item in str(impressions or "").split():
        if "-" not in item:
            continue
        nid, label = item.rsplit("-", 1)
        if label == "1":
            positives.append(nid)
        elif label == "0":
            negatives.append(nid)
    return positives, negatives


def parse_history(history, news2idx, max_history_len):
    if history is None or str(history).strip() == "":
        return [0] * max_history_len
    ids = [news2idx.get(nid, 1) for nid in str(history).strip().split()]
    ids = ids[-max_history_len:]
    return [0] * (max_history_len - len(ids)) + ids


def encode_title(title, word2idx, max_title_len):
    ids = [word2idx.get(w, 1) for w in tokenize(title)]
    return pad_or_truncate(ids, max_title_len)


def make_spark(app_name, master=None, shuffle_partitions=8):
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    spark = builder \
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions)) \
        .config("spark.default.parallelism", str(shuffle_partitions)) \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_news(spark, path):
    cols = ["news_id", "category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities"]
    df = spark.read.option("sep", "\t").csv(path)
    return df.toDF(*cols).fillna({"title": "", "category": "unknown", "subcategory": "unknown"})


def read_behaviors(spark, path):
    cols = ["impression_id", "user_id", "time", "history", "impressions"]
    df = spark.read.option("sep", "\t").csv(path)
    return df.toDF(*cols).fillna({"history": "", "impressions": ""})


def save_json_dir(spark, obj, path):
    spark.sparkContext.parallelize([json.dumps(obj, ensure_ascii=False)], 1).saveAsTextFile(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_news", default="dataset/MINDsmall_train/news.tsv")
    parser.add_argument("--train_behaviors", default="dataset/MINDsmall_train/behaviors.tsv")
    parser.add_argument("--dev_news", default="dataset/MINDsmall_dev/news.tsv")
    parser.add_argument("--dev_behaviors", default="dataset/MINDsmall_dev/behaviors.tsv")
    parser.add_argument("--output", default="output_spark_preprocess")
    parser.add_argument("--master", default=None)
    parser.add_argument("--max_title_len", type=int, default=30)
    parser.add_argument("--max_history_len", type=int, default=50)
    parser.add_argument("--vocab_size", type=int, default=50000)
    parser.add_argument("--min_word_freq", type=int, default=2)
    parser.add_argument("--max_eval_samples", type=int, default=5000)
    parser.add_argument("--shuffle_partitions", type=int, default=8)
    args = parser.parse_args()

    spark = make_spark("MIND Spark Preprocess For PyTorch", args.master, args.shuffle_partitions)
    sc = spark.sparkContext

    output = args.output.rstrip("/")

    print("[Spark] Reading files...", flush=True)
    train_news = read_news(spark, args.train_news).cache()
    dev_news = read_news(spark, args.dev_news).cache()
    train_behaviors = read_behaviors(spark, args.train_behaviors).cache()
    dev_behaviors = read_behaviors(spark, args.dev_behaviors).cache()

    print("train_news:", train_news.count(), flush=True)
    print("dev_news:", dev_news.count(), flush=True)
    print("train_behaviors:", train_behaviors.count(), flush=True)
    print("dev_behaviors:", dev_behaviors.count(), flush=True)

    print("[Spark] Build vocab from train_news.title ...", flush=True)
    word_counts = train_news.select("title").rdd \
        .flatMap(lambda r: tokenize(r["title"])) \
        .map(lambda w: (w, 1)) \
        .reduceByKey(lambda a, b: a + b) \
        .filter(lambda x: x[1] >= args.min_word_freq) \
        .takeOrdered(args.vocab_size - 2, key=lambda x: -x[1])

    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in word_counts:
        word2idx[word] = len(word2idx)

    all_news = train_news.unionByName(dev_news).dropDuplicates(["news_id"]).cache()

    print("[Spark] Build category maps ...", flush=True)
    category2idx = {"<PAD>": 0, "<UNK>": 1}
    subcategory2idx = {"<PAD>": 0, "<UNK>": 1}
    for r in all_news.select("category").distinct().collect():
        c = r["category"]
        if c not in category2idx:
            category2idx[c] = len(category2idx)
    for r in all_news.select("subcategory").distinct().collect():
        s = r["subcategory"]
        if s not in subcategory2idx:
            subcategory2idx[s] = len(subcategory2idx)

    print("[Spark] Build user map ...", flush=True)
    user2idx = {"<PAD>": 0, "<UNK>": 1}
    for r in train_behaviors.select("user_id").distinct().collect():
        u = r["user_id"]
        if u not in user2idx:
            user2idx[u] = len(user2idx)

    print("[Spark] Count train clicks ...", flush=True)
    items = train_behaviors.select(explode(split(col("impressions"), " ")).alias("item"))
    click_df = items.select(
        regexp_extract(col("item"), r"(N\d+)-[01]", 1).alias("news_id"),
        regexp_extract(col("item"), r"N\d+-([01])", 1).alias("label")
    ).filter((col("news_id") != "") & (col("label") == "1"))

    click_rows = click_df.groupBy("news_id").count().collect()
    click_counter = {r["news_id"]: int(r["count"]) for r in click_rows}
    max_click = max(click_counter.values()) if click_counter else 1

    print("[Spark] Encode news features ...", flush=True)
    news_rows = all_news.select("news_id", "title", "category", "subcategory").collect()

    news2idx = {"<PAD>": 0, "<UNK>": 1}
    idx2news = ["<PAD>", "<UNK>"]

    feature_rows = [
        (0, "<PAD>", " ".join(["0"] * args.max_title_len), 0, 0, 0.0),
        (1, "<UNK>", " ".join(["1"] * args.max_title_len), 1, 1, 0.0),
    ]

    for r in news_rows:
        nid = r["news_id"]
        if nid in news2idx:
            continue
        idx = len(news2idx)
        news2idx[nid] = idx
        idx2news.append(nid)

        title_ids = encode_title(r["title"], word2idx, args.max_title_len)
        cidx = category2idx.get(r["category"], 1)
        sidx = subcategory2idx.get(r["subcategory"], 1)
        pop = math.log1p(click_counter.get(nid, 0)) / math.log1p(max_click)

        feature_rows.append((idx, nid, " ".join(map(str, title_ids)), int(cidx), int(sidx), float(pop)))

    features_df = spark.createDataFrame(
        feature_rows,
        ["news_idx", "news_id", "title_ids", "category_idx", "subcategory_idx", "popularity"]
    )
    features_df.coalesce(1).write.mode("overwrite").option("header", True).csv(output + "/news_features")

    print("[Spark] Build train samples ...", flush=True)
    bc_news2idx = sc.broadcast(news2idx)
    bc_user2idx = sc.broadcast(user2idx)
    max_history_len = args.max_history_len

    def train_row_to_json(row):
        news_map = bc_news2idx.value
        user_map = bc_user2idx.value
        user_idx = user_map.get(row["user_id"], 1)
        history = parse_history(row["history"], news_map, max_history_len)
        positives, negatives = parse_impressions(row["impressions"])
        if len(positives) == 0 or len(negatives) == 0:
            return []
        neg_idx = [news_map.get(nid, 1) for nid in negatives]
        out = []
        for pos in positives:
            out.append(json.dumps({
                "user": user_idx,
                "history": history,
                "positive": news_map.get(pos, 1),
                "negatives": neg_idx
            }, ensure_ascii=False))
        return out

    train_behaviors.rdd.flatMap(train_row_to_json).saveAsTextFile(output + "/train_samples")

    print("[Spark] Build dev samples ...", flush=True)
    def dev_row_to_json(row):
        news_map = bc_news2idx.value
        user_map = bc_user2idx.value
        user_idx = user_map.get(row["user_id"], 1)
        history = parse_history(row["history"], news_map, max_history_len)
        candidate_idx, labels = [], []
        for item in str(row["impressions"] or "").split():
            if "-" not in item:
                continue
            nid, label = item.rsplit("-", 1)
            candidate_idx.append(news_map.get(nid, 1))
            labels.append(int(label))
        if len(candidate_idx) <= 1 or sum(labels) == 0:
            return None
        return json.dumps({
            "user": user_idx,
            "history": history,
            "candidate": candidate_idx,
            "labels": labels
        }, ensure_ascii=False)

    dev_rdd = dev_behaviors.rdd.map(dev_row_to_json).filter(lambda x: x is not None)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        dev_list = dev_rdd.take(args.max_eval_samples)
        sc.parallelize(dev_list, 1).saveAsTextFile(output + "/dev_samples")
    else:
        dev_rdd.saveAsTextFile(output + "/dev_samples")

    metadata = {
        "max_title_len": args.max_title_len,
        "max_history_len": args.max_history_len,
        "vocab_size": len(word2idx),
        "category_size": len(category2idx),
        "subcategory_size": len(subcategory2idx),
        "user_size": len(user2idx),
        "news_size": len(news2idx),
        "word2idx": word2idx,
        "category2idx": category2idx,
        "subcategory2idx": subcategory2idx,
        "user2idx": user2idx,
        "news2idx": news2idx,
        "idx2news": idx2news
    }
    save_json_dir(spark, metadata, output + "/metadata")

    print("[Spark] Finished preprocessing.", flush=True)
    print("Output:", output, flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
