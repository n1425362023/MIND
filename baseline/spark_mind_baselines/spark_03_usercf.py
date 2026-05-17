# coding: utf-8
from pyspark.sql.functions import col, sum as spark_sum
from spark_common import (
    create_spark, log, build_train_positive, build_dev_candidates,
    explode_dev_history, evaluate_scored_candidates, DEFAULT_OUTPUT_BASE
)


def main():
    spark = create_spark("MIND Baseline 03 UserCF")
    output_base = DEFAULT_OUTPUT_BASE + "/03_usercf"

    positive = build_train_positive(spark)
    dev, candidates = build_dev_candidates(spark)

    log("Build dev history")
    history = explode_dev_history(dev)

    log("Find similar training users by shared clicked news")
    # similar user score = number of overlapped clicked/history news
    similar_users = history.join(
        positive.withColumnRenamed("user_id", "train_user_id")
                .withColumnRenamed("news_id", "history_news_id"),
        on="history_news_id",
        how="inner"
    ).groupBy("impression_id", "train_user_id") \
     .count() \
     .withColumnRenamed("count", "user_sim")

    print("similar user rows:", similar_users.count(), flush=True)

    log("Score candidates by similar users' clicks")

    candidate = candidates.select(
        "impression_id",
        "news_id",
        "label"
    )

    train_click = positive.withColumnRenamed("user_id", "train_user_id")

    scored_pairs = similar_users.join(
        train_click,
        on="train_user_id",
        how="inner"
    ).join(
        candidate,
        on=["impression_id", "news_id"],
        how="inner"
    )

    scores = scored_pairs.groupBy("impression_id", "news_id", "label") \
        .agg(spark_sum("user_sim").alias("score")) \
        .select("impression_id", "news_id", "label", "score")

    # 补齐没有分数的候选，score=0
    scores = candidate.join(
        scores.withColumnRenamed("score", "cf_score"),
        on=["impression_id", "news_id", "label"],
        how="left"
    ).fillna({"cf_score": 0.0}) \
     .withColumnRenamed("cf_score", "score")

    log("Save scored candidates")
    scores.coalesce(1).write.mode("overwrite").option("header", True).csv(
        output_base + "/scored_candidates"
    )

    evaluate_scored_candidates(scores, output_base + "/metrics", "User-CF")

    spark.stop()


if __name__ == "__main__":
    main()
