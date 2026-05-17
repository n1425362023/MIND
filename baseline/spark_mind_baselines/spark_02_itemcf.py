# coding: utf-8
from pyspark.sql.functions import col, sqrt, sum as spark_sum
from spark_common import (
    create_spark, log, build_train_positive, build_dev_candidates,
    explode_dev_history, evaluate_scored_candidates, DEFAULT_OUTPUT_BASE
)


def main():
    spark = create_spark("MIND Baseline 02 ItemCF")
    output_base = DEFAULT_OUTPUT_BASE + "/02_itemcf"

    positive = build_train_positive(spark)
    dev, candidates = build_dev_candidates(spark)

    log("Build item popularity for cosine normalization")
    item_pop = positive.groupBy("news_id").count() \
        .withColumnRenamed("news_id", "item_i") \
        .withColumnRenamed("count", "pop_i")

    item_pop_j = item_pop.withColumnRenamed("item_i", "item_j") \
        .withColumnRenamed("pop_i", "pop_j")

    log("Build item-item co-click pairs")
    p1 = positive.select(
        col("user_id").alias("u"),
        col("news_id").alias("item_i")
    )
    p2 = positive.select(
        col("user_id").alias("u"),
        col("news_id").alias("item_j")
    )

    cooc = p1.join(p2, on="u") \
        .filter(col("item_i") != col("item_j")) \
        .groupBy("item_i", "item_j").count() \
        .withColumnRenamed("count", "co_count")

    sim = cooc.join(item_pop, on="item_i", how="left") \
        .join(item_pop_j, on="item_j", how="left") \
        .withColumn(
            "sim",
            col("co_count") / (sqrt(col("pop_i")) * sqrt(col("pop_j")) + 1e-8)
        ) \
        .select("item_i", "item_j", "sim") \
        .cache()

    print("item similarity pairs:", sim.count(), flush=True)

    log("Score dev candidates by summing similarity with user history")

    history = explode_dev_history(dev)

    candidate_pairs = candidates.select(
        "impression_id",
        "news_id",
        "label"
    ).withColumnRenamed("news_id", "item_j")

    joined = candidate_pairs.join(
        history.select("impression_id", col("history_news_id").alias("item_i")),
        on="impression_id",
        how="left"
    ).join(
        sim,
        on=["item_i", "item_j"],
        how="left"
    )

    scores = joined.groupBy("impression_id", "item_j", "label") \
        .agg(spark_sum("sim").alias("score")) \
        .fillna({"score": 0.0}) \
        .withColumnRenamed("item_j", "news_id") \
        .select("impression_id", "news_id", "label", "score")

    log("Save scored candidates")
    scores.coalesce(1).write.mode("overwrite").option("header", True).csv(
        output_base + "/scored_candidates"
    )

    evaluate_scored_candidates(scores, output_base + "/metrics", "Item-CF")

    spark.stop()


if __name__ == "__main__":
    main()
