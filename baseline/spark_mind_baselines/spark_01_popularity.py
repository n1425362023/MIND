# coding: utf-8
from pyspark.sql.functions import col, lit
from spark_common import (
    create_spark, log, read_news, build_train_positive, build_dev_candidates,
    evaluate_scored_candidates, DEFAULT_OUTPUT_BASE
)


def main():
    spark = create_spark("MIND Baseline 01 Popularity")

    output_base = DEFAULT_OUTPUT_BASE + "/01_popularity"

    positive = build_train_positive(spark)
    dev, candidates = build_dev_candidates(spark)

    log("Train popularity model")
    popularity = positive.groupBy("news_id").count() \
        .withColumnRenamed("count", "click_count")

    scored = candidates.join(popularity, on="news_id", how="left") \
        .fillna({"click_count": 0}) \
        .withColumn("score", col("click_count").cast("double")) \
        .select("impression_id", "news_id", "label", "score")

    log("Save scored candidates")
    scored.coalesce(1).write.mode("overwrite").option("header", True).csv(
        output_base + "/scored_candidates"
    )

    evaluate_scored_candidates(
        scored,
        output_base + "/metrics",
        "Popularity"
    )

    spark.stop()


if __name__ == "__main__":
    main()
