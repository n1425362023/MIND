# coding: utf-8
from pyspark.sql.functions import col, lit
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from spark_common import (
    create_spark, log, build_train_positive, build_dev_candidates,
    evaluate_scored_candidates, DEFAULT_OUTPUT_BASE
)


def main():
    spark = create_spark("MIND Baseline 04 Spark ALS")
    output_base = DEFAULT_OUTPUT_BASE + "/04_als"

    positive = build_train_positive(spark)
    dev, candidates = build_dev_candidates(spark)

    log("Index user_id and news_id")

    user_indexer = StringIndexer(
        inputCol="user_id",
        outputCol="user_index",
        handleInvalid="skip"
    )

    item_indexer = StringIndexer(
        inputCol="news_id",
        outputCol="news_index",
        handleInvalid="skip"
    )

    user_model = user_indexer.fit(positive)
    indexed = user_model.transform(positive)

    item_model = item_indexer.fit(indexed)
    indexed = item_model.transform(indexed)

    ratings = indexed.select(
        "user_id",
        "news_id",
        col("user_index").cast("int"),
        col("news_index").cast("int")
    ).withColumn("rating", lit(1.0)).cache()

    print("ratings:", ratings.count(), flush=True)

    log("Train Spark MLlib ALS")

    als = ALS(
        userCol="user_index",
        itemCol="news_index",
        ratingCol="rating",
        implicitPrefs=True,
        rank=10,
        maxIter=3,
        regParam=0.1,
        alpha=10.0,
        coldStartStrategy="drop",
        nonnegative=True
    )

    model = als.fit(ratings)

    log("Prepare dev candidate pairs for ALS scoring")

    # ALS transform 需要 user_index/news_index。
    # dev 里新用户/新新闻会被 skip，后面补 score=0。
    dev_pairs = candidates.select(
        "impression_id", "user_id", "news_id", "label"
    )

    indexed_dev = user_model.transform(dev_pairs)
    indexed_dev = item_model.transform(indexed_dev)
    indexed_dev = indexed_dev.select(
        "impression_id",
        "user_id",
        "news_id",
        "label",
        col("user_index").cast("int"),
        col("news_index").cast("int")
    )

    pred = model.transform(indexed_dev) \
        .select(
            "impression_id",
            "news_id",
            "label",
            col("prediction").alias("als_score")
        )

    scored = dev_pairs.join(
        pred,
        on=["impression_id", "news_id", "label"],
        how="left"
    ).fillna({"als_score": 0.0}) \
     .withColumnRenamed("als_score", "score") \
     .select("impression_id", "news_id", "label", "score")

    log("Save scored candidates")
    scored.coalesce(1).write.mode("overwrite").option("header", True).csv(
        output_base + "/scored_candidates"
    )

    evaluate_scored_candidates(scored, output_base + "/metrics", "Spark-ALS")

    spark.stop()


if __name__ == "__main__":
    main()
