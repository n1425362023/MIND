#!/bin/bash
set -e

export PYSPARK_PYTHON=/usr/bin/python3
export PYSPARK_DRIVER_PYTHON=/usr/bin/python3

SCRIPT_DIR=/export/data/mind_project/spark/split_baselines
MASTER=spark://node1:7077

echo "Remove old output..."
hdfs dfs -rm -r -f /mind/output/spark_baseline_split || true

echo "Run Popularity..."
spark-submit --master ${MASTER} ${SCRIPT_DIR}/spark_01_popularity.py

echo "Run Item-CF..."
spark-submit --master ${MASTER} ${SCRIPT_DIR}/spark_02_itemcf.py

echo "Run User-CF..."
spark-submit --master ${MASTER} ${SCRIPT_DIR}/spark_03_usercf.py

echo "Run Spark ALS..."
spark-submit --master ${MASTER} ${SCRIPT_DIR}/spark_04_als.py

echo "All baselines finished."
hdfs dfs -ls -h /mind/output/spark_baseline_split
