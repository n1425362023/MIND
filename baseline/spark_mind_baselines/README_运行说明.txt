MIND Spark 分文件基线实验说明

一、上传到 node1
把 zip 解压到：
cd

命令示例：
mkdir -p /export/data/mind_project/spark/split_baselines
unzip spark_mind_baselines.zip -d /export/data/mind_project/spark/split_baselines

二、运行前提
HDFS 中已有：
/mind/raw/train/news.tsv
/mind/raw/train/behaviors.tsv
/mind/raw/dev/behaviors.tsv

Spark 集群已启动，并且可以使用：
spark://node1:7077

Python3 和 numpy 已安装。

三、单独运行某个基线
export PYSPARK_PYTHON=/usr/bin/python3
export PYSPARK_DRIVER_PYTHON=/usr/bin/python3

spark-submit --master spark://node1:7077 /export/data/mind_project/spark/split_baselines/spark_01_popularity.py
spark-submit --master spark://node1:7077 /export/data/mind_project/spark/split_baselines/spark_02_itemcf.py
spark-submit --master spark://node1:7077 /export/data/mind_project/spark/split_baselines/spark_03_usercf.py
spark-submit --master spark://node1:7077 /export/data/mind_project/spark/split_baselines/spark_04_als.py

四、一键运行
chmod +x /export/data/mind_project/spark/split_baselines/run_all_baselines.sh
/export/data/mind_project/spark/split_baselines/run_all_baselines.sh

五、查看输出
hdfs dfs -ls -h /mind/output/spark_baseline_split

每个模型输出：
/mind/output/spark_baseline_split/01_popularity/metrics
/mind/output/spark_baseline_split/02_itemcf/metrics
/mind/output/spark_baseline_split/03_usercf/metrics
/mind/output/spark_baseline_split/04_als/metrics

查看指标：
hdfs dfs -cat /mind/output/spark_baseline_split/01_popularity/metrics/part-*.csv
hdfs dfs -cat /mind/output/spark_baseline_split/02_itemcf/metrics/part-*.csv
hdfs dfs -cat /mind/output/spark_baseline_split/03_usercf/metrics/part-*.csv
hdfs dfs -cat /mind/output/spark_baseline_split/04_als/metrics/part-*.csv

六、默认抽样
默认：
训练 behavior 抽样 30000 条
dev behavior 抽样 5000 条

如果想更快，修改 spark_common.py：
SAMPLE_TRAIN_BEHAVIORS = 10000
SAMPLE_DEV_BEHAVIORS = 1000

如果想更完整，改大即可。
