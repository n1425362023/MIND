# Spark 预处理 + 本地 PyTorch 训练版本

## 1. Spark 预处理

本机 local Spark：

```bash
spark-submit spark_preprocess_mind.py   --train_news dataset/MINDsmall_train/news.tsv   --train_behaviors dataset/MINDsmall_train/behaviors.tsv   --dev_news dataset/MINDsmall_dev/news.tsv   --dev_behaviors dataset/MINDsmall_dev/behaviors.tsv   --output output_spark_preprocess
```

Hadoop + Spark 集群：

```bash
spark-submit --master spark://node1:7077 spark_preprocess_mind.py   --train_news hdfs:///mind/raw/train/news.tsv   --train_behaviors hdfs:///mind/raw/train/behaviors.tsv   --dev_news hdfs:///mind/raw/dev/news.tsv   --dev_behaviors hdfs:///mind/raw/dev/behaviors.tsv   --output hdfs:///mind/output/preprocess_for_pytorch
```

如果输出在 HDFS：

```bash
hdfs dfs -get /mind/output/preprocess_for_pytorch ./output_spark_preprocess
```

## 2. 本地 PyTorch 训练

```bash
python train_pytorch_from_spark_preprocess.py   --preprocess_dir output_spark_preprocess   --output_dir output_pytorch_from_spark
```

## 3. 报告写法

本项目将推荐系统拆分为 Spark 数据预处理与 PyTorch 深度模型训练两个阶段。Spark 阶段读取 HDFS 中的 MIND 新闻和用户行为日志，完成词表构建、新闻编码、用户历史编码、训练样本构建和官方 ranking 验证样本构建；PyTorch 阶段读取 Spark 输出的结构化中间文件，在本地或 GPU 环境完成 CFHybridNRMS 模型训练和评估。
