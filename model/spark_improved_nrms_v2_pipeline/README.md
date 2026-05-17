# Spark 预处理 + ImprovedNRMSv2 本地训练

这套代码把原来的 Spark 工程线修成 ImprovedNRMSv2 的创新模型线。

## 文件

1. `spark_preprocess_improved_nrms_v2.py`
   - 在 Hadoop/Spark 或本机 PySpark 上做预处理
   - 输出 title、abstract、category、popularity、hard negative 所需信息

2. `train_improved_nrms_v2_from_spark.py`
   - 本地 PyTorch/GPU 读取 Spark 输出
   - 训练 ImprovedNRMSv2
   - 支持单模型训练，也支持一键跑所有消融

## Hadoop + Spark 预处理

```bash
spark-submit \
--master spark://node1:7077 \
/export/data/mind_project/spark/spark_preprocess_improved_nrms_v2.py \
--train_news hdfs:///mind/raw/train/news.tsv \
--train_behaviors hdfs:///mind/raw/train/behaviors.tsv \
--dev_news hdfs:///mind/raw/dev/news.tsv \
--dev_behaviors hdfs:///mind/raw/dev/behaviors.tsv \
--output hdfs:///mind/output/improved_preprocess_for_pytorch
```

检查：

```bash
hdfs dfs -ls -h /mind/output/improved_preprocess_for_pytorch
```

应有：

```text
metadata
news_features
train_samples
dev_samples
```

拉回本地：

```bash
hdfs dfs -get /mind/output/improved_preprocess_for_pytorch ./output_spark_improved_preprocess
```

## 本地 PyTorch 训练最佳模型

```bash
python train_improved_nrms_v2_from_spark.py ^
  --preprocess_dir output_spark_improved_preprocess ^
  --output_dir output_improved_from_spark ^
  --model_variant Gated_Pop_CatMatch
```

## 一键跑完整消融

```bash
python train_improved_nrms_v2_from_spark.py ^
  --preprocess_dir output_spark_improved_preprocess ^
  --output_dir output_improved_from_spark_ablation ^
  --model_variant all
```

输出表：

```text
output_improved_from_spark/spark_improved_ablation_summary.csv
```

## 推荐最终模型

根据你前面的消融结果，建议最终模型使用：

```text
Gated_Pop_CatMatch
```

也就是：

```text
Title + Abstract + Category
+ Gated Fusion
+ Popularity Prior
+ Category Match
```

不默认启用 Hard Negative，因为你之前的实验中 Hard Negative 版本反而下降。
