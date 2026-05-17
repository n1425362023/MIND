import os
import re
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class Config:
    train_news_path = "dataset/MINDsmall_train/news.tsv"
    train_behaviors_path = "dataset/MINDsmall_train/behaviors.tsv"
    dev_news_path = "dataset/MINDsmall_dev/news.tsv"
    dev_behaviors_path = "dataset/MINDsmall_dev/behaviors.tsv"

    output_dir = "output_ablation"

    max_title_len = 30
    max_history_len = 50
    vocab_size = 50000
    min_word_freq = 2

    word_dim = 128
    num_heads = 8
    attention_dim = 200
    category_dim = 32
    subcategory_dim = 32
    cf_dim = 64
    final_dim = 128

    batch_size = 32
    epochs = 3
    lr = 5e-4
    negative_sample_num = 4
    grad_clip = 5.0

    max_eval_samples = 5000

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 2026


cfg = Config()
os.makedirs(cfg.output_dir, exist_ok=True)


ABLATION_CONFIGS = [
    {
        "name": "Title-Only",
        "use_category": False,
        "use_subcategory": False,
        "use_popularity": False,
        "use_cf": False
    },
    {
        "name": "Title+Category",
        "use_category": True,
        "use_subcategory": False,
        "use_popularity": False,
        "use_cf": False
    },
    {
        "name": "Title+Category+Subcategory",
        "use_category": True,
        "use_subcategory": True,
        "use_popularity": False,
        "use_cf": False
    },
    {
        "name": "Title+Category+Subcategory+Popularity",
        "use_category": True,
        "use_subcategory": True,
        "use_popularity": True,
        "use_cf": False
    },
    {
        "name": "No-CF",
        "use_category": True,
        "use_subcategory": True,
        "use_popularity": True,
        "use_cf": False
    },
    {
        "name": "No-Popularity",
        "use_category": True,
        "use_subcategory": True,
        "use_popularity": False,
        "use_cf": True
    },
    {
        "name": "Full-CF-Hybrid-NRMS",
        "use_category": True,
        "use_subcategory": True,
        "use_popularity": True,
        "use_cf": True
    }
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip().split()


def pad_or_truncate(ids, max_len):
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [0] * (max_len - len(ids))


def read_news(path):
    cols = [
        "news_id", "category", "subcategory", "title",
        "abstract", "url", "title_entities", "abstract_entities"
    ]
    df = pd.read_csv(path, sep="\t", names=cols, quoting=3, encoding="utf-8")
    df["title"] = df["title"].fillna("")
    df["category"] = df["category"].fillna("unknown")
    df["subcategory"] = df["subcategory"].fillna("unknown")
    return df


def read_behaviors(path):
    cols = ["impression_id", "user_id", "time", "history", "impressions"]
    df = pd.read_csv(path, sep="\t", names=cols, quoting=3, encoding="utf-8")
    df["history"] = df["history"].fillna("")
    df["impressions"] = df["impressions"].fillna("")
    return df


def parse_impressions(impressions):
    positives = []
    negatives = []

    for item in str(impressions).split():
        if "-" not in item:
            continue

        nid, label = item.rsplit("-", 1)

        if label == "1":
            positives.append(nid)
        elif label == "0":
            negatives.append(nid)

    return positives, negatives


def build_vocab(train_news_df):
    counter = Counter()

    for title in tqdm(train_news_df["title"], desc="Building vocab"):
        counter.update(tokenize(title))

    words = [w for w, c in counter.items() if c >= cfg.min_word_freq]
    words = words[: cfg.vocab_size - 2]

    word2idx = {"<PAD>": 0, "<UNK>": 1}

    for w in words:
        word2idx[w] = len(word2idx)

    return word2idx


def build_category_maps(train_news_df, dev_news_df):
    all_news = pd.concat([train_news_df, dev_news_df], axis=0)

    category2idx = {"<PAD>": 0, "<UNK>": 1}
    subcategory2idx = {"<PAD>": 0, "<UNK>": 1}

    for c in sorted(all_news["category"].unique().tolist()):
        category2idx[c] = len(category2idx)

    for s in sorted(all_news["subcategory"].unique().tolist()):
        subcategory2idx[s] = len(subcategory2idx)

    return category2idx, subcategory2idx


def build_user_map(train_behaviors_df):
    user2idx = {"<PAD>": 0, "<UNK>": 1}

    for u in train_behaviors_df["user_id"].dropna().unique().tolist():
        user2idx[u] = len(user2idx)

    return user2idx


def build_click_popularity(train_behaviors_df):
    click_counter = Counter()

    for impressions in tqdm(train_behaviors_df["impressions"], desc="Counting clicks"):
        for item in str(impressions).split():
            if "-" not in item:
                continue

            nid, label = item.rsplit("-", 1)
            if label == "1":
                click_counter[nid] += 1

    return click_counter


def encode_title(title, word2idx):
    ids = [word2idx.get(w, 1) for w in tokenize(title)]
    return pad_or_truncate(ids, cfg.max_title_len)


def build_news_index(train_news_df, dev_news_df, word2idx, category2idx, subcategory2idx, click_counter):
    all_news = pd.concat([train_news_df, dev_news_df], axis=0).drop_duplicates("news_id")

    news2idx = {"<PAD>": 0, "<UNK>": 1}
    idx2news = ["<PAD>", "<UNK>"]

    title_matrix = [
        [0] * cfg.max_title_len,
        [1] * cfg.max_title_len
    ]
    category_matrix = [0, 1]
    subcategory_matrix = [0, 1]
    popularity_matrix = [0.0, 0.0]

    max_click = max(click_counter.values()) if len(click_counter) > 0 else 1

    for _, row in tqdm(all_news.iterrows(), total=len(all_news), desc="Encoding news"):
        nid = row["news_id"]

        if nid in news2idx:
            continue

        news2idx[nid] = len(news2idx)
        idx2news.append(nid)

        title_matrix.append(encode_title(row["title"], word2idx))
        category_matrix.append(category2idx.get(row["category"], 1))
        subcategory_matrix.append(subcategory2idx.get(row["subcategory"], 1))

        pop = np.log1p(click_counter.get(nid, 0)) / np.log1p(max_click)
        popularity_matrix.append(float(pop))

    return (
        news2idx,
        idx2news,
        np.array(title_matrix, dtype=np.int64),
        np.array(category_matrix, dtype=np.int64),
        np.array(subcategory_matrix, dtype=np.int64),
        np.array(popularity_matrix, dtype=np.float32)
    )


def parse_history(history, news2idx):
    if not isinstance(history, str) or history.strip() == "":
        return [0] * cfg.max_history_len

    ids = [news2idx.get(nid, 1) for nid in history.strip().split()]

    if len(ids) >= cfg.max_history_len:
        ids = ids[-cfg.max_history_len:]
    else:
        ids = [0] * (cfg.max_history_len - len(ids)) + ids

    return ids


class TrainDataset(Dataset):
    def __init__(self, train_behaviors_df, news2idx, user2idx):
        self.samples = []

        for _, row in tqdm(
            train_behaviors_df.iterrows(),
            total=len(train_behaviors_df),
            desc="Building train samples"
        ):
            user_idx = user2idx.get(row["user_id"], 1)
            history = parse_history(row["history"], news2idx)
            positives, negatives = parse_impressions(row["impressions"])

            if len(positives) == 0 or len(negatives) == 0:
                continue

            for pos in positives:
                if len(negatives) >= cfg.negative_sample_num:
                    sampled_negs = random.sample(negatives, cfg.negative_sample_num)
                else:
                    sampled_negs = random.choices(negatives, k=cfg.negative_sample_num)

                candidate_news = [pos] + sampled_negs
                candidate_idx = [news2idx.get(nid, 1) for nid in candidate_news]

                self.samples.append({
                    "user": user_idx,
                    "history": history,
                    "candidate": candidate_idx,
                    "target": 0
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        return {
            "user": torch.LongTensor([x["user"]]).squeeze(0),
            "history": torch.LongTensor(x["history"]),
            "candidate": torch.LongTensor(x["candidate"]),
            "target": torch.LongTensor([x["target"]]).squeeze(0)
        }


class DevRankingDataset(Dataset):
    def __init__(self, dev_behaviors_df, news2idx, user2idx):
        self.samples = []

        for _, row in tqdm(
            dev_behaviors_df.iterrows(),
            total=len(dev_behaviors_df),
            desc="Building dev samples"
        ):
            user_idx = user2idx.get(row["user_id"], 1)
            history = parse_history(row["history"], news2idx)

            candidate_idx = []
            labels = []

            for item in str(row["impressions"]).split():
                if "-" not in item:
                    continue

                nid, label = item.rsplit("-", 1)
                candidate_idx.append(news2idx.get(nid, 1))
                labels.append(int(label))

            if len(candidate_idx) > 1 and sum(labels) > 0:
                self.samples.append({
                    "user": user_idx,
                    "history": history,
                    "candidate": candidate_idx,
                    "labels": labels
                })

        if cfg.max_eval_samples is not None:
            self.samples = self.samples[:cfg.max_eval_samples]
            print(f"[dev] use first {len(self.samples)} samples")


def train_collate_fn(batch):
    return {
        "user": torch.stack([x["user"] for x in batch], dim=0),
        "history": torch.stack([x["history"] for x in batch], dim=0),
        "candidate": torch.stack([x["candidate"] for x in batch], dim=0),
        "target": torch.stack([x["target"] for x in batch], dim=0)
    }


class AdditiveAttention(nn.Module):
    def __init__(self, input_dim, attention_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, attention_dim)
        self.query = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, x, mask=None):
        score = self.query(torch.tanh(self.proj(x))).squeeze(-1)

        if mask is not None:
            all_pad = (~mask).all(dim=1)
            score = score.masked_fill(~mask, -1e9)

            if all_pad.any():
                score[all_pad] = 0.0

        weight = torch.softmax(score, dim=-1)

        if mask is not None:
            weight = weight * mask.float()
            weight_sum = weight.sum(dim=1, keepdim=True)
            zero_weight = weight_sum.squeeze(-1) <= 1e-8
            weight = weight / (weight_sum + 1e-8)

            if zero_weight.any():
                weight[zero_weight] = 0.0

        return torch.bmm(weight.unsqueeze(1), x).squeeze(1)


class NewsEncoder(nn.Module):
    def __init__(self, vocab_size, category_size, subcategory_size, ablation):
        super().__init__()

        self.ablation = ablation

        self.word_embedding = nn.Embedding(vocab_size, cfg.word_dim, padding_idx=0)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=cfg.word_dim,
            num_heads=cfg.num_heads,
            batch_first=True
        )

        self.title_attention = AdditiveAttention(cfg.word_dim, cfg.attention_dim)

        if ablation["use_category"]:
            self.category_embedding = nn.Embedding(category_size, cfg.category_dim, padding_idx=0)

        if ablation["use_subcategory"]:
            self.subcategory_embedding = nn.Embedding(subcategory_size, cfg.subcategory_dim, padding_idx=0)

        fusion_dim = cfg.word_dim

        if ablation["use_category"]:
            fusion_dim += cfg.category_dim

        if ablation["use_subcategory"]:
            fusion_dim += cfg.subcategory_dim

        if ablation["use_popularity"]:
            fusion_dim += 1

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, cfg.final_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.final_dim, cfg.final_dim)
        )

    def forward(self, title_words, category_ids, subcategory_ids, popularity):
        title_mask = title_words != 0

        all_pad = (~title_mask).all(dim=1)
        safe_mask = title_mask.clone()

        if all_pad.any():
            safe_mask[all_pad, 0] = True

        x = self.word_embedding(title_words)

        attn_out, _ = self.self_attn(
            x, x, x,
            key_padding_mask=~safe_mask
        )

        title_vec = self.title_attention(attn_out, safe_mask)

        if all_pad.any():
            title_vec[all_pad] = 0.0

        features = [title_vec]

        if self.ablation["use_category"]:
            features.append(self.category_embedding(category_ids))

        if self.ablation["use_subcategory"]:
            features.append(self.subcategory_embedding(subcategory_ids))

        if self.ablation["use_popularity"]:
            features.append(popularity.unsqueeze(-1))

        return self.fusion(torch.cat(features, dim=-1))


class UserEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=cfg.final_dim,
            num_heads=8,
            batch_first=True
        )

        self.attention = AdditiveAttention(cfg.final_dim, cfg.attention_dim)

    def forward(self, clicked_news_vecs, history_mask):
        all_pad = (~history_mask).all(dim=1)

        safe_mask = history_mask.clone()

        if all_pad.any():
            safe_mask[all_pad, 0] = True

        attn_out, _ = self.self_attn(
            clicked_news_vecs,
            clicked_news_vecs,
            clicked_news_vecs,
            key_padding_mask=~safe_mask
        )

        user_vec = self.attention(attn_out, safe_mask)

        if all_pad.any():
            user_vec[all_pad] = 0.0

        return user_vec


class AblationNRMS(nn.Module):
    def __init__(
        self,
        vocab_size,
        user_size,
        news_size,
        category_size,
        subcategory_size,
        title_matrix,
        category_matrix,
        subcategory_matrix,
        popularity_matrix,
        ablation
    ):
        super().__init__()

        self.ablation = ablation

        self.title_matrix = torch.LongTensor(title_matrix)
        self.category_matrix = torch.LongTensor(category_matrix)
        self.subcategory_matrix = torch.LongTensor(subcategory_matrix)
        self.popularity_matrix = torch.FloatTensor(popularity_matrix)

        self.news_encoder = NewsEncoder(vocab_size, category_size, subcategory_size, ablation)
        self.user_encoder = UserEncoder()

        if ablation["use_cf"]:
            self.user_cf_embedding = nn.Embedding(user_size, cfg.cf_dim, padding_idx=0)
            self.news_cf_embedding = nn.Embedding(news_size, cfg.cf_dim, padding_idx=0)

            self.user_cf_proj = nn.Linear(cfg.cf_dim, cfg.final_dim)
            self.news_cf_proj = nn.Linear(cfg.cf_dim, cfg.final_dim)

            self.user_fusion = nn.Sequential(
                nn.Linear(cfg.final_dim * 2, cfg.final_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(cfg.final_dim, cfg.final_dim)
            )

            self.news_fusion = nn.Sequential(
                nn.Linear(cfg.final_dim * 2, cfg.final_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(cfg.final_dim, cfg.final_dim)
            )

        if ablation["use_popularity"]:
            self.popularity_weight = nn.Parameter(torch.tensor(0.1))

    def get_news_features(self, news_indices):
        device = news_indices.device

        title = self.title_matrix.to(device)[news_indices]
        category = self.category_matrix.to(device)[news_indices]
        subcategory = self.subcategory_matrix.to(device)[news_indices]
        popularity = self.popularity_matrix.to(device)[news_indices]

        return title, category, subcategory, popularity

    def encode_news(self, news_indices):
        batch_size, news_num = news_indices.shape

        title, category, subcategory, popularity = self.get_news_features(news_indices)

        title = title.view(batch_size * news_num, cfg.max_title_len)
        category = category.view(batch_size * news_num)
        subcategory = subcategory.view(batch_size * news_num)
        popularity_flat = popularity.view(batch_size * news_num)

        content_vec = self.news_encoder(
            title,
            category,
            subcategory,
            popularity_flat
        )

        if self.ablation["use_cf"]:
            cf_vec = self.news_cf_proj(
                self.news_cf_embedding(news_indices.view(-1))
            )

            news_vec = self.news_fusion(
                torch.cat([content_vec, cf_vec], dim=-1)
            )
        else:
            news_vec = content_vec

        news_vec = news_vec.view(batch_size, news_num, cfg.final_dim)
        popularity = popularity.view(batch_size, news_num)

        return news_vec, popularity

    def encode_user(self, user, history):
        history_mask = history != 0
        clicked_vecs, _ = self.encode_news(history)
        content_user_vec = self.user_encoder(clicked_vecs, history_mask)

        if self.ablation["use_cf"]:
            cf_user_vec = self.user_cf_proj(self.user_cf_embedding(user))
            user_vec = self.user_fusion(
                torch.cat([content_user_vec, cf_user_vec], dim=-1)
            )
        else:
            user_vec = content_user_vec

        return user_vec

    def forward(self, user, history, candidate):
        user_vec = self.encode_user(user, history)
        candidate_vecs, candidate_popularity = self.encode_news(candidate)

        scores = torch.bmm(
            candidate_vecs,
            user_vec.unsqueeze(-1)
        ).squeeze(-1)

        if self.ablation["use_popularity"]:
            scores = scores + self.popularity_weight * candidate_popularity

        return scores


def dcg_score(labels, scores, k):
    order = np.argsort(scores)[::-1]
    sorted_labels = np.take(labels, order[:k])
    discounts = np.log2(np.arange(len(sorted_labels)) + 2)
    return np.sum(np.asarray(sorted_labels, dtype=np.float32) / discounts)


def ndcg_score(labels, scores, k):
    ideal = dcg_score(labels, labels, k)
    if ideal == 0:
        return 0.0
    return dcg_score(labels, scores, k) / ideal


def mrr_score(labels, scores):
    order = np.argsort(scores)[::-1]
    sorted_labels = np.take(labels, order)

    for rank, label in enumerate(sorted_labels, start=1):
        if label == 1:
            return 1.0 / rank

    return 0.0


@torch.no_grad()
def evaluate(model, dev_dataset):
    model.eval()

    aucs = []
    mrrs = []
    ndcg5s = []
    ndcg10s = []

    for sample in tqdm(dev_dataset.samples, desc="Evaluating"):
        user = torch.LongTensor([sample["user"]]).to(cfg.device)
        history = torch.LongTensor(sample["history"]).unsqueeze(0).to(cfg.device)
        candidate = torch.LongTensor(sample["candidate"]).unsqueeze(0).to(cfg.device)

        labels = np.array(sample["labels"], dtype=np.int64)

        scores = model(user, history, candidate)
        scores = scores.squeeze(0).detach().cpu().numpy()

        if len(set(labels.tolist())) > 1:
            aucs.append(roc_auc_score(labels, scores))

        mrrs.append(mrr_score(labels, scores))
        ndcg5s.append(ndcg_score(labels, scores, 5))
        ndcg10s.append(ndcg_score(labels, scores, 10))

    return {
        "AUC": float(np.mean(aucs)) if aucs else 0.0,
        "MRR": float(np.mean(mrrs)) if mrrs else 0.0,
        "nDCG@5": float(np.mean(ndcg5s)) if ndcg5s else 0.0,
        "nDCG@10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
    }


def check_bad_tensor(tensor):
    return torch.isnan(tensor).any() or torch.isinf(tensor).any()


def safe_model_name(name):
    return (
        name.replace("+", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace(" ", "_")
    )


def get_trainable_scalar(model, attr_name, default=0.0):
    if hasattr(model, attr_name):
        value = getattr(model, attr_name)
        if isinstance(value, torch.nn.Parameter):
            return float(value.detach().cpu().item())
        if torch.is_tensor(value):
            return float(value.detach().cpu().item())
        return float(value)
    return float(default)


def enrich_epoch_metrics(metrics, ablation, model, optimizer, epoch, avg_loss, nan_batches):
    # 这里把“最终 JSON 指标”需要的信息，扩展到每个 epoch。
    # 即每个模型每轮训练后都会产生一条完整记录。
    current_lr = optimizer.param_groups[0]["lr"]

    row = {
        "AUC": float(metrics.get("AUC", 0.0)),
        "MRR": float(metrics.get("MRR", 0.0)),
        "nDCG@5": float(metrics.get("nDCG@5", 0.0)),
        "nDCG@10": float(metrics.get("nDCG@10", 0.0)),
        "Model": ablation["name"],
        "Epoch": int(epoch),
        "Loss": float(avg_loss),
        "NaN_Batches": int(nan_batches),
        "LR": float(current_lr),

        # 消融配置字段：即使当前代码里没有用到 abstract / fusion / hard_negative，
        # 也统一写入，方便后续和其它实验结果表对齐。
        "use_abstract": bool(ablation.get("use_abstract", False)),
        "use_category": bool(ablation.get("use_category", False)),
        "use_subcategory": bool(ablation.get("use_subcategory", False)),
        "use_cf": bool(ablation.get("use_cf", False)),
        "fusion": ablation.get("fusion", "concat"),
        "use_popularity": bool(ablation.get("use_popularity", False)),
        "use_category_match": bool(ablation.get("use_category_match", False)),
        "use_hard_negative": bool(ablation.get("use_hard_negative", False)),
        "popularity_weight": get_trainable_scalar(model, "popularity_weight", 0.0),
        "category_match_weight": get_trainable_scalar(model, "category_match_weight", 0.0),
    }
    return row


def save_records(records, csv_path, json_path, columns=None, sort_by_auc=False):
    """
    保存实验结果。

    CSV 输出按论文/汇报表格格式处理：
    - 固定列顺序；
    - 布尔值写成 TRUE / FALSE，方便直接粘到 Excel 或 WPS；
    - best 汇总可按 AUC 从高到低排序。

    JSON 保留原始 Python/JSON 类型：bool 仍为 true/false，数值仍为 number。
    """
    df = pd.DataFrame(records)

    if columns is not None:
        for col in columns:
            if col not in df.columns:
                df[col] = None
        df = df[columns]

    if sort_by_auc and "AUC" in df.columns:
        df = df.sort_values(by="AUC", ascending=False).reset_index(drop=True)

    # JSON：保留原始数据类型，方便后续程序继续读取。
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)

    # CSV：把布尔值统一转成你要的 TRUE / FALSE 展示形式。
    csv_df = df.copy()
    bool_cols = [
        "use_abstract",
        "use_category",
        "use_popularity",
        "use_category_match",
        "use_hard_negative",
    ]
    for col in bool_cols:
        if col in csv_df.columns:
            csv_df[col] = csv_df[col].map(lambda x: "TRUE" if bool(x) else "FALSE")

    csv_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_df


# 汇总文件固定使用这一套列顺序，和你给的表头完全一致。
SUMMARY_RESULT_COLUMNS = [
    "AUC",
    "MRR",
    "nDCG@5",
    "nDCG@10",
    "Model",
    "Epoch",
    "Loss",
    "NaN_Batches",
    "LR",
    "use_abstract",
    "use_category",
    "fusion",
    "use_popularity",
    "use_category_match",
    "use_hard_negative",
    "popularity_weight",
    "category_match_weight",
]

# 兼容下面已有变量名。
EPOCH_RESULT_COLUMNS = SUMMARY_RESULT_COLUMNS


def train_one_ablation(
    ablation,
    train_dataset,
    dev_dataset,
    metadata
):
    set_seed(cfg.seed)

    print("\n" + "=" * 80)
    print("Running ablation:", ablation["name"])
    print(ablation)
    print("=" * 80)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        num_workers=0
    )

    model = AblationNRMS(
        vocab_size=metadata["vocab_size"],
        user_size=metadata["user_size"],
        news_size=metadata["news_size"],
        category_size=metadata["category_size"],
        subcategory_size=metadata["subcategory_size"],
        title_matrix=metadata["title_matrix"],
        category_matrix=metadata["category_matrix"],
        subcategory_matrix=metadata["subcategory_matrix"],
        popularity_matrix=metadata["popularity_matrix"],
        ablation=ablation
    ).to(cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    best_metrics = None
    best_auc = -1.0
    epoch_results = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        total_loss = 0.0
        valid_steps = 0
        nan_batches = 0

        for batch in tqdm(train_loader, desc=f"{ablation['name']} Epoch {epoch}"):
            user = batch["user"].to(cfg.device)
            history = batch["history"].to(cfg.device)
            candidate = batch["candidate"].to(cfg.device)
            target = batch["target"].to(cfg.device)

            scores = model(user, history, candidate)

            if check_bad_tensor(scores):
                nan_batches += 1
                continue

            loss = criterion(scores, target)

            if torch.isnan(loss) or torch.isinf(loss):
                nan_batches += 1
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            valid_steps += 1

        avg_loss = total_loss / max(valid_steps, 1)

        metrics = evaluate(model, dev_dataset)
        epoch_row = enrich_epoch_metrics(
            metrics=metrics,
            ablation=ablation,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            avg_loss=avg_loss,
            nan_batches=nan_batches
        )
        epoch_results.append(epoch_row)

        print(epoch_row)

        # 单个模型的中间训练结果：每轮都覆盖保存一次，防止程序中断后丢失。
        model_name = safe_model_name(ablation["name"])
        save_records(
            epoch_results,
            os.path.join(cfg.output_dir, f"{model_name}_epoch_results.csv"),
            os.path.join(cfg.output_dir, f"{model_name}_epoch_results.json"),
            EPOCH_RESULT_COLUMNS
        )

        if epoch_row["AUC"] > best_auc:
            best_auc = epoch_row["AUC"]
            best_metrics = epoch_row.copy()

            save_path = os.path.join(
                cfg.output_dir,
                f"best_{model_name}.pt"
            )
            torch.save(model.state_dict(), save_path)

    return best_metrics, epoch_results


def main():
    print(f"Using device: {cfg.device}")
    print("[Protocol] Official MIND ranking ablation experiment")

    train_news_df = read_news(cfg.train_news_path)
    dev_news_df = read_news(cfg.dev_news_path)
    train_behaviors_df = read_behaviors(cfg.train_behaviors_path)
    dev_behaviors_df = read_behaviors(cfg.dev_behaviors_path)

    word2idx = build_vocab(train_news_df)
    category2idx, subcategory2idx = build_category_maps(train_news_df, dev_news_df)
    user2idx = build_user_map(train_behaviors_df)
    click_counter = build_click_popularity(train_behaviors_df)

    (
        news2idx,
        idx2news,
        title_matrix,
        category_matrix,
        subcategory_matrix,
        popularity_matrix
    ) = build_news_index(
        train_news_df,
        dev_news_df,
        word2idx,
        category2idx,
        subcategory2idx,
        click_counter
    )

    train_dataset = TrainDataset(train_behaviors_df, news2idx, user2idx)
    dev_dataset = DevRankingDataset(dev_behaviors_df, news2idx, user2idx)

    metadata = {
        "vocab_size": len(word2idx),
        "user_size": len(user2idx),
        "news_size": len(news2idx),
        "category_size": len(category2idx),
        "subcategory_size": len(subcategory2idx),
        "title_matrix": title_matrix,
        "category_matrix": category_matrix,
        "subcategory_matrix": subcategory_matrix,
        "popularity_matrix": popularity_matrix
    }

    results = []
    all_epoch_results = []

    for ablation in ABLATION_CONFIGS:
        best_metrics, epoch_results = train_one_ablation(
            ablation=ablation,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            metadata=metadata
        )
        results.append(best_metrics)
        all_epoch_results.extend(epoch_results)

        # 所有模型的中间训练结果：每跑完一个模型就保存一次。
        save_records(
            all_epoch_results,
            os.path.join(cfg.output_dir, "all_epoch_results_partial.csv"),
            os.path.join(cfg.output_dir, "all_epoch_results_partial.json"),
            EPOCH_RESULT_COLUMNS
        )

        # 所有模型的最佳结果：每跑完一个模型也保存一次。
        save_records(
            results,
            os.path.join(cfg.output_dir, "ablation_best_results_partial.csv"),
            os.path.join(cfg.output_dir, "ablation_best_results_partial.json"),
            EPOCH_RESULT_COLUMNS,
            sort_by_auc=True
        )

    epoch_df = save_records(
        all_epoch_results,
        os.path.join(cfg.output_dir, "all_epoch_results.csv"),
        os.path.join(cfg.output_dir, "all_epoch_results.json"),
        EPOCH_RESULT_COLUMNS
    )

    result_df = save_records(
        results,
        os.path.join(cfg.output_dir, "ablation_best_results.csv"),
        os.path.join(cfg.output_dir, "ablation_best_results.json"),
        EPOCH_RESULT_COLUMNS,
        sort_by_auc=True
    )

    print("\n===== All Epoch Results =====")
    print(epoch_df)

    print("\n===== Best Ablation Results =====")
    print(result_df)

    print("Saved:", os.path.join(cfg.output_dir, "all_epoch_results.csv"))
    print("Saved:", os.path.join(cfg.output_dir, "all_epoch_results.json"))
    print("Saved:", os.path.join(cfg.output_dir, "ablation_best_results.csv"))
    print("Saved:", os.path.join(cfg.output_dir, "ablation_best_results.json"))


if __name__ == "__main__":
    main()