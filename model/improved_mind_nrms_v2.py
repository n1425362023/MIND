# coding: utf-8
"""
improved_mind_nrms_v2.py

目标：
1. 使用 MIND 官方 ranking 协议；
2. 保留 NRMS 主干；
3. 加入几个相对稳妥的增强点：
   - Title + Abstract + Category 新闻编码
   - 训练集点击热度 popularity prior
   - 用户历史类别偏好与候选类别匹配特征 category_match
   - 门控融合 gated news fusion
   - 难负样本 hard negative sampling：优先采样同类别负样本
   - AdamW + label smoothing + ReduceLROnPlateau + early stopping
4. 不再加入用户 CF embedding，避免 dev 大量新用户导致 CF embedding 泛化差的问题。

运行：
    python improved_mind_nrms_v2.py

数据路径：
    dataset/MINDsmall_train/news.tsv
    dataset/MINDsmall_train/behaviors.tsv
    dataset/MINDsmall_dev/news.tsv
    dataset/MINDsmall_dev/behaviors.tsv
"""

import os
import re
import random
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class Config:
    train_news_path = "dataset/MINDsmall_train/news.tsv"
    train_behaviors_path = "dataset/MINDsmall_train/behaviors.tsv"
    dev_news_path = "dataset/MINDsmall_dev/news.tsv"
    dev_behaviors_path = "dataset/MINDsmall_dev/behaviors.tsv"

    output_dir = "output_improved_v2"

    max_title_len = 30
    max_abstract_len = 60
    max_history_len = 50
    vocab_size = 60000
    min_word_freq = 2

    word_dim = 128
    num_heads = 8
    attention_dim = 200
    category_dim = 48
    final_dim = 160

    batch_size = 64
    epochs = 3
    lr = 2e-4
    weight_decay = 1e-5
    negative_sample_num = 4
    dropout = 0.3
    grad_clip = 5.0
    label_smoothing = 0.05
    patience = 3

    # 调参时用 5000；最终结果改成 None。
    max_eval_samples = 5000
    num_workers = 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 2026


cfg = Config()
os.makedirs(cfg.output_dir, exist_ok=True)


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
    df["abstract"] = df["abstract"].fillna("")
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
    positives, negatives = [], []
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

    for _, row in tqdm(train_news_df.iterrows(), total=len(train_news_df), desc="Building vocab"):
        counter.update(tokenize(row["title"]))
        counter.update(tokenize(row["abstract"]))

    words = [
        w for w, c in counter.most_common()
        if c >= cfg.min_word_freq
    ][: cfg.vocab_size - 2]

    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word in words:
        word2idx[word] = len(word2idx)

    return word2idx


def build_category_map(train_news_df, dev_news_df):
    all_news = pd.concat([train_news_df, dev_news_df], axis=0)
    category2idx = {"<PAD>": 0, "<UNK>": 1}
    for category in sorted(all_news["category"].fillna("unknown").unique().tolist()):
        category2idx[category] = len(category2idx)
    return category2idx


def build_user_map(train_behaviors_df):
    user2idx = {"<PAD>": 0, "<UNK>": 1}
    for user_id in train_behaviors_df["user_id"].dropna().unique().tolist():
        user2idx[user_id] = len(user2idx)
    return user2idx


def build_train_click_popularity(train_behaviors_df):
    click_counter = Counter()

    for impressions in tqdm(train_behaviors_df["impressions"], desc="Counting train clicks"):
        pos, _ = parse_impressions(impressions)
        for nid in pos:
            click_counter[nid] += 1

    return click_counter


def encode_text(text, word2idx, max_len):
    ids = [word2idx.get(w, 1) for w in tokenize(text)]
    return pad_or_truncate(ids, max_len)


def build_news_index(train_news_df, dev_news_df, word2idx, category2idx, click_counter):
    all_news = pd.concat([train_news_df, dev_news_df], axis=0).drop_duplicates("news_id")

    news2idx = {"<PAD>": 0, "<UNK>": 1}
    idx2news = ["<PAD>", "<UNK>"]

    title_matrix = [
        [0] * cfg.max_title_len,
        [1] * cfg.max_title_len,
    ]

    abstract_matrix = [
        [0] * cfg.max_abstract_len,
        [1] * cfg.max_abstract_len,
    ]

    category_matrix = [0, 1]
    popularity_matrix = [0.0, 0.0]

    news_id_to_category = {
        "<PAD>": "<PAD>",
        "<UNK>": "<UNK>",
    }

    max_click = max(click_counter.values()) if len(click_counter) > 0 else 1

    for _, row in tqdm(all_news.iterrows(), total=len(all_news), desc="Encoding news"):
        nid = row["news_id"]
        if nid in news2idx:
            continue

        news2idx[nid] = len(news2idx)
        idx2news.append(nid)

        title_matrix.append(encode_text(row["title"], word2idx, cfg.max_title_len))
        abstract_matrix.append(encode_text(row["abstract"], word2idx, cfg.max_abstract_len))

        cidx = category2idx.get(row["category"], 1)
        category_matrix.append(cidx)
        news_id_to_category[nid] = row["category"]

        pop = np.log1p(click_counter.get(nid, 0)) / np.log1p(max_click)
        popularity_matrix.append(float(pop))

    return (
        news2idx,
        idx2news,
        np.asarray(title_matrix, dtype=np.int64),
        np.asarray(abstract_matrix, dtype=np.int64),
        np.asarray(category_matrix, dtype=np.int64),
        np.asarray(popularity_matrix, dtype=np.float32),
        news_id_to_category,
    )


def parse_history(history, news2idx):
    if not isinstance(history, str) or history.strip() == "":
        return [0] * cfg.max_history_len

    ids = [news2idx.get(nid, 1) for nid in history.strip().split()]
    ids = ids[-cfg.max_history_len:]
    return [0] * (cfg.max_history_len - len(ids)) + ids


def compute_history_category_ids(history, news2idx, category_matrix_np):
    history_idx = parse_history(history, news2idx)
    cats = []
    for nid_idx in history_idx:
        if nid_idx > 1:
            cats.append(int(category_matrix_np[nid_idx]))
    return cats


class TrainDataset(Dataset):
    def __init__(self, train_behaviors_df, news2idx, user2idx, category_matrix_np):
        self.samples = []
        self.news2idx = news2idx
        self.category_matrix_np = category_matrix_np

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

            neg_idx = [news2idx.get(nid, 1) for nid in negatives]
            neg_by_cat = defaultdict(list)

            for neg in neg_idx:
                cat = int(category_matrix_np[neg])
                neg_by_cat[cat].append(neg)

            history_cat_ids = []
            for h in history:
                if h > 1:
                    history_cat_ids.append(int(category_matrix_np[h]))

            for pos in positives:
                pos_idx = news2idx.get(pos, 1)
                pos_cat = int(category_matrix_np[pos_idx])

                self.samples.append({
                    "user": user_idx,
                    "history": history,
                    "history_cat_ids": history_cat_ids,
                    "positive": pos_idx,
                    "positive_cat": pos_cat,
                    "negatives": neg_idx,
                    "neg_by_cat": dict(neg_by_cat),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]

        negatives = x["negatives"]
        pos_cat = x["positive_cat"]
        neg_by_cat = x["neg_by_cat"]

        sampled_negs = []

        # 创新点1：hard negative sampling。
        # 优先从同类别候选负样本中抽，使训练任务更接近真实 ranking。
        same_cat_negs = neg_by_cat.get(pos_cat, [])
        if len(same_cat_negs) > 0:
            take_num = min(len(same_cat_negs), cfg.negative_sample_num // 2 + 1)
            sampled_negs.extend(random.sample(same_cat_negs, take_num))

        remain = cfg.negative_sample_num - len(sampled_negs)

        if remain > 0:
            if len(negatives) >= remain:
                sampled_negs.extend(random.sample(negatives, remain))
            else:
                sampled_negs.extend(random.choices(negatives, k=remain))

        sampled_negs = sampled_negs[:cfg.negative_sample_num]
        candidate = [x["positive"]] + sampled_negs

        return {
            "user": torch.LongTensor([x["user"]]).squeeze(0),
            "history": torch.LongTensor(x["history"]),
            "candidate": torch.LongTensor(candidate),
            "target": torch.LongTensor([0]).squeeze(0),
        }


class DevRankingDataset(Dataset):
    def __init__(self, dev_behaviors_df, news2idx, user2idx):
        self.samples = []

        for _, row in tqdm(
            dev_behaviors_df.iterrows(),
            total=len(dev_behaviors_df),
            desc="Building dev samples"
        ):
            candidate_idx, labels = [], []

            for item in str(row["impressions"]).split():
                if "-" not in item:
                    continue
                nid, label = item.rsplit("-", 1)
                candidate_idx.append(news2idx.get(nid, 1))
                labels.append(int(label))

            if len(candidate_idx) > 1 and sum(labels) > 0:
                self.samples.append({
                    "user": user2idx.get(row["user_id"], 1),
                    "history": parse_history(row["history"], news2idx),
                    "candidate": candidate_idx,
                    "labels": labels,
                })

        if cfg.max_eval_samples is not None:
            self.samples = self.samples[:cfg.max_eval_samples]
            print(f"[dev] use first {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)


def train_collate_fn(batch):
    return {
        "user": torch.stack([x["user"] for x in batch], dim=0),
        "history": torch.stack([x["history"] for x in batch], dim=0),
        "candidate": torch.stack([x["candidate"] for x in batch], dim=0),
        "target": torch.stack([x["target"] for x in batch], dim=0),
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
            weight = weight / (weight_sum + 1e-8)
            weight[weight_sum.squeeze(-1) <= 1e-8] = 0.0

        return torch.bmm(weight.unsqueeze(1), x).squeeze(1)


class TextEncoder(nn.Module):
    def __init__(self, word_embedding):
        super().__init__()

        self.word_embedding = word_embedding

        self.self_attn = nn.MultiheadAttention(
            embed_dim=cfg.word_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )

        self.dropout = nn.Dropout(cfg.dropout)
        self.attention = AdditiveAttention(cfg.word_dim, cfg.attention_dim)
        self.norm = nn.LayerNorm(cfg.word_dim)

        # 创新点2：轻量前馈层，增强 title/abstract 局部非线性表达。
        self.ffn = nn.Sequential(
            nn.Linear(cfg.word_dim, cfg.word_dim * 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.word_dim * 2, cfg.word_dim),
        )
        self.ffn_norm = nn.LayerNorm(cfg.word_dim)

    def forward(self, words):
        mask = words != 0
        all_pad = (~mask).all(dim=1)
        safe_mask = mask.clone()

        if all_pad.any():
            safe_mask[all_pad, 0] = True

        x = self.word_embedding(words)

        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=~safe_mask
        )

        x = self.norm(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + self.dropout(ffn_out))

        vec = self.attention(x, safe_mask)

        if all_pad.any():
            vec[all_pad] = 0.0

        return vec


class NewsEncoder(nn.Module):
    def __init__(self, vocab_size, category_size):
        super().__init__()

        self.word_embedding = nn.Embedding(vocab_size, cfg.word_dim, padding_idx=0)
        self.title_encoder = TextEncoder(self.word_embedding)
        self.abstract_encoder = TextEncoder(self.word_embedding)
        self.category_embedding = nn.Embedding(category_size, cfg.category_dim, padding_idx=0)

        self.title_proj = nn.Linear(cfg.word_dim, cfg.final_dim)
        self.abstract_proj = nn.Linear(cfg.word_dim, cfg.final_dim)
        self.category_proj = nn.Linear(cfg.category_dim, cfg.final_dim)

        # 创新点3：门控融合，不是简单拼接。
        # 让模型自己决定 title / abstract / category 三类信息的权重。
        self.gate = nn.Sequential(
            nn.Linear(cfg.final_dim * 3, cfg.final_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.final_dim, 3)
        )

        self.out_norm = nn.LayerNorm(cfg.final_dim)

    def forward(self, title_words, abstract_words, category_ids):
        title_vec = self.title_proj(self.title_encoder(title_words))
        abstract_vec = self.abstract_proj(self.abstract_encoder(abstract_words))
        category_vec = self.category_proj(self.category_embedding(category_ids))

        concat = torch.cat([title_vec, abstract_vec, category_vec], dim=-1)
        gate = torch.softmax(self.gate(concat), dim=-1)

        news_vec = (
            gate[:, 0:1] * title_vec
            + gate[:, 1:2] * abstract_vec
            + gate[:, 2:3] * category_vec
        )

        news_vec = self.out_norm(news_vec)
        return F.normalize(news_vec, dim=-1)


class UserEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.position_embedding = nn.Embedding(cfg.max_history_len, cfg.final_dim)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=cfg.final_dim,
            num_heads=8,
            dropout=cfg.dropout,
            batch_first=True,
        )

        self.dropout = nn.Dropout(cfg.dropout)
        self.attention = AdditiveAttention(cfg.final_dim, cfg.attention_dim)
        self.norm = nn.LayerNorm(cfg.final_dim)

        self.ffn = nn.Sequential(
            nn.Linear(cfg.final_dim, cfg.final_dim * 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.final_dim * 2, cfg.final_dim),
        )
        self.ffn_norm = nn.LayerNorm(cfg.final_dim)

    def forward(self, clicked_news_vecs, history_mask):
        batch_size, history_len, _ = clicked_news_vecs.shape

        positions = torch.arange(history_len, device=clicked_news_vecs.device).unsqueeze(0)
        x = clicked_news_vecs + self.position_embedding(positions)

        all_pad = (~history_mask).all(dim=1)
        safe_mask = history_mask.clone()

        if all_pad.any():
            safe_mask[all_pad, 0] = True

        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=~safe_mask
        )

        x = self.norm(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + self.dropout(ffn_out))

        user_vec = self.attention(x, safe_mask)

        if all_pad.any():
            user_vec[all_pad] = 0.0

        return F.normalize(user_vec, dim=-1)


class ImprovedNRMSv2(nn.Module):
    def __init__(
        self,
        vocab_size,
        category_size,
        title_matrix,
        abstract_matrix,
        category_matrix,
        popularity_matrix,
    ):
        super().__init__()

        self.register_buffer("title_matrix", torch.LongTensor(title_matrix))
        self.register_buffer("abstract_matrix", torch.LongTensor(abstract_matrix))
        self.register_buffer("category_matrix", torch.LongTensor(category_matrix))
        self.register_buffer("popularity_matrix", torch.FloatTensor(popularity_matrix))

        self.news_encoder = NewsEncoder(vocab_size, category_size)
        self.user_encoder = UserEncoder()

        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

        # 创新点4：最终打分加入可学习热度先验与类别匹配特征。
        # 注意：热度只来自 train clicks，不读取 dev label。
        self.popularity_weight = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.category_match_weight = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def get_news_features(self, news_indices):
        return (
            self.title_matrix[news_indices],
            self.abstract_matrix[news_indices],
            self.category_matrix[news_indices],
            self.popularity_matrix[news_indices],
        )

    def encode_news(self, news_indices):
        batch_size, news_num = news_indices.shape

        title, abstract, category, popularity = self.get_news_features(news_indices)

        title = title.view(batch_size * news_num, cfg.max_title_len)
        abstract = abstract.view(batch_size * news_num, cfg.max_abstract_len)
        category = category.view(batch_size * news_num)

        news_vec = self.news_encoder(title, abstract, category)
        return news_vec.view(batch_size, news_num, cfg.final_dim), popularity.view(batch_size, news_num), category.view(batch_size, news_num)

    def encode_user(self, history):
        history_mask = history != 0
        clicked_vecs, _, history_categories = self.encode_news(history)
        user_vec = self.user_encoder(clicked_vecs, history_mask)
        return user_vec, history_categories, history_mask

    def compute_category_match(self, history_categories, history_mask, candidate_categories):
        # history_categories: [B, H]
        # candidate_categories: [B, C]
        # 匹配程度 = 候选类别在用户历史类别中出现的比例。
        valid_hist = history_mask.float()
        hist_len = valid_hist.sum(dim=1, keepdim=True).clamp(min=1.0)

        match = (history_categories.unsqueeze(1) == candidate_categories.unsqueeze(-1)).float()
        match = match * valid_hist.unsqueeze(1)

        return match.sum(dim=-1) / hist_len

    def forward(self, user, history, candidate):
        del user

        user_vec, history_categories, history_mask = self.encode_user(history)
        candidate_vecs, candidate_popularity, candidate_categories = self.encode_news(candidate)

        semantic_scores = torch.bmm(candidate_vecs, user_vec.unsqueeze(-1)).squeeze(-1)
        semantic_scores = semantic_scores * self.logit_scale.exp().clamp(max=100.0)

        category_match = self.compute_category_match(
            history_categories,
            history_mask,
            candidate_categories
        )

        scores = (
            semantic_scores
            + self.popularity_weight * candidate_popularity
            + self.category_match_weight * category_match
        )

        return scores


def dcg_score(labels, scores, k):
    order = np.argsort(scores)[::-1]
    sorted_labels = np.take(labels, order[:k])
    discounts = np.log2(np.arange(len(sorted_labels)) + 2)
    return float(np.sum(np.asarray(sorted_labels, dtype=np.float32) / discounts))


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

    aucs, mrrs, ndcg5s, ndcg10s = [], [], [], []

    for sample in tqdm(dev_dataset.samples, desc="Evaluating"):
        user = torch.LongTensor([sample["user"]]).to(cfg.device)
        history = torch.LongTensor(sample["history"]).unsqueeze(0).to(cfg.device)
        candidate = torch.LongTensor(sample["candidate"]).unsqueeze(0).to(cfg.device)
        labels = np.asarray(sample["labels"], dtype=np.int64)

        scores = model(user, history, candidate).squeeze(0).detach().cpu().numpy()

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


def train_model(train_dataset, dev_dataset, metadata):
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )

    model = ImprovedNRMSv2(
        vocab_size=metadata["vocab_size"],
        category_size=metadata["category_size"],
        title_matrix=metadata["title_matrix"],
        abstract_matrix=metadata["abstract_matrix"],
        category_matrix=metadata["category_matrix"],
        popularity_matrix=metadata["popularity_matrix"],
    ).to(cfg.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_metrics = None
    best_auc = -1.0
    bad_epochs = 0
    history_rows = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        total_loss = 0.0
        valid_steps = 0
        nan_batches = 0

        for batch in tqdm(train_loader, desc=f"ImprovedNRMSv2 Epoch {epoch}"):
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
        metrics.update({
            "Model": "ImprovedNRMSv2-Gated-HardNeg-PopCat",
            "Epoch": epoch,
            "Loss": avg_loss,
            "NaN_Batches": nan_batches,
            "LR": optimizer.param_groups[0]["lr"],
            "popularity_weight": float(model.popularity_weight.detach().cpu()),
            "category_match_weight": float(model.category_match_weight.detach().cpu()),
        })

        history_rows.append(metrics.copy())
        print(metrics)

        pd.DataFrame(history_rows).to_csv(
            os.path.join(cfg.output_dir, "training_history.csv"),
            index=False,
            encoding="utf-8-sig",
        )

        scheduler.step(metrics["AUC"])

        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_metrics = metrics.copy()
            bad_epochs = 0

            torch.save(
                model.state_dict(),
                os.path.join(cfg.output_dir, "best_improved_nrms_v2.pt")
            )

            with open(os.path.join(cfg.output_dir, "best_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(best_metrics, f, ensure_ascii=False, indent=2)

            print("Saved best model.")
        else:
            bad_epochs += 1
            print(f"No improvement. bad_epochs={bad_epochs}/{cfg.patience}")

        if bad_epochs >= cfg.patience:
            print("Early stopping triggered.")
            break

    return best_metrics


def main():
    set_seed(cfg.seed)

    print(f"Using device: {cfg.device}")
    print("[Protocol] Official MIND ranking, ImprovedNRMSv2")
    print("[Design]")
    print("  1. Title + Abstract + Category gated fusion")
    print("  2. Hard negative sampling by category")
    print("  3. Train-only popularity prior")
    print("  4. User history category matching")
    print("  5. AdamW + label smoothing + LR scheduler + early stopping")

    train_news_df = read_news(cfg.train_news_path)
    dev_news_df = read_news(cfg.dev_news_path)
    train_behaviors_df = read_behaviors(cfg.train_behaviors_path)
    dev_behaviors_df = read_behaviors(cfg.dev_behaviors_path)

    print("train_news:", train_news_df.shape)
    print("dev_news:", dev_news_df.shape)
    print("train_behaviors:", train_behaviors_df.shape)
    print("dev_behaviors:", dev_behaviors_df.shape)

    word2idx = build_vocab(train_news_df)
    category2idx = build_category_map(train_news_df, dev_news_df)
    user2idx = build_user_map(train_behaviors_df)
    click_counter = build_train_click_popularity(train_behaviors_df)

    (
        news2idx,
        idx2news,
        title_matrix,
        abstract_matrix,
        category_matrix,
        popularity_matrix,
        news_id_to_category,
    ) = build_news_index(
        train_news_df,
        dev_news_df,
        word2idx,
        category2idx,
        click_counter,
    )

    train_dataset = TrainDataset(
        train_behaviors_df,
        news2idx,
        user2idx,
        category_matrix,
    )

    dev_dataset = DevRankingDataset(
        dev_behaviors_df,
        news2idx,
        user2idx,
    )

    print("train samples:", len(train_dataset))
    print("dev samples:", len(dev_dataset))

    metadata = {
        "vocab_size": len(word2idx),
        "category_size": len(category2idx),
        "title_matrix": title_matrix,
        "abstract_matrix": abstract_matrix,
        "category_matrix": category_matrix,
        "popularity_matrix": popularity_matrix,
    }

    with open(os.path.join(cfg.output_dir, "word2idx.json"), "w", encoding="utf-8") as f:
        json.dump(word2idx, f, ensure_ascii=False)

    with open(os.path.join(cfg.output_dir, "category2idx.json"), "w", encoding="utf-8") as f:
        json.dump(category2idx, f, ensure_ascii=False)

    best_metrics = train_model(train_dataset, dev_dataset, metadata)

    cols = [
        "Model",
        "AUC",
        "MRR",
        "nDCG@5",
        "nDCG@10",
        "Epoch",
        "Loss",
        "NaN_Batches",
        "LR",
        "popularity_weight",
        "category_match_weight",
    ]

    result_df = pd.DataFrame([best_metrics])[cols]

    print("\n===== Best Improved Result =====")
    print(result_df)

    out_path = os.path.join(cfg.output_dir, "improved_v2_results.csv")
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
