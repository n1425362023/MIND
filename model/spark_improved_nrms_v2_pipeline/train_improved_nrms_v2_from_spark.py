# coding: utf-8
"""
train_improved_nrms_v2_from_spark.py

读取 spark_preprocess_improved_nrms_v2.py 的输出，
在本地 / GPU 环境训练 ImprovedNRMSv2。

也就是：
    Spark 负责预处理；
    PyTorch 负责 ImprovedNRMSv2 创新模型训练。

运行：
python train_improved_nrms_v2_from_spark.py ^
  --preprocess_dir output_spark_improved_preprocess ^
  --output_dir output_improved_from_spark
"""

import argparse
import glob
import json
import os
import random
import re

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class Config:
    word_dim = 128
    num_heads = 8
    attention_dim = 200
    category_dim = 48
    final_dim = 160

    batch_size = 64
    epochs = 4
    lr = 2e-4
    weight_decay = 1e-5
    negative_sample_num = 4
    dropout = 0.3
    grad_clip = 5.0
    label_smoothing = 0.05
    patience = 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 2026


cfg = Config()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_valid_part_file(path):
    name = os.path.basename(path)
    if name == "_SUCCESS" or name.endswith(".crc") or name.startswith("."):
        return False
    if not name.startswith("part-"):
        return False
    return os.path.isfile(path)


def find_part_files(path):
    path = os.path.normpath(path)
    if os.path.isfile(path):
        return [path] if _is_valid_part_file(path) else []
    files = []
    files.extend(glob.glob(os.path.join(path, "part-*")))
    files.extend(glob.glob(os.path.join(path, "*", "part-*")))
    files = sorted(set(f for f in files if _is_valid_part_file(f)))
    return files


def _has_required_preprocess_dirs(path):
    required = ["metadata", "news_features", "train_samples", "dev_samples"]
    return all(os.path.isdir(os.path.join(path, x)) for x in required)


def resolve_preprocess_dir(preprocess_dir):
    preprocess_dir = os.path.normpath(preprocess_dir)
    if _has_required_preprocess_dirs(preprocess_dir):
        return preprocess_dir

    search_roots = [
        preprocess_dir,
        os.getcwd(),
        os.path.join(os.getcwd(), "spark_improved_nrms_v2_pipeline"),
    ]

    candidates = []
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for p in glob.glob(os.path.join(root, "**"), recursive=True):
            if os.path.isdir(p) and _has_required_preprocess_dirs(p):
                candidates.append(os.path.normpath(p))

    candidates = sorted(set(candidates))
    if candidates:
        print("[Path Fix] 原 preprocess_dir 无效:", preprocess_dir)
        print("[Path Fix] 自动使用:", candidates[0])
        return candidates[0]

    raise FileNotFoundError(
        "Cannot find valid Spark preprocess directory. Required:\n"
        "  preprocess_dir/metadata/part-00000\n"
        "  preprocess_dir/news_features/part-00000\n"
        "  preprocess_dir/train_samples/part-xxxxx\n"
        "  preprocess_dir/dev_samples/part-00000\n"
        f"Given: {preprocess_dir}"
    )


def debug_preprocess_dir(preprocess_dir):
    print("\n[Preprocess Directory Check]")
    print("preprocess_dir:", preprocess_dir)
    for sub in ["metadata", "news_features", "train_samples", "dev_samples"]:
        sub_path = os.path.join(preprocess_dir, sub)
        files = find_part_files(sub_path)
        print(f"  {sub}: {len(files)} part files")
        if files:
            print("    first:", files[0])
    print()


def read_single_json_dir(path):
    files = find_part_files(path)
    if not files:
        raise FileNotFoundError(f"No part files found in {path}")
    with open(files[0], "r", encoding="utf-8") as f:
        line = f.readline().strip()
        if not line:
            raise ValueError(f"Empty metadata file: {files[0]}")
        return json.loads(line)


def read_jsonl_dir(path):
    files = find_part_files(path)
    if not files:
        raise FileNotFoundError(f"No part files found in {path}")

    rows = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def read_news_features(path):
    files = find_part_files(path)
    if not files:
        raise FileNotFoundError(f"No csv part files found in {path}")

    dfs = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
            if len(df) > 0:
                dfs.append(df)
        except pd.errors.EmptyDataError:
            pass

    if not dfs:
        raise ValueError(f"No valid news feature csv in {path}")

    df = pd.concat(dfs, axis=0).sort_values("news_idx")
    max_idx = int(df["news_idx"].max())

    title_len = len(str(df.iloc[0]["title_ids"]).split())
    abstract_len = len(str(df.iloc[0]["abstract_ids"]).split())

    title_matrix = np.zeros((max_idx + 1, title_len), dtype=np.int64)
    abstract_matrix = np.zeros((max_idx + 1, abstract_len), dtype=np.int64)
    category_matrix = np.zeros(max_idx + 1, dtype=np.int64)
    popularity_matrix = np.zeros(max_idx + 1, dtype=np.float32)

    for _, row in df.iterrows():
        idx = int(row["news_idx"])
        title_matrix[idx] = np.asarray([int(x) for x in str(row["title_ids"]).split()], dtype=np.int64)
        abstract_matrix[idx] = np.asarray([int(x) for x in str(row["abstract_ids"]).split()], dtype=np.int64)
        category_matrix[idx] = int(row["category_idx"])
        popularity_matrix[idx] = float(row["popularity"])

    return title_matrix, abstract_matrix, category_matrix, popularity_matrix


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_]+", "_", name)


class TrainDataset(Dataset):
    def __init__(self, samples, use_hard_negative=False):
        self.samples = samples
        self.use_hard_negative = use_hard_negative

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        negatives = x["negatives"]

        if not self.use_hard_negative:
            if len(negatives) >= cfg.negative_sample_num:
                sampled_negs = random.sample(negatives, cfg.negative_sample_num)
            else:
                sampled_negs = random.choices(negatives, k=cfg.negative_sample_num)
        else:
            sampled_negs = []
            pos_cat = x.get("positive_cat", 1)
            neg_by_cat = x.get("neg_by_cat", {})
            same_cat_negs = neg_by_cat.get(str(pos_cat), [])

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
    def __init__(self, samples):
        self.samples = samples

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

        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=~safe_mask)
        x = self.norm(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + self.dropout(ffn_out))

        vec = self.attention(x, safe_mask)

        if all_pad.any():
            vec[all_pad] = 0.0

        return vec


class NewsEncoder(nn.Module):
    def __init__(self, vocab_size, category_size, ablation_cfg):
        super().__init__()
        self.use_abstract = ablation_cfg["use_abstract"]
        self.use_category = ablation_cfg["use_category"]
        self.fusion = ablation_cfg["fusion"]

        self.word_embedding = nn.Embedding(vocab_size, cfg.word_dim, padding_idx=0)
        self.title_encoder = TextEncoder(self.word_embedding)

        if self.use_abstract:
            self.abstract_encoder = TextEncoder(self.word_embedding)
        else:
            self.abstract_encoder = None

        if self.use_category:
            self.category_embedding = nn.Embedding(category_size, cfg.category_dim, padding_idx=0)
        else:
            self.category_embedding = None

        self.title_proj = nn.Linear(cfg.word_dim, cfg.final_dim)

        if self.use_abstract:
            self.abstract_proj = nn.Linear(cfg.word_dim, cfg.final_dim)

        if self.use_category:
            self.category_proj = nn.Linear(cfg.category_dim, cfg.final_dim)

        active_parts = 1
        if self.use_abstract:
            active_parts += 1
        if self.use_category:
            active_parts += 1

        if self.fusion == "gated":
            self.gate = nn.Sequential(
                nn.Linear(cfg.final_dim * active_parts, cfg.final_dim),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.final_dim, active_parts)
            )
            self.concat_fusion = None
        else:
            self.gate = None
            self.concat_fusion = nn.Sequential(
                nn.Linear(cfg.final_dim * active_parts, cfg.final_dim),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
                nn.LayerNorm(cfg.final_dim),
                nn.Linear(cfg.final_dim, cfg.final_dim),
            )

        self.out_norm = nn.LayerNorm(cfg.final_dim)

    def forward(self, title_words, abstract_words, category_ids):
        vecs = []

        title_vec = self.title_proj(self.title_encoder(title_words))
        vecs.append(title_vec)

        if self.use_abstract:
            abstract_vec = self.abstract_proj(self.abstract_encoder(abstract_words))
            vecs.append(abstract_vec)

        if self.use_category:
            category_vec = self.category_proj(self.category_embedding(category_ids))
            vecs.append(category_vec)

        concat = torch.cat(vecs, dim=-1)

        if self.fusion == "gated":
            gate = torch.softmax(self.gate(concat), dim=-1)
            stacked = torch.stack(vecs, dim=1)
            news_vec = (gate.unsqueeze(-1) * stacked).sum(dim=1)
        else:
            news_vec = self.concat_fusion(concat)

        news_vec = self.out_norm(news_vec)
        return F.normalize(news_vec, dim=-1)


class UserEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.position_embedding = nn.Embedding(50, cfg.final_dim)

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

        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=~safe_mask)
        x = self.norm(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + self.dropout(ffn_out))

        user_vec = self.attention(x, safe_mask)

        if all_pad.any():
            user_vec[all_pad] = 0.0

        return F.normalize(user_vec, dim=-1)


class SparkImprovedNRMSv2(nn.Module):
    def __init__(
        self,
        vocab_size,
        category_size,
        title_matrix,
        abstract_matrix,
        category_matrix,
        popularity_matrix,
        ablation_cfg,
    ):
        super().__init__()
        self.ablation_cfg = ablation_cfg
        self.use_popularity = ablation_cfg["use_popularity"]
        self.use_category_match = ablation_cfg["use_category_match"]

        self.register_buffer("title_matrix", torch.LongTensor(title_matrix))
        self.register_buffer("abstract_matrix", torch.LongTensor(abstract_matrix))
        self.register_buffer("category_matrix", torch.LongTensor(category_matrix))
        self.register_buffer("popularity_matrix", torch.FloatTensor(popularity_matrix))

        self.news_encoder = NewsEncoder(vocab_size, category_size, ablation_cfg)
        self.user_encoder = UserEncoder()

        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

        if self.use_popularity:
            self.popularity_weight = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        else:
            self.register_buffer("popularity_weight", torch.tensor(0.0))

        if self.use_category_match:
            self.category_match_weight = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        else:
            self.register_buffer("category_match_weight", torch.tensor(0.0))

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

        title = title.view(batch_size * news_num, title.shape[-1])
        abstract = abstract.view(batch_size * news_num, abstract.shape[-1])
        category_flat = category.view(batch_size * news_num)

        news_vec = self.news_encoder(title, abstract, category_flat)

        return (
            news_vec.view(batch_size, news_num, cfg.final_dim),
            popularity.view(batch_size, news_num),
            category.view(batch_size, news_num),
        )

    def encode_user(self, history):
        history_mask = history != 0
        clicked_vecs, _, history_categories = self.encode_news(history)
        user_vec = self.user_encoder(clicked_vecs, history_mask)
        return user_vec, history_categories, history_mask

    def compute_category_match(self, history_categories, history_mask, candidate_categories):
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

        scores = semantic_scores

        if self.use_popularity:
            scores = scores + self.popularity_weight * candidate_popularity

        if self.use_category_match:
            category_match = self.compute_category_match(
                history_categories,
                history_mask,
                candidate_categories
            )
            scores = scores + self.category_match_weight * category_match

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

    for sample in tqdm(dev_dataset.samples, desc="Official ranking evaluation"):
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


ALIGNED_COLUMNS = [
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


def train_one(args, train_samples, dev_samples, metadata, matrices, ablation_cfg):
    set_seed(cfg.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    title_matrix, abstract_matrix, category_matrix, popularity_matrix = matrices

    train_dataset = TrainDataset(
        train_samples,
        use_hard_negative=ablation_cfg["use_hard_negative"]
    )
    dev_dataset = DevRankingDataset(dev_samples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        num_workers=0,
        pin_memory=(cfg.device == "cuda"),
    )

    model = SparkImprovedNRMSv2(
        vocab_size=int(metadata["vocab_size"]),
        category_size=int(metadata["category_size"]),
        title_matrix=title_matrix,
        abstract_matrix=abstract_matrix,
        category_matrix=category_matrix,
        popularity_matrix=popularity_matrix,
        ablation_cfg=ablation_cfg,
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

    best_auc = -1.0
    best_metrics = None
    bad_epochs = 0
    history_rows = []

    name = ablation_cfg["name"]
    print("\n" + "=" * 80)
    print("Training:", name)
    print(ablation_cfg)
    print("=" * 80)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        valid_steps = 0
        nan_batches = 0

        for batch in tqdm(train_loader, desc=f"{name} Epoch {epoch}"):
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
            "Model": name,
            "Epoch": epoch,
            "Loss": avg_loss,
            "NaN_Batches": nan_batches,
            "LR": optimizer.param_groups[0]["lr"],
            "use_abstract": ablation_cfg["use_abstract"],
            "use_category": ablation_cfg["use_category"],
            "fusion": ablation_cfg["fusion"],
            "use_popularity": ablation_cfg["use_popularity"],
            "use_category_match": ablation_cfg["use_category_match"],
            "use_hard_negative": ablation_cfg["use_hard_negative"],
            "popularity_weight": float(model.popularity_weight.detach().cpu()),
            "category_match_weight": float(model.category_match_weight.detach().cpu()),
        })

        history_rows.append(metrics.copy())
        print(metrics)

        history_path = os.path.join(args.output_dir, f"training_history_{safe_name(name)}.csv")
        pd.DataFrame(history_rows)[ALIGNED_COLUMNS].to_csv(history_path, index=False, encoding="utf-8-sig")

        scheduler.step(metrics["AUC"])

        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_metrics = metrics.copy()
            bad_epochs = 0

            torch.save(
                model.state_dict(),
                os.path.join(args.output_dir, f"best_{safe_name(name)}.pt")
            )

            with open(os.path.join(args.output_dir, f"best_{safe_name(name)}.json"), "w", encoding="utf-8") as f:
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocess_dir", default="output_spark_improved_preprocess")
    parser.add_argument("--output_dir", default="output_improved_from_spark")
    parser.add_argument(
        "--model_variant",
        default="Gated_Pop_CatMatch",
        choices=[
            "TitleOnly_NRMS",
            "TitleAbs_NRMS",
            "TitleAbsCat_Concat",
            "TitleAbsCat_Gated",
            "Gated_Pop",
            "Gated_CatMatch",
            "Gated_Pop_CatMatch",
            "Full_Gated_HardNeg_Pop_CatMatch",
            "all"
        ]
    )
    args = parser.parse_args()

    set_seed(cfg.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    args.preprocess_dir = resolve_preprocess_dir(args.preprocess_dir)

    print(f"Using device: {cfg.device}")
    print("[Pipeline] Spark preprocessing -> ImprovedNRMSv2 local PyTorch training")
    print("preprocess_dir:", args.preprocess_dir)
    debug_preprocess_dir(args.preprocess_dir)

    metadata = read_single_json_dir(os.path.join(args.preprocess_dir, "metadata"))
    matrices = read_news_features(os.path.join(args.preprocess_dir, "news_features"))
    train_samples = read_jsonl_dir(os.path.join(args.preprocess_dir, "train_samples"))
    dev_samples = read_jsonl_dir(os.path.join(args.preprocess_dir, "dev_samples"))

    print("loaded train samples:", len(train_samples))
    print("loaded dev samples:", len(dev_samples))
    print("title_matrix:", matrices[0].shape)
    print("abstract_matrix:", matrices[1].shape)

    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False)

    ablation_configs = [
        {
            "name": "TitleOnly_NRMS",
            "use_abstract": False,
            "use_category": False,
            "fusion": "concat",
            "use_popularity": False,
            "use_category_match": False,
            "use_hard_negative": False,
        },
        {
            "name": "TitleAbs_NRMS",
            "use_abstract": True,
            "use_category": False,
            "fusion": "concat",
            "use_popularity": False,
            "use_category_match": False,
            "use_hard_negative": False,
        },
        {
            "name": "TitleAbsCat_Concat",
            "use_abstract": True,
            "use_category": True,
            "fusion": "concat",
            "use_popularity": False,
            "use_category_match": False,
            "use_hard_negative": False,
        },
        {
            "name": "TitleAbsCat_Gated",
            "use_abstract": True,
            "use_category": True,
            "fusion": "gated",
            "use_popularity": False,
            "use_category_match": False,
            "use_hard_negative": False,
        },
        {
            "name": "Gated_Pop",
            "use_abstract": True,
            "use_category": True,
            "fusion": "gated",
            "use_popularity": True,
            "use_category_match": False,
            "use_hard_negative": False,
        },
        {
            "name": "Gated_CatMatch",
            "use_abstract": True,
            "use_category": True,
            "fusion": "gated",
            "use_popularity": False,
            "use_category_match": True,
            "use_hard_negative": False,
        },
        {
            "name": "Gated_Pop_CatMatch",
            "use_abstract": True,
            "use_category": True,
            "fusion": "gated",
            "use_popularity": True,
            "use_category_match": True,
            "use_hard_negative": False,
        },
        {
            "name": "Full_Gated_HardNeg_Pop_CatMatch",
            "use_abstract": True,
            "use_category": True,
            "fusion": "gated",
            "use_popularity": True,
            "use_category_match": True,
            "use_hard_negative": True,
        },
    ]

    if args.model_variant == "all":
        selected = ablation_configs
    else:
        selected = [c for c in ablation_configs if c["name"] == args.model_variant]

    all_results = []

    for ablation_cfg in selected:
        best = train_one(
            args=args,
            train_samples=train_samples,
            dev_samples=dev_samples,
            metadata=metadata,
            matrices=matrices,
            ablation_cfg=ablation_cfg,
        )
        all_results.append(best)

        summary_df = pd.DataFrame(all_results)[ALIGNED_COLUMNS]
        summary_df = summary_df.sort_values("AUC", ascending=False)
        summary_df.to_csv(
            os.path.join(args.output_dir, "spark_improved_ablation_summary.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        print("\n===== Current Summary =====")
        print(summary_df)

    print("Training finished. Output:", args.output_dir)


if __name__ == "__main__":
    main()
