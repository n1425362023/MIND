# coding: utf-8
"""
train_pytorch_from_spark_preprocess.py

读取 Spark 预处理输出，然后用本地 PyTorch 训练 CFHybridNRMS。

运行：
python train_pytorch_from_spark_preprocess.py \
  --preprocess_dir output_spark_preprocess \
  --output_dir output_pytorch_from_spark
"""
import argparse
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class Config:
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 2026


cfg = Config()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_valid_part_file(path):
    """Spark output part file, excluding _SUCCESS/.crc/directories."""
    name = os.path.basename(path)
    if name == "_SUCCESS" or name.endswith(".crc") or name.startswith("."):
        return False
    if not name.startswith("part-"):
        return False
    return os.path.isfile(path)


def find_part_files(path):
    """
    Spark 默认输出文件通常没有 .json/.csv 后缀，而是：
        part-00000
        part-00001
        _SUCCESS
    所以这里只按 part-* 搜索，并过滤 _SUCCESS/.crc/目录。
    """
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
    """
    自动修复常见路径错误：
    1. 用户填 output_spark_preprocess，但实际在 spark_preprocess_pytorch_train/output_spark_preprocess。
    2. 用户填父目录，实际下面还有 preprocess_for_pytorch/output_spark_preprocess。
    3. 目录多套了一层。
    """
    preprocess_dir = os.path.normpath(preprocess_dir)

    if _has_required_preprocess_dirs(preprocess_dir):
        return preprocess_dir

    search_roots = [
        preprocess_dir,
        os.getcwd(),
        os.path.join(os.getcwd(), "spark_preprocess_pytorch_train"),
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
        "Cannot find valid Spark preprocess directory.\n"
        f"Given path: {preprocess_dir}\n"
        "Required structure:\n"
        "  preprocess_dir/metadata/part-00000\n"
        "  preprocess_dir/news_features/part-00000...\n"
        "  preprocess_dir/train_samples/part-00000...\n"
        "  preprocess_dir/dev_samples/part-00000\n"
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
        raise FileNotFoundError(
            f"No Spark part files found in {path}.\n"
            "Spark 输出一般是 part-00000，没有 .json 后缀。\n"
            "请确认 preprocess_dir 指向 metadata/news_features/train_samples/dev_samples 的上一级目录。"
        )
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
            dfs.append(pd.read_csv(fp))
        except pd.errors.EmptyDataError:
            pass

    df = pd.concat(dfs, axis=0).sort_values("news_idx")
    max_idx = int(df["news_idx"].max())
    title_len = len(str(df.iloc[0]["title_ids"]).split())

    title_matrix = np.zeros((max_idx + 1, title_len), dtype=np.int64)
    category_matrix = np.zeros(max_idx + 1, dtype=np.int64)
    subcategory_matrix = np.zeros(max_idx + 1, dtype=np.int64)
    popularity_matrix = np.zeros(max_idx + 1, dtype=np.float32)

    for _, row in df.iterrows():
        idx = int(row["news_idx"])
        title_matrix[idx] = np.asarray([int(x) for x in str(row["title_ids"]).split()], dtype=np.int64)
        category_matrix[idx] = int(row["category_idx"])
        subcategory_matrix[idx] = int(row["subcategory_idx"])
        popularity_matrix[idx] = float(row["popularity"])

    return title_matrix, category_matrix, subcategory_matrix, popularity_matrix


class TrainDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        negatives = x["negatives"]
        if len(negatives) >= cfg.negative_sample_num:
            sampled_negs = random.sample(negatives, cfg.negative_sample_num)
        else:
            sampled_negs = random.choices(negatives, k=cfg.negative_sample_num)

        candidate = [x["positive"]] + sampled_negs
        return {
            "user": torch.LongTensor([x["user"]]).squeeze(0),
            "history": torch.LongTensor(x["history"]),
            "candidate": torch.LongTensor(candidate),
            "target": torch.LongTensor([0]).squeeze(0)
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
    def __init__(self, vocab_size, category_size, subcategory_size):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, cfg.word_dim, padding_idx=0)
        self.self_attn = nn.MultiheadAttention(embed_dim=cfg.word_dim, num_heads=cfg.num_heads, batch_first=True)
        self.title_attention = AdditiveAttention(cfg.word_dim, cfg.attention_dim)
        self.category_embedding = nn.Embedding(category_size, cfg.category_dim, padding_idx=0)
        self.subcategory_embedding = nn.Embedding(subcategory_size, cfg.subcategory_dim, padding_idx=0)

        fusion_dim = cfg.word_dim + cfg.category_dim + cfg.subcategory_dim + 1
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
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=~safe_mask)
        title_vec = self.title_attention(attn_out, safe_mask)

        if all_pad.any():
            title_vec[all_pad] = 0.0

        category_vec = self.category_embedding(category_ids)
        subcategory_vec = self.subcategory_embedding(subcategory_ids)

        features = torch.cat([title_vec, category_vec, subcategory_vec, popularity.unsqueeze(-1)], dim=-1)
        return self.fusion(features)


class UserEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=cfg.final_dim, num_heads=8, batch_first=True)
        self.attention = AdditiveAttention(cfg.final_dim, cfg.attention_dim)

    def forward(self, clicked_news_vecs, history_mask):
        all_pad = (~history_mask).all(dim=1)
        safe_mask = history_mask.clone()
        if all_pad.any():
            safe_mask[all_pad, 0] = True

        attn_out, _ = self.self_attn(clicked_news_vecs, clicked_news_vecs, clicked_news_vecs, key_padding_mask=~safe_mask)
        user_vec = self.attention(attn_out, safe_mask)

        if all_pad.any():
            user_vec[all_pad] = 0.0
        return user_vec


class CFHybridNRMS(nn.Module):
    def __init__(self, vocab_size, user_size, news_size, category_size, subcategory_size,
                 title_matrix, category_matrix, subcategory_matrix, popularity_matrix, max_title_len):
        super().__init__()
        self.max_title_len = max_title_len
        self.register_buffer("title_matrix", torch.LongTensor(title_matrix))
        self.register_buffer("category_matrix", torch.LongTensor(category_matrix))
        self.register_buffer("subcategory_matrix", torch.LongTensor(subcategory_matrix))
        self.register_buffer("popularity_matrix", torch.FloatTensor(popularity_matrix))

        self.news_encoder = NewsEncoder(vocab_size, category_size, subcategory_size)
        self.user_encoder = UserEncoder()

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

        self.popularity_weight = nn.Parameter(torch.tensor(0.1))

    def get_news_features(self, news_indices):
        return (
            self.title_matrix[news_indices],
            self.category_matrix[news_indices],
            self.subcategory_matrix[news_indices],
            self.popularity_matrix[news_indices]
        )

    def encode_news(self, news_indices):
        batch_size, news_num = news_indices.shape
        title, category, subcategory, popularity = self.get_news_features(news_indices)

        title = title.view(batch_size * news_num, self.max_title_len)
        category = category.view(batch_size * news_num)
        subcategory = subcategory.view(batch_size * news_num)
        popularity_flat = popularity.view(batch_size * news_num)

        content_vec = self.news_encoder(title, category, subcategory, popularity_flat)
        cf_vec = self.news_cf_proj(self.news_cf_embedding(news_indices.view(-1)))

        news_vec = self.news_fusion(torch.cat([content_vec, cf_vec], dim=-1))
        news_vec = news_vec.view(batch_size, news_num, cfg.final_dim)
        popularity = popularity.view(batch_size, news_num)
        return news_vec, popularity

    def encode_user(self, user, history):
        history_mask = history != 0
        clicked_vecs, _ = self.encode_news(history)
        content_user_vec = self.user_encoder(clicked_vecs, history_mask)
        cf_user_vec = self.user_cf_proj(self.user_cf_embedding(user))
        user_vec = self.user_fusion(torch.cat([content_user_vec, cf_user_vec], dim=-1))
        return user_vec

    def forward(self, user, history, candidate):
        user_vec = self.encode_user(user, history)
        candidate_vecs, candidate_popularity = self.encode_news(candidate)
        scores = torch.bmm(candidate_vecs, user_vec.unsqueeze(-1)).squeeze(-1)
        scores = scores + self.popularity_weight * candidate_popularity
        return scores


def dcg_score(labels, scores, k):
    order = np.argsort(scores)[::-1]
    sorted_labels = np.take(labels, order[:k])
    gains = np.array(sorted_labels)
    discounts = np.log2(np.arange(len(sorted_labels)) + 2)
    return np.sum(gains / discounts)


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
        labels = np.array(sample["labels"], dtype=np.int64)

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


def check_tensor_nan(name, tensor):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"[NaN WARNING] {name} has NaN or Inf.")
        return True
    return False


def check_model_parameters(model):
    bad = False
    for name, param in model.named_parameters():
        if torch.isnan(param).any() or torch.isinf(param).any():
            print(f"[NaN WARNING] parameter {name} has NaN or Inf.")
            bad = True
        if param.grad is not None:
            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                print(f"[NaN WARNING] gradient {name} has NaN or Inf.")
                bad = True
    return bad


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def train(args):
    set_seed(cfg.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    args.preprocess_dir = resolve_preprocess_dir(args.preprocess_dir)

    print(f"Using device: {cfg.device}")
    print("[Pipeline] Spark preprocessing -> local PyTorch training")
    print("Preprocess dir:", args.preprocess_dir)
    debug_preprocess_dir(args.preprocess_dir)

    metadata = read_single_json_dir(os.path.join(args.preprocess_dir, "metadata"))
    title_matrix, category_matrix, subcategory_matrix, popularity_matrix = read_news_features(
        os.path.join(args.preprocess_dir, "news_features")
    )

    train_samples = read_jsonl_dir(os.path.join(args.preprocess_dir, "train_samples"))
    dev_samples = read_jsonl_dir(os.path.join(args.preprocess_dir, "dev_samples"))

    print("loaded train samples:", len(train_samples))
    print("loaded dev samples:", len(dev_samples))
    print("title_matrix:", title_matrix.shape)

    save_json(metadata, os.path.join(args.output_dir, "metadata.json"))

    train_dataset = TrainDataset(train_samples)
    dev_dataset = DevRankingDataset(dev_samples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        num_workers=0
    )

    model = CFHybridNRMS(
        vocab_size=int(metadata["vocab_size"]),
        user_size=int(metadata["user_size"]),
        news_size=int(metadata["news_size"]),
        category_size=int(metadata["category_size"]),
        subcategory_size=int(metadata["subcategory_size"]),
        title_matrix=title_matrix,
        category_matrix=category_matrix,
        subcategory_matrix=subcategory_matrix,
        popularity_matrix=popularity_matrix,
        max_title_len=int(metadata["max_title_len"])
    ).to(cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    best_auc = 0.0
    history_rows = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        valid_steps = 0
        nan_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            user = batch["user"].to(cfg.device)
            history = batch["history"].to(cfg.device)
            candidate = batch["candidate"].to(cfg.device)
            target = batch["target"].to(cfg.device)

            scores = model(user, history, candidate)

            if check_tensor_nan("train scores", scores):
                nan_batches += 1
                continue

            loss = criterion(scores, target)

            if torch.isnan(loss) or torch.isinf(loss):
                print("[NaN WARNING] loss NaN/Inf, skip batch.")
                nan_batches += 1
                continue

            optimizer.zero_grad()
            loss.backward()

            if check_model_parameters(model):
                optimizer.zero_grad()
                nan_batches += 1
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            valid_steps += 1

        avg_loss = total_loss / max(valid_steps, 1)

        print(f"\nEpoch {epoch}")
        print(f"Loss: {avg_loss:.6f}")
        print(f"NaN skipped batches: {nan_batches}")

        metrics = evaluate(model, dev_dataset)
        metrics.update({
            "Epoch": epoch,
            "Loss": avg_loss,
            "NaN_Batches": nan_batches
        })
        print(metrics)

        history_rows.append(metrics.copy())
        pd.DataFrame(history_rows).to_csv(
            os.path.join(args.output_dir, "training_history.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_official_cf_hybrid_nrms.pt"))
            save_json(metrics, os.path.join(args.output_dir, "best_metrics.json"))
            print("Saved best model.")

    print("Training finished.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocess_dir", default="output_spark_preprocess")
    parser.add_argument("--output_dir", default="output_pytorch_from_spark")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
