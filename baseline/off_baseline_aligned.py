import os
import random
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    train_news_path = "dataset/MINDsmall_train/news.tsv"
    train_behaviors_path = "dataset/MINDsmall_train/behaviors.tsv"
    dev_news_path = "dataset/MINDsmall_dev/news.tsv"
    dev_behaviors_path = "dataset/MINDsmall_dev/behaviors.tsv"

    output_dir = "output_official_baselines"

    max_eval_samples = 5000       # 完整评估改成 None
    svd_dim = 64

    als_dim = 64
    als_epochs = 10
    als_reg = 0.1

    bpr_dim = 64
    bpr_epochs = 3
    bpr_batch_size = 2048
    bpr_steps_per_epoch = 2000
    bpr_lr = 1e-3

    seed = 2026
    device = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()
os.makedirs(cfg.output_dir, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(cfg.seed)


def read_news(path):
    cols = [
        "news_id", "category", "subcategory", "title",
        "abstract", "url", "title_entities", "abstract_entities"
    ]
    return pd.read_csv(path, sep="\t", names=cols, quoting=3, encoding="utf-8")


def read_behaviors(path):
    cols = ["impression_id", "user_id", "time", "history", "impressions"]
    df = pd.read_csv(path, sep="\t", names=cols, quoting=3, encoding="utf-8")
    df["history"] = df["history"].fillna("")
    df["impressions"] = df["impressions"].fillna("")
    return df


def parse_history(history):
    if not isinstance(history, str) or history.strip() == "":
        return []
    return history.strip().split()


def parse_impressions(impressions):
    candidates = []
    labels = []

    for item in str(impressions).split():
        if "-" not in item:
            continue
        nid, label = item.rsplit("-", 1)
        candidates.append(nid)
        labels.append(int(label))

    return candidates, labels


def build_train_interactions(train_news_df, train_behaviors_df):
    """
    只用 train_news + train_behaviors 构建训练交互。
    正反馈 = history + train impressions 中 label=1 的新闻。
    """
    train_news_ids = set(train_news_df["news_id"].dropna().tolist())

    user2idx = {}
    item2idx = {}
    idx2item = []

    def get_user(uid):
        if uid not in user2idx:
            user2idx[uid] = len(user2idx)
        return user2idx[uid]

    def get_item(nid):
        if nid not in item2idx:
            item2idx[nid] = len(item2idx)
            idx2item.append(nid)
        return item2idx[nid]

    user_pos = defaultdict(set)
    item_click_count = Counter()

    for _, row in tqdm(
        train_behaviors_df.iterrows(),
        total=len(train_behaviors_df),
        desc="Building train interactions"
    ):
        uid = row["user_id"]
        uidx = get_user(uid)

        history_items = parse_history(row["history"])
        candidates, labels = parse_impressions(row["impressions"])
        clicked_items = [nid for nid, y in zip(candidates, labels) if y == 1]

        for nid in history_items + clicked_items:
            if nid not in train_news_ids:
                continue

            iidx = get_item(nid)
            user_pos[uidx].add(iidx)
            item_click_count[nid] += 1

    rows, cols, data = [], [], []
    for u, items in user_pos.items():
        for i in items:
            rows.append(u)
            cols.append(i)
            data.append(1.0)

    user_item = csr_matrix(
        (data, (rows, cols)),
        shape=(len(user2idx), len(item2idx)),
        dtype=np.float32
    )

    print("train users:", len(user2idx))
    print("train items:", len(item2idx))
    print("train interactions:", len(data))

    return user2idx, item2idx, idx2item, user_pos, user_item, item_click_count


def build_dev_samples(dev_behaviors_df):
    samples = []

    for _, row in tqdm(
        dev_behaviors_df.iterrows(),
        total=len(dev_behaviors_df),
        desc="Building official dev ranking samples"
    ):
        candidates, labels = parse_impressions(row["impressions"])

        if len(candidates) <= 1:
            continue

        if sum(labels) == 0:
            continue

        samples.append({
            "user_id": row["user_id"],
            "history": parse_history(row["history"]),
            "candidates": candidates,
            "labels": labels
        })

    if cfg.max_eval_samples is not None:
        samples = samples[:cfg.max_eval_samples]
        print(f"use first {len(samples)} dev samples")

    return samples


def auc_score(labels, scores):
    if len(set(labels)) <= 1:
        return None
    return roc_auc_score(labels, scores)


def mrr_score(labels, scores):
    order = np.argsort(scores)[::-1]
    sorted_labels = np.take(labels, order)

    for rank, y in enumerate(sorted_labels, start=1):
        if y == 1:
            return 1.0 / rank

    return 0.0


def dcg_score(labels, scores, k):
    order = np.argsort(scores)[::-1]
    sorted_labels = np.take(labels, order[:k])

    discounts = np.log2(np.arange(len(sorted_labels)) + 2)
    gains = np.asarray(sorted_labels, dtype=np.float32)

    return float(np.sum(gains / discounts))


def ndcg_score(labels, scores, k):
    ideal = dcg_score(labels, labels, k)
    if ideal == 0:
        return 0.0
    return dcg_score(labels, scores, k) / ideal


def evaluate_model(name, score_func, dev_samples):
    aucs = []
    mrrs = []
    ndcg5s = []
    ndcg10s = []

    for sample in tqdm(dev_samples, desc=f"Evaluating {name}"):
        labels = np.array(sample["labels"], dtype=np.int64)
        scores = score_func(sample)

        auc = auc_score(labels, scores)
        if auc is not None:
            aucs.append(auc)

        mrrs.append(mrr_score(labels, scores))
        ndcg5s.append(ndcg_score(labels, scores, 5))
        ndcg10s.append(ndcg_score(labels, scores, 10))

    return {
        "AUC": float(np.mean(aucs)) if aucs else 0.0,
        "MRR": float(np.mean(mrrs)) if mrrs else 0.0,
        "nDCG@5": float(np.mean(ndcg5s)) if ndcg5s else 0.0,
        "nDCG@10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        "Model": name,
    }


# 与前面消融实验 ablation_summary.csv 对齐的统一输出列。
# 对传统 baseline 不适用的字段用 0 / False / "baseline" 占位。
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


def align_baseline_result(result, **kwargs):
    """
    把传统 baseline 的输出格式对齐到消融实验表头：
    AUC, MRR, nDCG@5, nDCG@10, Model, Epoch, Loss, ...
    """
    aligned = {
        "AUC": result.get("AUC", 0.0),
        "MRR": result.get("MRR", 0.0),
        "nDCG@5": result.get("nDCG@5", 0.0),
        "nDCG@10": result.get("nDCG@10", 0.0),
        "Model": result.get("Model", ""),
        "Epoch": kwargs.get("Epoch", 0),
        "Loss": kwargs.get("Loss", 0.0),
        "NaN_Batches": kwargs.get("NaN_Batches", 0),
        "LR": kwargs.get("LR", 0.0),
        "use_abstract": kwargs.get("use_abstract", False),
        "use_category": kwargs.get("use_category", False),
        "fusion": kwargs.get("fusion", "baseline"),
        "use_popularity": kwargs.get("use_popularity", False),
        "use_category_match": kwargs.get("use_category_match", False),
        "use_hard_negative": kwargs.get("use_hard_negative", False),
        "popularity_weight": kwargs.get("popularity_weight", 0.0),
        "category_match_weight": kwargs.get("category_match_weight", 0.0),
    }
    return aligned


def popularity_score_func(sample, item_click_count):
    scores = []

    for nid in sample["candidates"]:
        scores.append(float(np.log1p(item_click_count.get(nid, 0))))

    return np.array(scores, dtype=np.float32)


def build_item_cf_cache(user_item):
    item_pop = np.asarray(user_item.sum(axis=0)).ravel().astype(np.float32)
    item_norm = np.sqrt(item_pop + 1e-8)
    return item_norm


def item_cf_score_func(sample, item2idx, user_item, item_norm):
    hist_train_items = [
        item2idx[nid]
        for nid in sample["history"]
        if nid in item2idx
    ]

    scores = np.zeros(len(sample["candidates"]), dtype=np.float32)

    if len(hist_train_items) == 0:
        return scores

    num_items = user_item.shape[1]
    profile = np.zeros(num_items, dtype=np.float32)
    profile[hist_train_items] = 1.0

    cooc = user_item.T.dot(user_item.dot(profile))
    cooc = np.asarray(cooc).ravel().astype(np.float32)

    hist_norm = np.sqrt(len(hist_train_items)) + 1e-8
    train_scores = cooc / (item_norm * hist_norm + 1e-8)

    for j, nid in enumerate(sample["candidates"]):
        if nid in item2idx:
            scores[j] = train_scores[item2idx[nid]]

    return scores


def user_cf_score_func(sample, item2idx, user_item):
    hist_train_items = [
        item2idx[nid]
        for nid in sample["history"]
        if nid in item2idx
    ]

    scores = np.zeros(len(sample["candidates"]), dtype=np.float32)

    if len(hist_train_items) == 0:
        return scores

    num_items = user_item.shape[1]
    profile = np.zeros(num_items, dtype=np.float32)
    profile[hist_train_items] = 1.0

    user_sim = user_item.dot(profile)
    user_sim = np.asarray(user_sim).ravel().astype(np.float32)

    if user_sim.max() <= 0:
        return scores

    train_scores = user_item.T.dot(user_sim)
    train_scores = np.asarray(train_scores).ravel().astype(np.float32)

    for j, nid in enumerate(sample["candidates"]):
        if nid in item2idx:
            scores[j] = train_scores[item2idx[nid]]

    return scores


def train_svd(user_item):
    print("Training SVD...")
    svd = TruncatedSVD(n_components=cfg.svd_dim, random_state=cfg.seed)
    svd.fit(user_item)

    item_factors = svd.components_.T.astype(np.float32)
    print("SVD item factors:", item_factors.shape)

    return item_factors


def svd_score_func(sample, item2idx, item_factors):
    hist_train_items = [
        item2idx[nid]
        for nid in sample["history"]
        if nid in item2idx
    ]

    scores = np.zeros(len(sample["candidates"]), dtype=np.float32)

    if len(hist_train_items) == 0:
        return scores

    user_vec = item_factors[hist_train_items].mean(axis=0)
    train_scores = item_factors.dot(user_vec)

    for j, nid in enumerate(sample["candidates"]):
        if nid in item2idx:
            scores[j] = train_scores[item2idx[nid]]

    return scores


def train_als_explicit(user_item):
    """
    显式反馈 ALS。
    用 binary interaction 做近似训练。
    """
    print("Training ALS...")

    R = user_item.tocsr()
    Rt = R.T.tocsr()

    num_users, num_items = R.shape
    dim = cfg.als_dim
    reg = cfg.als_reg

    user_factors = 0.01 * np.random.randn(num_users, dim).astype(np.float32)
    item_factors = 0.01 * np.random.randn(num_items, dim).astype(np.float32)

    eye = np.eye(dim, dtype=np.float32) * reg

    user_items = [R[u].indices for u in range(num_users)]
    item_users = [Rt[i].indices for i in range(num_items)]

    for epoch in range(1, cfg.als_epochs + 1):
        for u in tqdm(range(num_users), desc=f"ALS user step {epoch}"):
            items = user_items[u]
            if len(items) == 0:
                continue

            Y = item_factors[items]
            A = Y.T @ Y + eye
            b = Y.sum(axis=0)
            user_factors[u] = np.linalg.solve(A, b)

        for i in tqdm(range(num_items), desc=f"ALS item step {epoch}"):
            users = item_users[i]
            if len(users) == 0:
                continue

            X = user_factors[users]
            A = X.T @ X + eye
            b = X.sum(axis=0)
            item_factors[i] = np.linalg.solve(A, b)

        print(f"ALS epoch {epoch} finished.")

    return user_factors, item_factors


def als_score_func(sample, user2idx, item2idx, user_factors, item_factors):
    uid = sample["user_id"]

    scores = np.zeros(len(sample["candidates"]), dtype=np.float32)

    if uid in user2idx:
        user_vec = user_factors[user2idx[uid]]
    else:
        hist_train_items = [
            item2idx[nid]
            for nid in sample["history"]
            if nid in item2idx
        ]

        if len(hist_train_items) == 0:
            return scores

        user_vec = item_factors[hist_train_items].mean(axis=0)

    for j, nid in enumerate(sample["candidates"]):
        if nid in item2idx:
            scores[j] = np.dot(user_vec, item_factors[item2idx[nid]])

    return scores


class BPRMF(nn.Module):
    def __init__(self, num_users, num_items, dim):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, dim)
        self.item_emb = nn.Embedding(num_items, dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, users, pos_items, neg_items):
        u = self.user_emb(users)
        p = self.item_emb(pos_items)
        n = self.item_emb(neg_items)

        pos_score = (u * p).sum(dim=-1)
        neg_score = (u * n).sum(dim=-1)

        return pos_score, neg_score


def train_bpr(user_pos, num_users, num_items):
    print("Training BPR-MF...")

    model = BPRMF(num_users, num_items, cfg.bpr_dim).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.bpr_lr)

    users = list(user_pos.keys())

    for epoch in range(1, cfg.bpr_epochs + 1):
        total_loss = 0.0

        for _ in tqdm(range(cfg.bpr_steps_per_epoch), desc=f"BPR Epoch {epoch}"):
            batch_users = random.choices(users, k=cfg.bpr_batch_size)
            pos_items = []
            neg_items = []

            for u in batch_users:
                pos = random.choice(tuple(user_pos[u]))

                while True:
                    neg = np.random.randint(0, num_items)
                    if neg not in user_pos[u]:
                        break

                pos_items.append(pos)
                neg_items.append(neg)

            users_t = torch.LongTensor(batch_users).to(cfg.device)
            pos_t = torch.LongTensor(pos_items).to(cfg.device)
            neg_t = torch.LongTensor(neg_items).to(cfg.device)

            pos_score, neg_score = model(users_t, pos_t, neg_t)
            loss = -F.logsigmoid(pos_score - neg_score).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"BPR epoch {epoch}, loss={total_loss / cfg.bpr_steps_per_epoch:.6f}")

    return model


@torch.no_grad()
def bpr_score_func(sample, model, user2idx, item2idx):
    scores = np.zeros(len(sample["candidates"]), dtype=np.float32)

    if sample["user_id"] in user2idx:
        uidx = user2idx[sample["user_id"]]
        user_vec = model.user_emb(torch.LongTensor([uidx]).to(cfg.device)).squeeze(0)
    else:
        hist_items = [
            item2idx[nid]
            for nid in sample["history"]
            if nid in item2idx
        ]

        if len(hist_items) == 0:
            return scores

        hist_t = torch.LongTensor(hist_items).to(cfg.device)
        user_vec = model.item_emb(hist_t).mean(dim=0)

    cand_train_idx = []
    cand_positions = []

    for j, nid in enumerate(sample["candidates"]):
        if nid in item2idx:
            cand_positions.append(j)
            cand_train_idx.append(item2idx[nid])

    if len(cand_train_idx) == 0:
        return scores

    cand_t = torch.LongTensor(cand_train_idx).to(cfg.device)
    item_vecs = model.item_emb(cand_t)

    cand_scores = torch.matmul(item_vecs, user_vec).detach().cpu().numpy()

    for pos, s in zip(cand_positions, cand_scores):
        scores[pos] = s

    return scores


def main():
    print(f"Using device: {cfg.device}")
    print("[Protocol] Official MIND ranking baseline")
    print("Train: train_news + train_behaviors.")
    print("Test: dev impressions candidates are given; labels are only used for evaluation.")

    train_news = read_news(cfg.train_news_path)
    train_beh = read_behaviors(cfg.train_behaviors_path)
    dev_beh = read_behaviors(cfg.dev_behaviors_path)

    user2idx, item2idx, idx2item, user_pos, user_item, item_click_count = build_train_interactions(
        train_news,
        train_beh
    )

    dev_samples = build_dev_samples(dev_beh)

    results = []

    pop_result = evaluate_model(
        "Popularity",
        lambda s: popularity_score_func(s, item_click_count),
        dev_samples
    )
    results.append(
        align_baseline_result(
            pop_result,
            fusion="popularity",
            use_popularity=True,
            popularity_weight=1.0
        )
    )

    item_norm = build_item_cf_cache(user_item)

    itemcf_result = evaluate_model(
        "Item-CF",
        lambda s: item_cf_score_func(s, item2idx, user_item, item_norm),
        dev_samples
    )
    results.append(
        align_baseline_result(
            itemcf_result,
            fusion="item_cf"
        )
    )

    usercf_result = evaluate_model(
        "User-CF",
        lambda s: user_cf_score_func(s, item2idx, user_item),
        dev_samples
    )
    results.append(
        align_baseline_result(
            usercf_result,
            fusion="user_cf"
        )
    )

    item_factors = train_svd(user_item)

    svd_result = evaluate_model(
        "SVD",
        lambda s: svd_score_func(s, item2idx, item_factors),
        dev_samples
    )
    results.append(
        align_baseline_result(
            svd_result,
            fusion="svd",
            Epoch=1
        )
    )

    als_user_factors, als_item_factors = train_als_explicit(user_item)

    als_result = evaluate_model(
        "ALS",
        lambda s: als_score_func(s, user2idx, item2idx, als_user_factors, als_item_factors),
        dev_samples
    )
    results.append(
        align_baseline_result(
            als_result,
            fusion="als",
            Epoch=cfg.als_epochs,
            LR=0.0
        )
    )

    bpr_model = train_bpr(
        user_pos=user_pos,
        num_users=user_item.shape[0],
        num_items=user_item.shape[1]
    )

    bpr_result = evaluate_model(
        "BPR-MF",
        lambda s: bpr_score_func(s, bpr_model, user2idx, item2idx),
        dev_samples
    )
    results.append(
        align_baseline_result(
            bpr_result,
            fusion="bpr_mf",
            Epoch=cfg.bpr_epochs,
            LR=cfg.bpr_lr
        )
    )

    df = pd.DataFrame(results)

    # 强制列顺序与 ablation_summary.csv 一致，方便直接 concat / 对比。
    df = df[ALIGNED_COLUMNS]

    print("\n===== Official ranking baseline results aligned with ablation table =====")
    print(df)

    out_path = os.path.join(cfg.output_dir, "official_ranking_baseline_results.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("Saved:", out_path)

    # 额外保存一个更明确的文件名，避免和旧版本混淆。
    aligned_out_path = os.path.join(cfg.output_dir, "official_ranking_baseline_results_aligned.csv")
    df.to_csv(aligned_out_path, index=False, encoding="utf-8-sig")
    print("Saved:", aligned_out_path)


if __name__ == "__main__":
    main()