"""电商商品混合检索：BM25 关键词路 + BGE 语义路，自适应 RRF 融合。"""
import json
import math
from pathlib import Path

import jieba
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

BASE = Path(r"D:\latex\学习资料\ecommerce-rag")
DATA = BASE / "data" / "products.jsonl"
MODEL_DIR = BASE / "model"

RRF_K = 60          # RRF 平滑常数
RECALL_N = 40       # 每路参与融合的候选数
TOP_K = 5
GATE_CENTER = 13.0  # BM25 置信门控中心（点查与场景查询的分数间隔内）
GATE_TEMP = 1.0     # 门控陡度


def load_products():
    products = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            products.append(json.loads(line))
    return products


def doc_text(p):
    """把单个商品拼成一段检索文本。"""
    return f"{p['title']}，品类{p['category']}，品牌{p['brand']}，{p['desc']}"


class HybridRetriever:
    def __init__(self):
        self.products = load_products()
        self.texts = [doc_text(p) for p in self.products]
        self._build_bm25()
        self._build_vectors()

    # ---------- BM25 关键词路 ----------
    def _build_bm25(self):
        tokenized = [list(jieba.cut(t)) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

    def bm25_search(self, query, top_n=RECALL_N):
        scores = self.bm25.get_scores(list(jieba.cut(query)))
        order = np.argsort(scores)[::-1]
        return [int(i) for i in order[:top_n] if scores[i] > 0]

    # ---------- BGE 语义路 ----------
    def _build_vectors(self):
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        self.model = AutoModel.from_pretrained(str(MODEL_DIR))
        self.model.eval()
        self.doc_vecs = self._encode(self.texts)

    def _encode(self, texts, batch_size=32):
        vecs = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            )
            with torch.no_grad():
                out = self.model(**enc)
            cls = out.last_hidden_state[:, 0]                       # BGE v1.5 取 CLS
            cls = torch.nn.functional.normalize(cls, p=2, dim=1)   # L2 归一化
            vecs.append(cls.cpu().numpy())
        return np.concatenate(vecs, axis=0)

    def semantic_search(self, query, top_n=RECALL_N):
        qvec = self._encode([query])[0]
        sims = self.doc_vecs @ qvec                # 已归一化，点积即余弦相似度
        order = np.argsort(sims)[::-1]
        return [int(i) for i in order[:top_n]]

    # ---------- RRF 融合 ----------
    def bm25_gate(self, query):
        """根据 BM25 top1 分数计算门控系数 alpha：越接近 1 越信任关键词路。"""
        top1 = float(self.bm25.get_scores(list(jieba.cut(query))).max())
        return 1.0 / (1.0 + math.exp(-(top1 - GATE_CENTER) / GATE_TEMP))

    @staticmethod
    def _equal_rrf(rank_lists, top_k=TOP_K):
        """等权 RRF（基线）。"""
        scores = {}
        for ranked in rank_lists:
            for rank, idx in enumerate(ranked):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        return sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]

    def _adaptive_rrf(self, bm_rank, sem_rank, alpha, top_k=TOP_K):
        """按 BM25 置信度 alpha 对两路 RRF 加权。"""
        scores = {}
        for rank, idx in enumerate(bm_rank):
            scores[idx] = scores.get(idx, 0.0) + alpha / (RRF_K + rank + 1)
        for rank, idx in enumerate(sem_rank):
            scores[idx] = scores.get(idx, 0.0) + (1.0 - alpha) / (RRF_K + rank + 1)
        return sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]

    def search(self, query, top_k=TOP_K, mode="hybrid"):
        """mode: bm25 / semantic / rrf_equal / hybrid（自适应）。返回商品下标列表。"""
        if mode == "bm25":
            return self.bm25_search(query, top_n=top_k)
        if mode == "semantic":
            return self.semantic_search(query, top_n=top_k)
        bm_rank = self.bm25_search(query)
        sem_rank = self.semantic_search(query)
        if mode == "rrf_equal":
            return self._equal_rrf([bm_rank, sem_rank], top_k=top_k)
        alpha = self.bm25_gate(query)
        return self._adaptive_rrf(bm_rank, sem_rank, alpha, top_k=top_k)


if __name__ == "__main__":
    r = HybridRetriever()
    queries = [
        "通勤路上戴的蓝牙耳机",          # 语义/场景匹配，关键词不直接出现“通勤”
        "跑步穿的鞋子",
        "适合学生的轻薄笔记本",
        "续航久的机械键盘",
    ]
    for q in queries:
        print(f"\n问题：{q}")
        for mode in ("bm25", "semantic", "hybrid"):
            hits = [r.products[i]["title"] for i in r.search(q, mode=mode)]
            print(f"  {mode:8s} -> {hits[:3]}")
