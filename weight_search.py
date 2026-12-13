"""临时实验：加权 RRF 网格搜索，观察单一权重能否同时兼顾点查与场景查询。"""
import numpy as np

from retriever import HybridRetriever
from eval import build_cases, hit_at_k, reciprocal_rank

r = HybridRetriever()
point, scene = build_cases(r)


def ranked_lists(query):
    return r.bm25_search(query, top_n=40), r.semantic_search(query, top_n=40)


# 预计算每条样本的两路排名，避免重复编码
point_rl = [ranked_lists(c["query"]) for c in point]
scene_rl = [ranked_lists(c["query"]) for c in scene]


def weighted_rrf(bm, sem, w_sem, k=60, top_k=5):
    scores = {}
    for rank, idx in enumerate(bm):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(sem):
        scores[idx] = scores.get(idx, 0.0) + w_sem * 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]


def agg(cases, rls, w_sem):
    h1, mrr = [], []
    for case, (bm, sem) in zip(cases, rls):
        ranked = weighted_rrf(bm, sem, w_sem)
        h1.append(hit_at_k(ranked, case["gt"], 1))
        mrr.append(reciprocal_rank(ranked, case["gt"]))
    return np.mean(h1), np.mean(mrr)


print("w_sem | 点查hit@1 点查MRR | 场景hit@1 场景MRR")
for w in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    ph, pm = agg(point, point_rl, w)
    sh, sm = agg(scene, scene_rl, w)
    print(f"{w:5.2f} | {ph:9.3f} {pm:8.3f} | {sh:9.3f} {sm:8.3f}")
