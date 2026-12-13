"""诊断：BM25 置信度信号在点查与场景查询上的可分性。"""
import jieba
import numpy as np

from retriever import HybridRetriever
from eval import build_cases

r = HybridRetriever()
point, scene = build_cases(r)

# 语料中出现过的所有词项
vocab = set()
for p in r.products:
    vocab.update(jieba.cut(p["title"]))
    vocab.update(jieba.cut(p["desc"]))

STOP = {"，", "的", " ", "时", "用", "戴", "穿"}


def features(query):
    toks = [t for t in jieba.cut(query) if t.strip() and t not in STOP]
    scores = r.bm25.get_scores(list(jieba.cut(query)))
    top1 = float(scores.max())
    ordered = np.sort(scores)[::-1]
    gap = top1 - float(ordered[1])          # top1 与第二名间隔
    hit_ratio = sum(t in vocab for t in toks) / max(len(toks), 1)
    return top1, gap, hit_ratio


def show(name, cases):
    top1s, gaps, hits = [], [], []
    for c in cases:
        a, b, h = features(c["query"])
        top1s.append(a); gaps.append(b); hits.append(h)
    print(f"\n{name}（n={len(cases)}）")
    for nm, arr in (("bm25_top1", top1s), ("top1_gap", gaps), ("token_hit_ratio", hits)):
        arr = np.array(arr)
        print(f"  {nm:15s} min={arr.min():6.3f} p25={np.percentile(arr,25):6.3f} "
              f"median={np.median(arr):6.3f} p75={np.percentile(arr,75):6.3f} max={arr.max():6.3f}")


show("标题点查", point)
show("场景语义查询", scene)
