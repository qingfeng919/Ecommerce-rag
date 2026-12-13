"""评测：标题点查 + 场景语义查询，对比 BM25 / 语义 / 混合三路的命中率、MRR、Recall 与延迟。

所有指标与耗时均在本机真实运行测得，未使用任何外部参考数据。
"""
import json
import time
from pathlib import Path

import numpy as np

from retriever import HybridRetriever

OUT = Path(r"D:\latex\学习资料\ecommerce-rag\eval_results.json")

# 场景语义查询：刻意避开 desc 里的场景原词，制造关键词鸿沟。
# 每项为 (desc 中的场景原词, 自然语言查询)。
SCENE_QUERY = {
    "蓝牙耳机": [
        ("跑步运动", "健身锻炼时戴的蓝牙耳机"),
        ("通勤地铁", "上下班路上用的蓝牙耳机"),
        ("办公会议", "开会工作时用的蓝牙耳机"),
        ("游戏开黑", "电竞娱乐用的蓝牙耳机"),
    ],
    "智能手机": [
        ("拍照摄影", "喜欢随手记录生活的智能手机"),
        ("游戏娱乐", "玩大型手游的智能手机"),
        ("商务办公", "工作出差用的智能手机"),
        ("日常使用", "平时普通用的智能手机"),
    ],
    "笔记本电脑": [
        ("学生学习", "上网课写作业的笔记本电脑"),
        ("办公商务", "工作处理文档的笔记本电脑"),
        ("设计创作", "做图剪视频的笔记本电脑"),
        ("编程开发", "写代码跑程序的笔记本电脑"),
    ],
    "智能手表": [
        ("跑步健身", "锻炼运动时戴的智能手表"),
        ("户外运动", "出门爬山野外用的智能手表"),
        ("健康管理", "关注身体状态、监测体征的智能手表"),
        ("日常通勤", "平时上下班戴的智能手表"),
    ],
    "保温杯": [
        ("办公", "放在工位上用的保温杯"),
        ("上学", "带去课堂用的保温杯"),
        ("户外出行", "出门旅行带的保温杯"),
        ("健身", "运动锻炼时用的保温杯"),
    ],
    "跑步鞋": [
        ("长距离跑步", "长跑训练穿的跑步鞋"),
        ("日常慢跑", "平时随便跑跑穿的跑步鞋"),
        ("竞速比赛", "追求速度、参赛穿的跑步鞋"),
        ("通勤穿搭", "上下班日常穿的跑步鞋"),
    ],
    "双肩包": [
        ("上学通勤", "装书去课堂用的双肩包"),
        ("商务出差", "上班外勤用的双肩包"),
        ("旅行户外", "出门旅游用的双肩包"),
        ("运动健身", "锻炼时装东西用的双肩包"),
    ],
    "机械键盘": [
        ("办公打字", "工作录入文字用的机械键盘"),
        ("游戏电竞", "玩竞技对战的机械键盘"),
        ("编程开发", "写代码用的机械键盘"),
        ("桌面搭配", "放在电脑桌装饰用的机械键盘"),
    ],
}

MODES = ["bm25", "semantic", "rrf_equal", "hybrid"]


def hit_at_k(ranked, gt, k):
    return float(any(i in gt for i in ranked[:k]))


def reciprocal_rank(ranked, gt):
    for pos, i in enumerate(ranked):
        if i in gt:
            return 1.0 / (pos + 1)
    return 0.0


def recall_at_k(ranked, gt, k):
    return len(set(ranked[:k]) & gt) / len(gt)


def build_cases(retriever):
    """返回 point / scene 两组样本，每条含 query 和 ground truth 下标集合。"""
    # 标题点查：每个商品一条，目标即其自身
    point = [{"query": p["title"], "gt": {i}} for i, p in enumerate(retriever.products)]

    # 场景语义查询：同品类内 desc 含场景原词的商品即相关集合
    scene = []
    for category, items in SCENE_QUERY.items():
        same_cat = [
            (i, p) for i, p in enumerate(retriever.products)
            if p["category"] == category
        ]
        for scene_word, query in items:
            gt = {i for i, p in same_cat if scene_word in p["desc"]}
            scene.append({"query": query, "gt": gt, "scene": scene_word})
    return point, scene


def evaluate(retriever, cases, recall_k=5):
    results = {m: {"hit1": [], "hit3": [], "hit5": [], "mrr": [], "recall": [], "latency": []}
               for m in MODES}
    for mode in MODES:
        for case in cases:
            t0 = time.perf_counter()
            ranked = retriever.search(case["query"], mode=mode, top_k=5)
            dt = (time.perf_counter() - t0) * 1000
            gt = case["gt"]
            results[mode]["hit1"].append(hit_at_k(ranked, gt, 1))
            results[mode]["hit3"].append(hit_at_k(ranked, gt, 3))
            results[mode]["hit5"].append(hit_at_k(ranked, gt, 5))
            results[mode]["mrr"].append(reciprocal_rank(ranked, gt))
            results[mode]["recall"].append(recall_at_k(ranked, gt, recall_k))
            results[mode]["latency"].append(dt)

    summary = {}
    for mode in MODES:
        d = results[mode]
        summary[mode] = {
            "hit@1": round(float(np.mean(d["hit1"])), 4),
            "hit@3": round(float(np.mean(d["hit3"])), 4),
            "hit@5": round(float(np.mean(d["hit5"])), 4),
            "mrr": round(float(np.mean(d["mrr"])), 4),
            f"recall@{recall_k}": round(float(np.mean(d["recall"])), 4),
            "latency_mean_ms": round(float(np.mean(d["latency"])), 3),
            "latency_p95_ms": round(float(np.percentile(d["latency"], 95)), 3),
        }
    return summary


def latency_benchmark(retriever, cases):
    """单独做一次带 warmup 的延迟测量，避免冷启动偏差。"""
    bench = {}
    warm_queries = [c["query"] for c in cases[:10]]
    for mode in MODES:
        for q in warm_queries:                       # 预热
            retriever.search(q, mode=mode, top_k=5)
        ts = []
        for case in cases:
            t0 = time.perf_counter()
            retriever.search(case["query"], mode=mode, top_k=5)
            ts.append((time.perf_counter() - t0) * 1000)
        bench[mode] = {
            "mean_ms": round(float(np.mean(ts)), 3),
            "p95_ms": round(float(np.percentile(ts, 95)), 3),
        }
    return bench


def main():
    retriever = HybridRetriever()
    point, scene = build_cases(retriever)

    gt_sizes = [len(c["gt"]) for c in scene]
    print(f"点查样本：{len(point)} 条；场景语义样本：{len(scene)} 条；"
          f"场景相关商品数：最小 {min(gt_sizes)}，平均 {np.mean(gt_sizes):.1f}，最大 {max(gt_sizes)}")

    point_summary = evaluate(retriever, point)
    scene_summary = evaluate(retriever, scene)
    latency = latency_benchmark(retriever, point + scene)

    for name, summ in (("标题点查", point_summary), ("场景语义查询", scene_summary)):
        print(f"\n===== {name} =====")
        header = ["mode", "hit@1", "hit@3", "hit@5", "mrr", "recall@5", "mean_ms", "p95_ms"]
        print("{:9s}{:>8s}{:>8s}{:>8s}{:>8s}{:>10s}{:>10s}{:>9s}".format(*header))
        for m in MODES:
            s = summ[m]
            print("{:9s}{:>8.3f}{:>8.3f}{:>8.3f}{:>8.3f}{:>10.3f}{:>10.3f}{:>9.3f}".format(
                m, s["hit@1"], s["hit@3"], s["hit@5"], s["mrr"],
                s["recall@5"], s["latency_mean_ms"], s["latency_p95_ms"]))

    print("\n===== 延迟（预热后，全部样本）=====")
    for m in MODES:
        print(f"{m:9s} 平均 {latency[m]['mean_ms']:7.3f} ms，P95 {latency[m]['p95_ms']:7.3f} ms")

    payload = {
        "n_point": len(point),
        "n_scene": len(scene),
        "scene_gt_size": {"min": min(gt_sizes), "mean": round(float(np.mean(gt_sizes)), 2),
                          "max": max(gt_sizes)},
        "point": point_summary,
        "scene": scene_summary,
        "latency_warm": latency,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{OUT}")


if __name__ == "__main__":
    main()
