"""混合检索 + DeepSeek 生成：证据约束作答，资料不足时拒答。"""
from pathlib import Path

from openai import OpenAI

from retriever import HybridRetriever, TOP_K

ENV = Path(r"D:\latex\学习资料\simple-agent\.env")
key = next(
    line.split("=", 1)[1].strip()
    for line in ENV.read_text(encoding="utf-8").splitlines()
    if line.startswith("DEEPSEEK_API_KEY")
)
client = OpenAI(api_key=key, base_url="https://api.deepseek.com")

RETRIEVER = HybridRetriever()


def build_evidence(indexes):
    lines = []
    for i, idx in enumerate(indexes):
        p = RETRIEVER.products[idx]
        lines.append(
            f"[商品{i + 1}｜编号{p['id']}] 名称：{p['title']}；品类：{p['category']}；"
            f"品牌：{p['brand']}；价格：{p['price']}元；描述：{p['desc']}"
        )
    return "\n".join(lines)


SYSTEM_RULE = (
    "你是电商购物助手，只能依据给出的商品资料回答。要求：\n"
    "1. 商品资料里没有写明的信息，直接回答“根据现有商品资料无法确定”，不要推测或编造参数、价格、库存。\n"
    "2. 推荐类问题从资料中挑选，并结合描述里的使用场景说明理由。\n"
    "3. 回答末尾用括号标注引用的商品编号，如（引用：P0003、P0012）。"
)


def answer(question, mode="hybrid", top_k=TOP_K):
    indexes = RETRIEVER.search(question, mode=mode, top_k=top_k)
    evidence = build_evidence(indexes)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": SYSTEM_RULE},
            {"role": "user", "content": f"商品资料：\n{evidence}\n\n问题：{question}"},
        ],
        timeout=60,
    )
    return resp.choices[0].message.content, [RETRIEVER.products[i]["id"] for i in indexes]


if __name__ == "__main__":
    questions = [
        "通勤路上用的蓝牙耳机有什么推荐？",
        "Keychron E84 机械键盘多少钱？",
        "你们店铺支持七天无理由退货吗？",   # 商品资料里没有售后政策，应拒答
    ]
    for q in questions:
        ans, refs = answer(q)
        print(f"\n问：{q}")
        print(f"答：{ans}")
        print(f"检索编号：{refs}")
