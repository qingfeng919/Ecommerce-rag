import json
import random
from pathlib import Path

random.seed(42)
OUT = Path(r"D:\latex\学习资料\ecommerce-rag\data\products.jsonl")

# 每个品类：品牌、价格区间、属性池、描述模板
SPEC = {
    "蓝牙耳机": {
        "brands": ["声阔", "索尼", "漫步者", "小米", "Bose"],
        "price": (129, 1299),
        "attrs": ["主动降噪", "通透模式", "混合降噪"],
        "param": ["蓝牙5.2", "蓝牙5.3", "蓝牙5.4"],
        "life": ["续航20小时", "续航30小时", "续航40小时"],
        "scenes": ["跑步运动", "通勤地铁", "办公会议", "游戏开黑"],
        "tpl": "{brand} {model} 蓝牙耳机，支持{attr}，{param}，{life}，佩戴稳固，适合{scene}时使用，长时间佩戴也不胀耳。",
    },
    "智能手机": {
        "brands": ["华为", "小米", "OPPO", "vivo", "荣耀"],
        "price": (1499, 6999),
        "attrs": ["骁龙旗舰芯片", "天玑旗舰芯片"],
        "param": ["8GB+256GB", "12GB+256GB", "16GB+512GB"],
        "life": ["5000mAh大电池", "4800mAh电池"],
        "scenes": ["拍照摄影", "游戏娱乐", "商务办公", "日常使用"],
        "tpl": "{brand} {model} 智能手机，搭载{attr}，{param}，{life}，影像能力强，适合{scene}，屏幕流畅省电。",
    },
    "笔记本电脑": {
        "brands": ["联想", "惠普", "戴尔", "华为", "华硕"],
        "price": (3999, 9999),
        "attrs": ["酷睿i5处理器", "酷睿i7处理器", "锐龙7处理器"],
        "param": ["16GB内存", "32GB内存"],
        "life": ["512GB固态硬盘", "1TB固态硬盘"],
        "scenes": ["学生学习", "办公商务", "设计创作", "编程开发"],
        "tpl": "{brand} {model} 笔记本电脑，{attr}，{param}，{life}，轻薄便携，适合{scene}，散热安静。",
    },
    "智能手表": {
        "brands": ["苹果", "华为", "小米", "荣耀", "三星"],
        "price": (299, 3999),
        "attrs": ["心率监测", "血氧监测", "睡眠监测"],
        "param": ["1.4英寸屏", "1.8英寸AMOLED屏"],
        "life": ["续航7天", "续航14天"],
        "scenes": ["跑步健身", "户外运动", "健康管理", "日常通勤"],
        "tpl": "{brand} {model} 智能手表，支持{attr}，{param}，{life}，防水设计，适合{scene}，运动数据记录齐全。",
    },
    "保温杯": {
        "brands": ["膳魔师", "象印", "虎牌", "哈尔斯", "小米"],
        "price": (79, 499),
        "attrs": ["316不锈钢内胆", "304不锈钢内胆"],
        "param": ["350毫升", "500毫升", "600毫升"],
        "life": ["保温12小时", "保温24小时"],
        "scenes": ["办公", "上学", "户外出行", "健身"],
        "tpl": "{brand} {model} 保温杯，{attr}，容量{param}，{life}，密封防漏，适合{scene}使用，轻便好携带。",
    },
    "跑步鞋": {
        "brands": ["耐克", "阿迪达斯", "李宁", "安踏", "特步"],
        "price": (299, 1299),
        "attrs": ["缓震回弹中底", "碳板竞速中底"],
        "param": ["透气网面", "防水鞋面"],
        "life": ["轻量设计", "耐磨橡胶大底"],
        "scenes": ["长距离跑步", "日常慢跑", "竞速比赛", "通勤穿搭"],
        "tpl": "{brand} {model} 跑步鞋，{attr}，{param}，{life}，抓地力强，适合{scene}，久穿不累脚。",
    },
    "双肩包": {
        "brands": ["新秀丽", "JanSport", "小米", "北面", "国家地理"],
        "price": (99, 899),
        "attrs": ["大容量多隔层", "防泼水面料"],
        "param": ["可装14英寸电脑", "可装16英寸电脑"],
        "life": ["减负肩带", "人体工学背板"],
        "scenes": ["上学通勤", "商务出差", "旅行户外", "运动健身"],
        "tpl": "{brand} {model} 双肩包，{attr}，{param}，{life}，收纳分区合理，适合{scene}，背着不压肩。",
    },
    "机械键盘": {
        "brands": ["罗技", "樱桃", "雷蛇", "杜伽", "Keychron"],
        "price": (199, 1299),
        "attrs": ["红轴", "茶轴", "青轴"],
        "param": ["87键紧凑布局", "104键全尺寸", "无线三模"],
        "life": ["热插拔轴体", "RGB背光"],
        "scenes": ["办公打字", "游戏电竞", "编程开发", "桌面搭配"],
        "tpl": "{brand} {model} 机械键盘，{attr}，{param}，{life}，手感跟手，适合{scene}，键帽耐用。",
    },
}

PER_CATEGORY = 30
products = []
pid = 1
for category, s in SPEC.items():
    for _ in range(PER_CATEGORY):
        brand = random.choice(s["brands"])
        model = f"{random.choice('ABCDEFGH')}{random.randint(1, 99)}"
        desc = s["tpl"].format(
            brand=brand, model=model,
            attr=random.choice(s["attrs"]),
            param=random.choice(s["param"]),
            life=random.choice(s["life"]),
            scene=random.choice(s["scenes"]),
        )
        lo, hi = s["price"]
        products.append({
            "id": f"P{pid:04d}",
            "title": f"{brand} {model} {category}",
            "category": category,
            "brand": brand,
            "price": random.randint(lo // 100, hi // 100) * 100,
            "desc": desc,
        })
        pid += 1

with OUT.open("w", encoding="utf-8") as f:
    for p in products:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

from collections import Counter
print("已生成商品数：", len(products))
print("品类分布：", dict(Counter(p["category"] for p in products)))
print("样例：", products[0]["desc"])
