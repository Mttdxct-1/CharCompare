# -*- coding: utf-8 -*-
"""验收尺：让 qwen2.5vl:3b 看两张图自己列清单，对照已知的 8 项 ground truth 算召回。

用法： python tools\eval_suggest.py [轮数=2]
ground truth 来自此前手工整理的那份 8 项清单（自定义清单默认值）。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from PIL import Image  # noqa: E402

import vlm  # noqa: E402

# 每条 ground truth -> 命中它需要清单里出现的关键词之一
GT = {
    "鲸鱼耳鳍": ("耳鳍", "鱼鳍", "鳍"),
    "围裙鲸鱼印花": ("印花", "鲸鱼图案", "图案"),
    "蓝宝石领结": ("领结", "蝴蝶结", "领带"),
    "鲸鱼尾巴": ("尾巴", "鲸尾", "尾"),
    "呆毛": ("呆毛", "呆发", "翘发"),
    "蓝色长卷发": ("卷发", "长发", "头发", "发型"),
    "女仆围裙": ("围裙",),
    "帽子": ("帽",),
}

rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
img_a = Image.open(r"F:\CharCompare\data\uploads\88e29aa07f_a.png")
img_b = Image.open(r"F:\CharCompare\data\whale_song_white.png")

t0 = time.time()
items, info = vlm.list_features(img_a, img_b, rounds=rounds)
dt = time.time() - t0
print(f"模型 {vlm.MODEL}　轮数 {rounds}　原始条数 {info['raw_sizes']}　"
      f"合计 {len(items)} 条　耗时 {dt:.1f}s　err={info['error'] or '无'}")
for i, it in enumerate(items, 1):
    print(f"  {i:2d}. {it['name']:<8} hits={it['hits']}/{info['rounds']} {'稳定' if it['stable'] else '只出现过一次'}"
          f"   prompt={it['prompt']}")

names = " ".join(it["name"] for it in items)
hit, miss = [], []
for g, keys in GT.items():
    if any(k in names for k in keys):
        hit.append(g)
    else:
        miss.append(g)
print(f"\n对照 8 项 ground truth：召回 {len(hit)}/8")
print("  命中：" + "、".join(hit))
print("  漏掉：" + ("、".join(miss) if miss else "无"))
extra = [it["name"] for it in items
         if not any(any(k in it["name"] for k in keys) for keys in GT.values())]
print(f"  清单里多出来的（不在这 8 项关键词里，可能是合理补充也可能是误报）："
      + ("、".join(extra) if extra else "无"))