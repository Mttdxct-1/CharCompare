# -*- coding: utf-8 -*-
"""试几版"列清单"提示词/送图方式，看 3b 各能列出什么。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from PIL import Image  # noqa: E402

import vlm  # noqa: E402

img_a = Image.open(r"F:\CharCompare\data\uploads\88e29aa07f_a.png").convert("RGB")
img_b = Image.open(r"F:\CharCompare\data\whale_song_white.png").convert("RGB")

PROMPT_V2 = (
    "图里是两张二次元角色立绘：左 A、右 B（图上分别标了 A、B）。\n"
    "请仔细看，找出这两个角色身上最有辨识度、最值得拿来比对的设计细节，列一份清单。\n"
    "要求：\n"
    "1) 5-10 条，越独特越靠前；\n"
    "2) 只写具体到能在图上指出来的东西（特殊部位、头饰、饰物、纹样、随身物、特别发型等），"
    "不要写「连衣裙」「长发」这类谁都会有的笼统衣物类别；\n"
    "3) 每条写：name 是 2-6 个汉字的中文叫法；prompt 是英文检测词，同义词用 | 隔开，只写英文；\n"
    "4) 只输出 JSON 数组：\n"
    '[{"name":"<中文名>","prompt":"<english>"}]'
)

PROMPT_V3 = (
    "图里并排是两个二次元角色：左边 A，右边 B。\n"
    "我们要拿这两张图做「专属特征比对」——只比那些让这个角色区别于别人的标志性设计。\n"
    "请你看着图，列出这类标志性设计：越能一眼认出角色身份的越靠前（尤其留意细小的：头部、耳朵、"
    "头发上、胸前、衣服上、腰上、身后的东西）。\n"
    "每条写两样：name=2-6 个汉字的中文叫法（要具体，例如能指着说出来是什么，别写「衣服」「头发」这种泛称）；"
    "prompt=英文检测词，多个同义词用 | 隔开，只写英文。\n"
    "列 5-10 条，只输出 JSON 数组，不要解释：\n"
    '[{"name":"<中文名>","prompt":"<english>"}]'
)


def run(tag, prompt, images_b64):
    t0 = time.time()
    txt = vlm._post(prompt, images_b64, 300, temperature=0.3)
    items = vlm._parse_list(txt)
    print(f"\n=== {tag}  {time.time() - t0:.1f}s  {len(items)} 条")
    for it in items:
        print(f"    {it['name']:<10} {it['prompt']}")
    if not items:
        print("   raw:", txt[:400].replace("\n", " "))


sheet = vlm.build_pair_sheet(img_a, img_b)
b64_sheet = [vlm._b64(sheet)]
a2, b2 = img_a.copy(), img_b.copy()
a2.thumbnail((900, 900))
b2.thumbnail((900, 900))
b64_two = [vlm._b64(a2), vlm._b64(b2)]

run("v2 拼图", PROMPT_V2, b64_sheet)
run("v2 两张分开", PROMPT_V2, b64_two)
run("v3 拼图", PROMPT_V3, b64_sheet)
run("v3 两张分开", PROMPT_V3, b64_two)