# -*- coding: utf-8 -*-
"""诊断：同一条鲸尾为什么 cos 只有 0.598。逐项换条件看是谁拖的。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import pipeline as P  # noqa: E402

a = Image.open(r"F:\CharCompare\data\crops\0799c1a83d2a\f0_a.png").convert("RGB")
b = Image.open(r"F:\CharCompare\data\crops\0799c1a83d2a\f0_b.png").convert("RGB")
print("a", a.size, "corners", a.getpixel((2, 2)), a.getpixel((a.width - 3, 2)))
print("b", b.size, "corners", b.getpixel((2, 2)), b.getpixel((b.width - 3, 2)))

emb = P.Embedder()


def cos(x, y):
    vx, _ = emb.encode(x)
    vy, _ = emb.encode(y)
    return float(np.dot(vx, vy))


print("原样            ", round(cos(a, b), 4))

# 1) 统一背景：把两边都铺成白底
def on_white(im):
    out = Image.new("RGB", im.size, (255, 255, 255))
    out.paste(im, (0, 0))
    return out

print("都铺白底        ", round(cos(on_white(a), on_white(b)), 4))

# 2) 都换成灰底 (128)
def on_gray(im):
    out = Image.new("RGB", im.size, (128, 128, 128))
    out.paste(im, (0, 0))
    return out

print("都铺灰底        ", round(cos(on_gray(a), on_gray(b)), 4))

# 3) 主体紧裁（去背景后裁到主体外接框）
ta, tb = P.subject_crop(a), P.subject_crop(b)
print("主体紧裁        ", round(cos(ta, tb), 4), ta.size, tb.size)

# 4) 姿态：旋转/翻折取最大 cos
best, best_k = -1, ""
for k in range(4):
    for fl in (False, True):
        for im, nm in ((b, "B"),):
            t = im.rotate(90 * k, expand=True)
            if fl:
                t = ImageOps.mirror(t)
            s = cos(a, t)
            if s > best:
                best, best_k = s, f"B rot{90*k} flip={fl}"
print("姿态搜索最优    ", round(best, 4), best_k)

# 5) 把 A 左边那条裙摆切掉（手动裁掉左侧 25%）
w, h = a.size
a2 = a.crop((int(w * 0.28), 0, w, h))
print("A 去掉左侧裙摆  ", round(cos(a2, b), 4), a2.size)

# 6) 方形拉伸 (squash) vs 等比 letterbox
st = a.resize((224, 224), Image.LANCZOS), b.resize((224, 224), Image.LANCZOS)
print("强行拉成方      ", round(cos(*st), 4))