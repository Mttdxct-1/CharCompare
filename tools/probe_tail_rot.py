# -*- coding: utf-8 -*-
"""诊断：同一条鲸尾，为什么形状/配色/哈希这么低？把 B 侧裁图转 90° 再算一遍看变化。"""
import sys
sys.path.insert(0, r"F:\CharCompare\backend")
import numpy as np
from PIL import Image
import pipeline as P

A = Image.open(r"F:\CharCompare\data\crops\9576a7c968b8\f3_a.png").convert("RGB")
B = Image.open(r"F:\CharCompare\data\crops\9576a7c968b8\f3_b.png").convert("RGB")
emb = P.Embedder()


def row(tag, a, b):
    ma, mb = P.crop_shape(a), P.crop_shape(b)
    sa, sb = P.silhouette(a), P.silhouette(b)
    sil = None
    if sa is not None and sb is not None:
        va, _ = emb.encode(sa)
        vb, _ = emb.encode(sb)
        sil = float(np.dot(va, vb))
    raw = None
    if ma is not None and mb is not None:
        union = np.logical_or(ma, mb).sum()
        raw = float(np.logical_and(ma, mb).sum() / union) if union else 0.0
    print(f"{tag:<28} shape={P.shape_similarity(a, b):.3f} (raw IoU {raw if raw is None else round(raw,3)}) "
          f"sil_cos={sil if sil is None else round(sil,3)} color={P.color_similarity(a, b):.3f} "
          f"hash={P.dhash_similarity(a, b):.3f}")


row("原样", A, B)
row("B 顺时针转 90°", A, B.transpose(Image.ROTATE_270))
row("B 逆时针转 90°", A, B.transpose(Image.ROTATE_90))
row("B 水平翻转", A, B.transpose(Image.FLIP_LEFT_RIGHT))
row("B 转 90° + 翻转", A, B.transpose(Image.ROTATE_270).transpose(Image.FLIP_LEFT_RIGHT))
# B 只裁尾鳍（上半部分）
w, h = B.size
Bf = B.crop((0, 0, int(w * 0.62), int(h * 0.55)))
row("B 只留尾鳍（去掉长柄）", A, Bf)
Bf2 = Bf.transpose(Image.ROTATE_270)
row("B 只留尾鳍 + 转 90°", A, Bf2)

# 配色：两边的"主体色"直接打印
for tag, im in (("A", A), ("B", B)):
    print(tag, P.dominant_color(im), "ΔE", P.color_delta_e(P.dominant_color(A)["hex"], P.dominant_color(B)["hex"]))
