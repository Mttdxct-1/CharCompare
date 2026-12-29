"""探针：尾巴的"角度/宽窄差异"到底占多少分。

1) 用已存的裁图算原版形状 IoU；
2) 允许各向异性缩放（把一侧压窄/拉宽 k 倍）再找最优 IoU —— 若明显变高，
   说明差异主要是"看起来宽窄不同"（角度/透视/张开度），值得做成容错；
3) 把 B 框右边的裙面裁掉（模拟"框真的紧到只剩尾巴"）再看 cos / 形状。
"""
import os, sys
os.environ.setdefault("HF_HOME", r"F:\CharCompare\models\hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, r"F:\CharCompare\backend")

import numpy as np
from PIL import Image
import pipeline as P

A = Image.open(r"F:\CharCompare\data\crops\ca487767d2dd\f3_a.png").convert("RGB")
B = Image.open(r"F:\CharCompare\data\crops\ca487767d2dd\f3_b.png").convert("RGB")
print("sizes", A.size, B.size)


def squash(m, k, size=64):
    if abs(k - 1) < 1e-3:
        return m
    im = Image.fromarray((m * 255).astype(np.uint8))
    pad = 48
    canvas = Image.new("L", (size + 2 * pad, size + 2 * pad), 0)
    canvas.paste(im, (pad, pad))
    w = int(round(canvas.width * k))
    canvas = canvas.resize((w, canvas.height), Image.BILINEAR)
    left = (w - size) // 2
    canvas = canvas.crop((left, 0, left + size, size))
    return np.asarray(canvas) > 100


def best_iou(ma, mb, ks=(0.70, 0.80, 0.90, 1.0, 1.11, 1.25, 1.43)):
    out = []
    for k in ks:
        mb2 = squash(mb, k)
        # 用 pipeline 的形状比较，但直接调内部：复制一份最小实现
        from scipy.ndimage import rotate as ndrotate
        cands = [mb2, np.fliplr(mb2)]
        for ang in (-24, -12, 12, 24):
            cands.append(ndrotate(mb2.astype(np.uint8), ang, order=0, reshape=False).astype(bool))
        p = 8
        chan = np.zeros((64 + 2 * p, 64 + 2 * p), dtype=bool)
        best = 0.0
        for m in cands:
            chan[:] = False
            chan[p:p + 64, p:p + 64] = m
            for dy in range(0, 2 * p + 1):
                for dx in range(0, 2 * p + 1):
                    sub = chan[dy:dy + 64, dx:dx + 64]
                    u = np.logical_or(ma, sub).sum()
                    if u:
                        v = float(np.logical_and(ma, sub).sum() / u)
                        if v > best:
                            best = v
        out.append((k, best))
    return out


ma = P.crop_shape(A)
mb = P.crop_shape(B)
print("mask fg ratio", ma.mean().round(3), mb.mean().round(3))
res = best_iou(ma, mb)
print("shape IoU vs squash k:")
for k, v in res:
    print(f"  k={k:.2f}  IoU={v:.3f}  (soft {v**0.7:.3f})")
kb, vb = max(res, key=lambda t: t[1])
print(f"best k={kb:.2f} IoU={vb:.3f} -> soft {vb**0.7:.3f}   (current shape={P.shape_similarity(A,B):.4f})")

# 框真的紧：把 B 右侧裙面裁掉
B2 = B.crop((0, 0, 430, B.height))
ma2, mb2 = P.crop_shape(A), P.crop_shape(B2)
res2 = best_iou(ma2, mb2)
k2, v2 = max(res2, key=lambda t: t[1])
print(f"B cropped-to-tail: best k={k2:.2f} IoU={v2:.3f} -> soft {v2**0.7:.3f}  mask fg={mb2.mean():.3f}")
print(f"  shape_similarity(A,B2)={P.shape_similarity(A,B2):.4f}")
emb = P.Embedder(); emb.load()
va, _ = emb.encode(A); vb, _ = emb.encode(B2)
print(f"  cos(A,B2)={float(np.dot(va,vb)):.4f}  color={P.color_similarity_masked(A,B2):.4f}")
