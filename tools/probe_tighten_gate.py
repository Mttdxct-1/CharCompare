"""探针：为什么"验收式收窄"没采纳尾巴的收窄。"""
import os, sys
os.environ.setdefault("HF_HOME", r"F:\CharCompare\models\hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, r"F:\CharCompare\backend")
import numpy as np
from PIL import Image
import pipeline as P

A = Image.open(r"F:\CharCompare\data\uploads\88e29aa07f_a.png").convert("RGB")
B = Image.open(r"F:\CharCompare\data\whale_song_white.png").convert("RGB")
box_a = [797, 906, 249, 454]
box_b = [60, 472, 627, 452]

ca = P.crop_with_pad(A, box_a)
cb = P.crop_with_pad(B, box_b)
emb = P.Embedder(); emb.load()
va, _ = emb.encode(ca); vb, _ = emb.encode(cb)
base = float(np.dot(va, vb))
print(f"base cos = {base:.4f}")

seg = P.Segmenter(); seg.load()
small, sc = P.resize_long_edge(B, P.TIGHT_EDGE)
ms = seg.masks(small)
got = P.Analyzer._match_mask(ms, box_b, small, sc, B)
if got is None:
    print("match_mask -> None")
    raise SystemExit
full, nb = got
print("new box", [round(v) for v in nb],
      "area%", round(nb[2] * nb[3] / (B.width * B.height) * 100, 1))
newcrop = P.crop_masked(B, full, [int(v) for v in nb], pad=0.06)
newcrop.save(r"F:\CharCompare\data\dbg_tail_maskcrop.png")
v1, _ = emb.encode(newcrop)
print(f"tight cos = {float(np.dot(va, v1)):.4f}  gain = {float(np.dot(va, v1)) - base:+.4f}")
print("shape", round(P.shape_similarity(ca, newcrop), 3), "color",
      round(P.color_similarity_masked(ca, newcrop), 3))
