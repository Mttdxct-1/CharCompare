# -*- coding: utf-8 -*-
"""看一眼 cos 的量纲：同类配对 vs 跨类配对。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import pipeline as P  # noqa: E402

root = Path(r"F:\CharCompare\data\crops\0799c1a83d2a")
names = ["尾巴", "头发", "边饰", "蝴蝶结"]
emb = P.Embedder()
va = [emb.encode(Image.open(root / f"f{i}_a.png").convert("RGB"))[0] for i in range(4)]
vb = [emb.encode(Image.open(root / f"f{i}_b.png").convert("RGB"))[0] for i in range(4)]
print("          " + "  ".join(f"{n:>8}" for n in names))
for i, n in enumerate(names):
    print(f"A {n:<6} " + "  ".join(f"{float(np.dot(va[i], vb[j])):8.3f}" for j in range(4)))