# -*- coding: utf-8 -*-
"""诊断无词扫描为什么只切出一条尾巴：SAM 给了多少掩码、每个被哪条规则刷掉。"""
import os
import sys
from pathlib import Path

os.environ["CC_DEBUG"] = "1"
sys.path.insert(0, r"F:\CharCompare\backend")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import pipeline as P  # noqa: E402

A = Path(r"F:\CharCompare\data\uploads\88e29aa07f_a.png")
B = Path(r"F:\CharCompare\data\whale_song_white.png")
seg = P.Segmenter()
for tag, path in (("A", A), ("B", B)):
    img = P.load_image(path)
    small, _ = P.resize_long_edge(img, P.SCAN_EDGE)
    W, H = small.size
    total = float(W * H)
    ms = seg.masks(small)
    print(f"\n===== {tag} {small.size} SAM masks={len(ms)} =====", file=sys.stderr)
    stats = []
    for m in ms:
        mask = m["mask"]
        if mask.shape != (H, W):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                              .resize((W, H), Image.NEAREST)) > 127
        if not mask.any():
            continue
        ys, xs = np.where(mask)
        bw = (xs.max() - xs.min() + 1) / W
        bh = (ys.max() - ys.min() + 1) / H
        area = float(mask.sum()) / total
        stats.append((area, bw, bh, float(m["score"])))
    stats.sort(reverse=True)
    for area, bw, bh, sc in stats:
        print(f"  area={area:.3f} bw={bw:.2f} bh={bh:.2f} score={sc:.2f}", file=sys.stderr)
    parts = P.Analyzer(Path(r"F:\CharCompare\data\crops"))._scan_parts(small, ms, img)
    print(f"---- {tag} 留下的部件 {len(parts)}:", file=sys.stderr)
    for p in parts:
        print(f"   {p['name']} area={p['area_ratio']:.3f} q={p['quality']:.2f}", file=sys.stderr)
