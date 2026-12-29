"""探针6：整图自动分割里，能不能找到"只含尾巴"的那片掩码。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

BOX = [60, 472, 687, 924]
img = Image.open(ROOT / "data" / "whale_song_white.png").convert("RGB")
small, scale = P.resize_long_edge(img, 768)
seg = P.Segmenter()
t0 = time.time()
masks = seg.masks(small)
print("masks", len(masks), "backend", seg.backend, "耗时 %.1fs" % (time.time() - t0))

bx1, by1, bx2, by2 = [v * scale for v in BOX]
area_img = small.width * small.height
rows = []
for i, mk in enumerate(masks):
    a = mk["mask"]
    if a.shape != (small.height, small.width):
        a = np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((small.width, small.height))) > 127
    ys, xs = np.where(a)
    if len(ys) == 0:
        continue
    mx1, my1, mx2, my2 = xs.min(), ys.min(), xs.max(), ys.max()
    inter = max(0, min(bx2, mx2) - max(bx1, mx1)) * max(0, min(by2, my2) - max(by1, my1))
    box_area = (bx2 - bx1) * (by2 - by1)
    cover = inter / box_area
    rows.append((cover, a.sum() / area_img, i, (mx1, my1, mx2, my2)))
rows.sort(key=lambda r: -r[0])
print("按'落在尾巴框里的比例'排序：")
for cover, arear, i, bb in rows[:8]:
    print(f"  mask{i:3d} 覆盖框 {cover * 100:5.1f}%  占整图 {arear * 100:5.1f}%  bbox {bb}")
