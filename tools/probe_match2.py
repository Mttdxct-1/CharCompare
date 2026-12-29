"""探针10：逐条打印 512 下每个掩码对尾巴框的 cover / ratio / 质心距离，看卡在哪。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

img = Image.open(ROOT / "data" / "whale_song_white.png").convert("RGB")
seg = P.Segmenter()
small, s2 = P.resize_long_edge(img, P.TIGHT_EDGE)
masks = seg.masks(small)
box = [60, 472, 627, 452]
x, y, w, h = box
bx1, by1, bx2, by2 = x * s2, y * s2, (x + w) * s2, (y + h) * s2
box_area = (bx2 - bx1) * (by2 - by1)
img_area = small.width * small.height
print("box", [round(v) for v in (bx1, by1, bx2, by2)], "area", round(box_area), "img", small.size)

rows = []
for i, mk in enumerate(masks):
    a = mk["mask"]
    if a.shape != (small.height, small.width):
        a = np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((small.width, small.height))) > 127
    ys, xs = np.where(a)
    if len(ys) == 0:
        continue
    mx1, my1, mx2, my2 = xs.min(), ys.min(), xs.max(), ys.max()
    inter = max(0.0, min(bx2, mx2) - max(bx1, mx1)) * max(0.0, min(by2, my2) - max(by1, my1))
    cover = inter / box_area
    m_area = a.sum() / img_area
    ratio = m_area / box_area
    sub = a[int(max(by1, 0)):int(min(by2, small.height)), int(max(bx1, 0)):int(min(bx2, small.width))]
    if sub.any():
        sy, sx = np.nonzero(sub)
        cx = sx.mean() + max(bx1, 0)
        cy = sy.mean() + max(by1, 0)
    else:
        cx = cy = -1
    diag = ((bx2 - bx1) ** 2 + (by2 - by1) ** 2) ** 0.5
    dist = ((cx - (bx1 + bx2) / 2) ** 2 + (cy - (by1 + by2) / 2) ** 2) ** 0.5
    if cover > 0.5:
        rows.append((cover, ratio, dist / diag, i, (mx1, my1, mx2, my2)))
rows.sort(key=lambda r: -r[0])
for cover, ratio, dd, i, bb in rows[:10]:
    print(f"mask{i:3d} cover {cover * 100:5.1f}%  ratio {ratio:5.2f}  质心距/对角 {dd:4.2f}  bbox {bb}")
