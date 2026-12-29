"""调试：为什么 _match_mask 一个都没选中。"""
import os, sys
os.environ.setdefault("HF_HOME", r"F:\CharCompare\models\hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, r"F:\CharCompare\backend")
import numpy as np
from PIL import Image
import pipeline as P

img = Image.open(r"F:\CharCompare\data\whale_song_white.png").convert("RGB")
box = [60, 472, 627, 452]
small, sc = P.resize_long_edge(img, P.TIGHT_EDGE)
print("small", small.size, "scale", round(sc, 4))
seg = P.Segmenter(); seg.load()
ms = seg.masks(small)
print("backend", seg.backend, "masks", len(ms))

x, y, w, h = box
bx1, by1, bx2, by2 = x * sc, y * sc, (x + w) * sc, (y + h) * sc
box_area = (bx2 - bx1) * (by2 - by1)
img_area = small.width * small.height
print(f"box on small: {bx1:.0f},{by1:.0f}-{bx2:.0f},{by2:.0f} area_ratio={box_area/img_area:.3f}")

rows = []
for mk in ms:
    a = mk["mask"]
    if a.shape != (small.height, small.width):
        a = np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((small.width, small.height))) > 127
    total = float(a.sum())
    if total < 16:
        continue
    in_box = a[max(int(by1), 0):int(min(by2, small.height)),
               max(int(bx1), 0):int(min(bx2, small.width))].sum()
    ratio = (total / img_area) / box_area
    rows.append((in_box / total, ratio, total / img_area, mk["score"]))
rows.sort(key=lambda r: -r[1])
print(" in_box/total   area/box   area_img   pred_iou")
for r in rows[:12]:
    print(f"   {r[0]:.3f}        {r[1]:.3f}     {r[2]:.3f}     {r[3]:.3f}")
print("total masks considered", len(rows))
