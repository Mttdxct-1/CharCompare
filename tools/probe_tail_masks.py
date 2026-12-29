# -*- coding: utf-8 -*-
"""把两条鲸尾的轮廓掩码渲染出来看形状差在哪。"""
import sys
sys.path.insert(0, r"F:\CharCompare\backend")
import numpy as np
from PIL import Image
import pipeline as P

A = Image.open(r"F:\CharCompare\data\crops\9576a7c968b8\f3_a.png").convert("RGB")
B = Image.open(r"F:\CharCompare\data\crops\9576a7c968b8\f3_b.png").convert("RGB")
for tag, im in (("a", A), ("b", B)):
    fg = P.foreground_mask(im)
    ys, xs = np.where(fg)
    print(tag, "size", im.size, "fg share", round(float(fg.mean()), 3),
          "fg bbox", (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
          "bbox wh", (xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()),
          "aspect", round((xs.max() + 1 - xs.min()) / (ys.max() + 1 - ys.min()), 2))

ma, mb = P.crop_shape(A), P.crop_shape(B)
mb90 = np.rot90(mb).copy()
canvas = np.zeros((64 * 3 + 8, 64 * 3 + 8), dtype=np.uint8)
def put(m, r, c, col):
    h, w = m.shape
    sub = (m > 0).astype(np.uint8) * 200
    canvas[r*64:(r+1)*64, c*64:(c+1)*64] = np.maximum(canvas[r*64:(r+1)*64, c*64:(c+1)*64], sub)
put(ma, 0, 0, 1); put(mb, 0, 1, 1); put(ma & mb90, 0, 2, 1)
put(ma | mb, 1, 0, 1); put(ma & mb, 1, 1, 1); put(mb90 & ma, 1, 2, 1)
Image.fromarray(canvas).resize((canvas.shape[1]*4, canvas.shape[0]*4), Image.NEAREST).save(r"F:\CharCompare\data\tail_masks.png")
print("saved")
