# -*- coding: utf-8 -*-
"""把"为什么低"拼成一张图：上排两条尾巴原裁图，下排轮廓掩码 + 叠加；底部鞋子对比。"""
import sys
sys.path.insert(0, r"F:\CharCompare\backend")
import numpy as np
from PIL import Image, ImageDraw
import pipeline as P

base = r"F:\CharCompare\data\crops\9576a7c968b8"
A = Image.open(base + r"\f3_a.png").convert("RGB")
B = Image.open(base + r"\f3_b.png").convert("RGB")
SA = Image.open(base + r"\f9_a.png").convert("RGB")
SB = Image.open(base + r"\f9_b.png").convert("RGB")

CELL = 260
def fit(im, w=CELL, h=CELL, bg=(244, 245, 249)):
    c = Image.new("RGB", (w, h), bg)
    i = im.copy()
    i.thumbnail((w - 16, h - 16), Image.LANCZOS)
    c.paste(i, ((w - i.width) // 2, (h - i.height) // 2))
    return c

def mask_img(m, color=(60, 70, 120), bg=(255, 255, 255)):
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:] = bg
    arr[m] = color
    return Image.fromarray(arr).resize((CELL, CELL), Image.NEAREST)

ma, mb = P.crop_shape(A), P.crop_shape(B)
mb90 = np.rot90(mb).copy()
ov = np.zeros((64, 64, 3), dtype=np.uint8); ov[:] = (255, 255, 255)
ov[ma] = (90, 110, 190)
ov[mb] = (240, 150, 60)
ov[ma & mb] = (40, 160, 90)
ov90 = np.zeros((64, 64, 3), dtype=np.uint8); ov90[:] = (255, 255, 255)
ov90[ma] = (90, 110, 190)
ov90[mb90] = (240, 150, 60)
ov90[ma & mb90] = (40, 160, 90)

W, H = CELL * 3 + 40, CELL * 3 + 120
im = Image.new("RGB", (W, H), (255, 255, 255))
d = ImageDraw.Draw(im); FONT = P._font(17)
labels = [("图A 尾巴（竖构图，左粘裙摆）", "图B 尾巴（横构图）", "叠加：绿=重合，仅15%"),
          ("A 轮廓（含左缘裙摆块）", "B 轮廓（横）", "B 转90° 后叠加：22%"),
          ("图A 鞋（整只）", "图B 鞋：只有 60×60 鞋尖", "")]
cells = [[fit(A), fit(B), Image.fromarray(ov).resize((CELL, CELL), Image.NEAREST).convert("RGB")],
         [mask_img(ma), mask_img(mb), Image.fromarray(ov90).resize((CELL, CELL), Image.NEAREST).convert("RGB")],
         [fit(SA), fit(SB), Image.new("RGB", (CELL, CELL), (244, 245, 249))]]
for r in range(3):
    for c in range(3):
        x, y = 20 + c * CELL, 20 + r * (CELL + 34)
        im.paste(cells[r][c], (x, y))
        d.text((x + 6, y + CELL + 6), labels[r][c], font=FONT, fill=(70, 75, 95))
im.save(r"F:\CharCompare\docs\tail-why-low.png")
print("saved", im.size)