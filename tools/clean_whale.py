# -*- coding: utf-8 -*-
"""鲸歌海报 -> 纯白底立绘（可复现）

步骤:
  1) 背景移除:  mediakit-cli image remove-image-background --image-url <原海报> --scene general
     结果另存为 data/whale_cut.png（透明底）
  2) 抹掉压在鲸尾上的属性表 UI（"不明"/"慢性子"文字 + 细线）：整块 inpaint 还原平滑尾鳍
  3) 水印带：原图右下角 "@机动战队" 微博水印压在腿与裙摆下缘，只能按水印上沿裁掉
  4) 白底合成 + 紧裁留白 + 长边缩到 1400

产出: data/whale_song_white.png
"""
import os
import numpy as np
import cv2
from PIL import Image

SRC = r"F:\CharCompare\data\whale_cut.png"
OUT_DIR = r"F:\CharCompare\data"

# 压在鲸尾左侧的 UI 文字/细线区域（右边界刻意避开两片尾鳍之间的缝隙）
UI_BOXES = [(243, 609, 369, 816)]
# 微博水印上沿：从这一行往下全部裁掉（水印 y≈988~1080）
WM_TOP = 988
LONG_EDGE = 1400


def main():
    im = Image.open(SRC).convert("RGBA")
    arr = np.array(im)
    rgb = arr[..., :3].copy()
    alpha = arr[..., 3].copy()
    h, w = alpha.shape

    mask = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in UI_BOXES:
        mask[y0:y1, x0:x1] = 255
    mask[alpha < 128] = 0
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    print("ui inpaint pixels:", int((mask > 0).sum()))

    fixed = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, 8, cv2.INPAINT_NS)
    fixed = cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB)
    fixed[alpha < 8] = 0

    alpha[WM_TOP:] = 0

    flat = Image.new("RGB", (w, h), (255, 255, 255))
    flat.paste(Image.fromarray(np.dstack([fixed, alpha]), "RGBA"),
               mask=Image.fromarray(alpha))

    x0, y0, x1, y1 = Image.fromarray(alpha).getbbox()
    pad = int(max(x1 - x0, y1 - y0) * 0.045)
    crop = flat.crop((max(0, x0 - pad), max(0, y0 - pad),
                      min(w, x1 + pad), min(h, y1 + pad)))
    scale = LONG_EDGE / max(crop.size)
    if scale < 1:
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)),
                           Image.LANCZOS)
    dst = os.path.join(OUT_DIR, "whale_song_white.png")
    crop.save(dst)
    print("saved", dst, crop.size)


if __name__ == "__main__":
    main()
