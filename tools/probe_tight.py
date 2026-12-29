"""探针7：用 SAM 的"只含尾巴"掩码收窄后，cos / 形状 / 配色各变多少。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

img_b = Image.open(ROOT / "data" / "whale_song_white.png").convert("RGB")
img_a = Image.open(ROOT / "data" / "uploads" / "88e29aa07f_a.png").convert("RGB")

# A：检测框原样
crop_a_raw = img_a.crop((798, 906, 798 + 249, 906 + 455))

# B：SAM mask27 收窄
small, scale = P.resize_long_edge(img_b, 768)
seg = P.Segmenter()
masks = seg.masks(small)
a27 = masks[27]["mask"]
if a27.shape != (small.height, small.width):
    a27 = np.asarray(Image.fromarray(a27.astype(np.uint8) * 255).resize((small.width, small.height))) > 127
full = np.asarray(Image.fromarray(a27.astype(np.uint8) * 255).resize((img_b.width, img_b.height))) > 127
ys, xs = np.where(full)
print("mask27 原图 bbox", xs.min(), ys.min(), xs.max(), ys.max(),
      "面积占比 %.3f" % (full.sum() / (img_b.width * img_b.height)))
crop_b_tight = P.crop_masked(img_b, full, [xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()], pad=0.06)
crop_b_tight.save(ROOT / "data" / "tail_b_tight.png")

crop_b_raw = img_b.crop((60, 472, 60 + 627, 472 + 452))

emb = P.Embedder()
va, _ = emb.encode(crop_a_raw)
for tag, cb in (("原框", crop_b_raw), ("SAM 收窄", crop_b_tight)):
    vb, _ = emb.encode(cb)
    print(f"{tag}: cos {float(np.dot(va, vb)):.3f}  shape {P.shape_similarity(crop_a_raw, cb):.3f}  "
          f"color {P.color_similarity(P.subject_crop(crop_a_raw), P.subject_crop(cb)):.3f}")
