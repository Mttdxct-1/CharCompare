"""探针8：512 边长下 SAM 整图分割，A/B 两图的尾巴各自能不能被单独切出来。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

CASES = [
    ("88e29aa07f_a.png", ROOT / "data" / "uploads" / "88e29aa07f_a.png", [798, 906, 249, 455], "tail_a"),
    ("whale_song_white.png", ROOT / "data" / "whale_song_white.png", [60, 472, 627, 452], "tail_b"),
    ("88e29aa07f_a.png", ROOT / "data" / "uploads" / "88e29aa07f_a.png", [344, 33, 420, 273], "ear_a"),
    ("whale_song_white.png", ROOT / "data" / "whale_song_white.png", [702, 58, 321, 266], "ear_b"),
]

seg = P.Segmenter()
cache = {}
for name, path, box, tag in CASES:
    img = Image.open(path).convert("RGB")
    if name not in cache:
        small, scale = P.resize_long_edge(img, 512)
        t0 = time.time()
        ms = seg.masks(small)
        print(f"{name}: {len(ms)} masks, 512 边长耗时 {time.time() - t0:.1f}s")
        cache[name] = (small, scale, ms)
    small, scale, ms = cache[name]
    x, y, w, h = box
    bx1, by1, bx2, by2 = [v * scale for v in (x, y, x + w, y + h)]
    box_area = (bx2 - bx1) * (by2 - by1)
    best = None
    for i, mk in enumerate(ms):
        a = mk["mask"]
        if a.shape != (small.height, small.width):
            a = np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((small.width, small.height))) > 127
        ys, xs = np.where(a)
        if len(ys) == 0:
            continue
        inter = max(0, min(bx2, xs.max()) - max(bx1, xs.min())) * max(0, min(by2, ys.max()) - max(by1, ys.min()))
        cover = inter / box_area
        ar = a.sum() / (small.width * small.height)
        # 既要"基本落在框里"，又不能是整个画布
        if cover >= 0.80 and ar < 0.5:
            cand = (ar, i, cover, (xs.min(), ys.min(), xs.max(), ys.max()))
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        print(f"  {tag}: 没找到合适的掩码")
        continue
    ar, idx, cover, bb = best
    full = np.asarray(Image.fromarray(ms[idx]["mask"].astype(np.uint8) * 255).resize((img.width, img.height))) > 127
    ys, xs = np.where(full)
    tw, th = xs.max() - xs.min(), ys.max() - ys.min()
    print(f"  {tag}: mask{idx} 覆盖框 {cover * 100:.0f}% 掩码占整图 {ar * 100:.1f}%"
          f" 收窄后框 {tw}×{th} (原 {w}×{h}) 面积比 {tw * th / (w * h):.2f}")
    out = P.crop_masked(img, full, [xs.min(), ys.min(), tw, th], pad=0.06)
    out.save(ROOT / "data" / f"tight_{tag}.png")
