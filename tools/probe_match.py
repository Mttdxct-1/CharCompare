"""探针9：直接测 _match_mask 在 B 图尾巴框上的选择结果。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import pipeline as P  # noqa: E402
from PIL import Image  # noqa: E402

img = Image.open(ROOT / "data" / "whale_song_white.png").convert("RGB")
seg = P.Segmenter()
small, s2 = P.resize_long_edge(img, P.TIGHT_EDGE)
masks = seg.masks(small)
print("masks", len(masks), "small", small.size, "scale", round(s2, 3))

an = P.Analyzer(ROOT / "data" / "crops")
for tag, box in (("尾巴", [60, 472, 627, 452]), ("围裙印花", [418, 404, 720, 505]),
                 ("长卷发", [458, 151, 884, 539])):
    got = an._match_mask(masks, box, small, s2, img)
    if got is None:
        print(f"{tag}: 没匹配到")
        continue
    full, nb = got
    ar = nb[2] * nb[3] / (img.width * img.height)
    print(f"{tag}: 原框 {box[2]}x{box[3]} -> 收窄 {int(nb[2])}x{int(nb[3])} 占比 {ar * 100:.1f}%")
    out = P.crop_masked(img, full, [int(v) for v in nb], pad=0.06)
    out.save(ROOT / "data" / f"tight_test_{tag}.png")
