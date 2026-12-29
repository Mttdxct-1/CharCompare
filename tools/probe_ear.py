"""探针：看检测器在"鲸鱼耳鳍"上到底给了哪些候选、分数多少、框在哪。

用法：python tools/probe_ear.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

A = ROOT / "data" / "uploads" / "88e29aa07f_a.png"
B = ROOT / "data" / "whale_song_white.png"

PROMPTS = [
    "whale fin ear",
    "whale fin",
    "fish fin ear",
    "fin ear",
    "whale ear",
    "head fin",
    "whale tail",
    "single hair strand ahoge",
    "ahoge",
    "hair strand",
]

det = P.Detector()
det.load()
print("model:", det.repo)

for path in (A, B):
    img = Image.open(path).convert("RGB")
    det_img, scale = P.resize_long_edge(img, 1280)
    area = img.width * img.height
    print(f"\n=== {path.name}  {img.width}x{img.height}  (det {det_img.width}x{det_img.height}, scale {scale:.3f})")
    for pr in PROMPTS:
        for th in (0.28, 0.15):
            boxes = det.detect(det_img, pr, th, topk=10)
            if not boxes:
                continue
            print(f"  [{pr!r} th={th}]")
            for b in boxes:
                x, y, w, h = [v / scale for v in b["box"]]
                cy = (y + h / 2) / img.height
                print(f"    score {b['score']:.3f}  box x{x:6.0f} y{y:6.0f} w{w:5.0f} h{h:5.0f}"
                      f"  area {w * h / area * 100:5.1f}%  cy {cy * 100:5.1f}%")
