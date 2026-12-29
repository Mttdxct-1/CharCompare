"""探针3：尾巴的各种叫法，看能不能框紧（不带上裙子）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

det = P.Detector()
det.load()
WORDS = ["whale tail", "tail fin", "whale fluke", "tail fluke", "fluke",
         "fish tail", "mermaid tail"]

for name in ("88e29aa07f_a.png", "whale_song_white.png"):
    img = Image.open(ROOT / "data" / ("uploads/" + name if name.startswith("88") else name)).convert("RGB")
    det_img, scale = P.resize_long_edge(img, 1280)
    area = img.width * img.height
    print(f"\n=== {name} {img.width}x{img.height}")
    for w in WORDS:
        for b in det.detect(det_img, w, 0.18, topk=4):
            x, y, bw, bh = [v / scale for v in b["box"]]
            print(f"  {w!r:16s} {b['score']:.3f} x{x:6.0f} y{y:6.0f} w{bw:5.0f} h{bh:5.0f}"
                  f" area {bw * bh / area * 100:5.1f}%")
