"""探针2：同义词 prompt + 头部二次检测，看小部件/耳鳍能不能被稳定框到。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402
import pipeline as P  # noqa: E402

A = ROOT / "data" / "uploads" / "88e29aa07f_a.png"
B = ROOT / "data" / "whale_song_white.png"

det = P.Detector()
det.load()

SYN = {
    "耳鳍": ["whale fin ear", "head fin", "fin ear", "fish fin ear", "ear fin"],
    "呆毛": ["single hair strand ahoge", "ahoge", "cowlick", "hair strand"],
    "尾巴": ["whale tail", "tail fin", "mermaid tail"],
}


def subject_box(img):
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    bg = np.median(arr.reshape(-1, 3), axis=0)
    m = np.abs(arr - bg).sum(-1) > 40
    if m.sum() < 50:
        return None
    ys, xs = np.where(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def show(tag, img, boxes, scale, ox=0, oy=0):
    area = img.width * img.height
    for b in boxes:
        x, y, w, h = [v / scale for v in b["box"]]
        print(f"  {tag} score {b['score']:.3f}  x{x + ox:6.0f} y{y + oy:6.0f} w{w:5.0f} h{h:5.0f}"
              f"  area {w * h / area * 100:5.1f}%  cy {(y + oy + h / 2) / img.height * 100:5.1f}%")


for path in (A, B):
    img = Image.open(path).convert("RGB")
    det_img, scale = P.resize_long_edge(img, 1280)
    sb = subject_box(img)
    print(f"\n=== {path.name} {img.width}x{img.height} subject={sb}")
    for kind, words in SYN.items():
        print(f" [整图 · {kind}]")
        for w in words:
            show(f"{w!r}", img, det.detect(det_img, w, 0.15, topk=5), scale)
    if sb:
        x0, y0, x1, y1 = sb
        head = img.crop((x0, y0, x1, y0 + int((y1 - y0) * 0.45) + 1))
        head = head.resize((int(head.width * min(2.0, 1280 / max(head.width, 1))),
                            int(head.height * min(2.0, 1280 / max(head.width, 1)))), Image.LANCZOS)
        print(f" [头部二次检测 {head.width}x{head.height}]")
        for w in ("head fin", "whale fin ear", "fin ear", "ahoge", "single hair strand ahoge", "hair clip"):
            show(f"{w!r}", img, det.detect(head, w, 0.12, topk=5),
                 1.0 / (head.width / (x1 - x0)), ox=x0, oy=y0)
