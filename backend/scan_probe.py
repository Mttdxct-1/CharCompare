"""探针：打印 SAM 候选块的客观属性，用来定"背景/文字/碎块"过滤阈值。

用法：python scan_probe.py a.png b.png
输出：data\\probe.csv（每行一个 mask，含所有判据）
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import grey_opening

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "probe.csv"


def probe(path: str, seg, rows: list):
    img = P.load_image(path)
    small, _ = P.resize_long_edge(img, 768)
    W, H = small.size
    total = float(W * H)
    rgb = np.asarray(small.convert("RGB"), dtype=np.float32)
    gray = rgb.mean(-1)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edges = (gx + gy) > 36
    # 画布底色：外圈 2% 环带的中位色
    b = max(2, int(min(W, H) * 0.02))
    ring = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                           rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    canvas = np.median(ring, axis=0)

    ms = seg.masks(small)
    for k, m in enumerate(ms):
        mask = np.asarray(m["mask"])
        if mask.shape != (H, W):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                              .resize((W, H), Image.NEAREST)) > 127
        if not mask.any():
            continue
        ys, xs = np.where(mask)
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        arr = rgb[mask]
        mx, mn = arr.max(1), arr.min(1)
        sat = float(np.mean((mx - mn) / np.maximum(mx, 1e-6)))
        mean_rgb = arr.mean(0)
        de = P.color_delta_e(P._hex(mean_rgb), P._hex(canvas))
        sub = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        op = grey_opening(sub, size=5)
        top = float((sub - op > 24).mean())
        touches = int(xs.min() <= 1) + int(xs.max() >= W - 2) + int(ys.min() <= 1) + int(ys.max() >= H - 2)
        rows.append({
            "img": Path(path).stem, "k": k, "score": round(float(m["score"]), 3),
            "area": round(mask.sum() / total, 4),
            "w": int(bw), "h": int(bh), "aspect": round(bw / bh, 2),
            "edge": round(float(edges[mask].mean()), 3),
            "top": round(top, 3),
            "sat": round(sat, 3),
            "std": round(float(sub.std()), 1),
            "de_canvas": de,
            "touch": touches,
            "hex": P._hex(mean_rgb),
            "canvas": P._hex(canvas),
        })


def main():
    seg = P.Segmenter()
    seg.load()
    print("backend:", seg.backend, "err:", seg.err)
    rows: list = []
    for p in sys.argv[1:]:
        probe(p, seg, rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("rows:", len(rows), "->", OUT)


if __name__ == "__main__":
    main()
