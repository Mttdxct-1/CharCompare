"""探针4：SAM 用框提示能不能把"尾巴框里的裙子"切掉（收窄到真物体）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402

img = Image.open(ROOT / "data" / "whale_song_white.png").convert("RGB")
seg = P.Segmenter()
seg.load()
print("backend:", seg.backend, "err:", seg.err)

box = [60, 472, 687, 924]
import torch  # noqa: E402
try:
    out = seg.pipe(img, input_boxes=[[box]], points_per_batch=32,
                   pred_iou_thresh=0.80, stability_score_thresh=0.85)
    ms = out.get("masks") or []
    print("n masks:", len(ms), "scores:", (out.get("scores") or [])[:4])
    for k, m in enumerate(ms[:4]):
        a = np.asarray(m)
        if a.ndim == 3:
            a = a[0]
        ys, xs = np.where(a)
        if len(ys) == 0:
            continue
        print(f"  mask{k} area {(a.sum())} bbox x{xs.min()}-{xs.max()} y{ys.min()}-{ys.max()}"
              f"  w{xs.max()-xs.min()} h{ys.max()-ys.min()}")
        prev = Image.fromarray((a.astype(np.uint8) * 255))
        prev.save(ROOT / "data" / f"sam_mask{k}.png")
except Exception as exc:  # noqa: BLE001
    print("SAM box prompt 失败:", exc)
