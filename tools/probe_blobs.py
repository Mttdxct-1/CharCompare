"""探针5：尾巴裁图里的前景连通块分布（看能不能只留尾巴）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import label, binary_closing  # noqa: E402

for fn in ("f3_a.png", "f3_b.png", "f0_a.png", "f0_b.png"):
    img = Image.open(ROOT / "data" / "crops" / "d36374d5ee0f" / fn).convert("RGB")
    arr = np.asarray(img, dtype=np.int16)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bgc = np.median(border, axis=0)
    near = (np.abs(arr - bgc).sum(-1) <= 40).astype(np.uint8)
    lab, n = label(near)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    fg = ~np.isin(lab, list(edge))
    fg = binary_closing(fg, np.ones((3, 3)))
    l2, n2 = label(fg)
    sizes = np.bincount(l2.ravel())[1:]
    order = np.argsort(-sizes)[:5]
    total = fg.sum()
    print(f"\n{fn} size={img.size} fg={total} bg={bgc.astype(int)}")
    for i in order:
        if sizes[i] < total * 0.03:
            continue
        ys, xs = np.where(l2 == i + 1)
        print(f"  blob area {sizes[i]} ({sizes[i] / total * 100:.0f}%)"
              f" bbox x{xs.min()}-{xs.max()} y{ys.min()}-{ys.max()}"
              f" w{xs.max() - xs.min()} h{ys.max() - ys.min()}")
