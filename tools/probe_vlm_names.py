"""逐块问名字的效果测试：拿真实裁图，看模型认成什么。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from PIL import Image  # noqa: E402

import vlm  # noqa: E402

rid = sys.argv[1] if len(sys.argv) > 1 else "5ba6cf396a8d"
crop_root = Path(r"F:\CharCompare\data\crops") / rid
parts = []
for side in ("a", "b"):
    for k in range(9):
        f = crop_root / f"cand_{side}{k}.png"
        if f.exists():
            parts.append((f"{side.upper()}{k + 1}", Image.open(f)))

print(f"共 {len(parts)} 块，模型 {vlm.MODEL}")
t0 = time.time()
out, err = vlm.name_parts([{"crop": im, "name": k} for k, im in parts if k.startswith("A")],
                          [{"crop": im, "name": k} for k, im in parts if k.startswith("B")])
for key, img in parts:
    print(f"  {key:<4} {out.get(key, '—')}")
print("错误:", err or "无", "耗时 %.1fs" % (time.time() - t0))
