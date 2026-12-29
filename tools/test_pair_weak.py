"""离线验证 _pair_parts 的配对门与"弱配对"标记（不加载任何模型）。

用法：.venv\\Scripts\\python.exe tools\\test_pair_weak.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import numpy as np

from pipeline import Analyzer  # noqa: E402


def mk(name, hexc, area, quality=0.8):
    return {"name": name, "color": {"hex": hexc, "name": ""}, "area_ratio": area,
            "quality": quality, "box": [0, 0, 10, 10]}


def vec(seed, dim=8):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


parts_a = [mk("尾巴A", "#4e4e7a", 0.02), mk("披风A", "#313055", 0.08),
           mk("白裙A", "#e8e8f0", 0.07)]
parts_b = [mk("尾巴B", "#5187b0", 0.04), mk("披风B", "#2a2a55", 0.06),
           mk("白裙B", "#d1ced3", 0.07)]

# 让 a0/b0（尾巴）、a1/b1（披风）向量接近；a2/b2（白裙）颜色一致但向量偏一点
enc_a = [(vec(1), None), (vec(2), None), (vec(3), None)]
enc_b = [(vec(1 + 100), None), (vec(2 + 100), None), (vec(3 + 100), None)]

pairs, ua, ub = Analyzer._pair_parts(None, parts_a, parts_b, enc_a, enc_b)
print("pairs:", pairs)
assert all(len(t) == 4 for t in pairs), "pairs 必须是 4 元组 (i, j, cos, weak)"
print("每对：", [(parts_a[i]["name"], parts_b[j]["name"], round(c, 3), w) for i, j, c, w in pairs])
print("used_a", ua, "used_b", ub)
print("OK")
