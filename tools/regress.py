# CharCompare — 角色部件相似度比对工具
# Copyright (C) 2026 CharCompare authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""CharCompare 回归测试（秒级，不加载任何模型）。

用法：
    python tools/regress.py            # 跑一遍并与 tools/golden.json 对比，不一致退出码 1
    python tools/regress.py --update   # 有意改动公式/权重后，重新生成 golden.json

覆盖：
  1. 纯函数公式：composite_score / design_part_score / trace_part_score /
     design_full_score / track_verdicts / box_quality 的固定样例
  2. 五个 fixtures（自定义清单 / 无词扫描 / 判例 / 旧切块扫描 / 手动框选）里
     老结果经 ensure_tracks 补算后的双轨分、区间、分数来源拆解（贡献求和应等于总分）
  3. ensure_tracks 幂等性（跑两遍结果一致）
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import pipeline as P  # noqa: E402

FIX_DIR = ROOT / "tools" / "fixtures"
GOLDEN = ROOT / "tools" / "golden.json"

METRICS_A = {"cos": 0.82, "shape_cos": 0.71, "patch": 0.66, "color": 0.74,
             "shape": 0.55, "hash": 0.63, "ssim": 0.48}
METRICS_B = {"cos": 0.41, "shape_cos": None, "patch": 0.33, "color": 0.28,
             "shape": 0.20, "hash": 0.31, "ssim": 0.11}
FULL_A = {"cos": 0.64, "patch": 0.83, "color": 0.89, "hash": 0.4, "ssim": 0.2}


def _r(v, nd=4):
    return round(float(v), nd)


def formula_snapshot() -> dict:
    return {
        "design_part_A": _r(P.design_part_score(METRICS_A)),
        "design_part_B": _r(P.design_part_score(METRICS_B)),   # shape_cos 缺失 → 退回 cos
        "trace_part_A": _r(P.trace_part_score(METRICS_A, False)),
        "trace_part_A_struct": _r(P.trace_part_score(METRICS_A, True)),
        "composite_A": _r(P.composite_score(METRICS_A, False)),
        "composite_A_struct": _r(P.composite_score(METRICS_A, True)),
        "design_full_A": _r(P.design_full_score(FULL_A)),
        "verdicts": list(P.track_verdicts(0.81, 0.64)),
        "verdicts_low": list(P.track_verdicts(0.52, 0.41)),
        "verdicts_edge": list(P.track_verdicts(0.75, 0.80)),
        "box_quality": [
            list(P.box_quality(0.31, 0.008, 0.003)),   # 检出低 + 框太小
            list(P.box_quality(0.42, 0.01, 0.0)),      # 检出偏低 + 框太小
            list(P.box_quality(0.6, 0.06, 0.06)),      # 正常
            list(P.box_quality(0.7, 0.40, 0.10)),      # 框偏松 + 两侧差 4 倍
            list(P.box_quality(0.2, 0.0001, 0.0001)),  # 多项叠满 → 触底 0.30
        ],
        "schema_version": P.SCHEMA_VERSION,
    }


def _strip_tracks(d: dict) -> dict:
    """把 fixture 伪装成老结果：去掉双轨/拆解/区间字段，逼 ensure_tracks 现场补算。"""
    d = copy.deepcopy(d)
    o = d.get("overall") or {}
    for k in ("design", "design_parts", "design_verdict", "trace", "trace_parts", "trace_verdict",
              "design_breakdown", "trace_breakdown", "design_ci", "trace_ci"):
        o.pop(k, None)
    for f in d.get("features") or []:
        f.pop("design", None)
        f.pop("trace", None)
    return d


def fixture_snapshot() -> dict:
    out = {}
    for p in sorted(FIX_DIR.glob("*.json")):
        raw = _strip_tracks(json.loads(p.read_text("utf-8")))
        res = P.ensure_tracks(copy.deepcopy(raw))
        o = res["overall"]
        db = o.get("design_breakdown") or {}
        tb = o.get("trace_breakdown") or {}
        d_sum = sum(x["contrib"] for x in db.get("parts", []))
        if db.get("full"):
            d_sum += db["full"].get("patch_contrib", 0) + db["full"].get("color_contrib", 0)
        t_sum = sum(x["contrib"] for x in tb.get("parts", [])) + (tb.get("full") or {}).get("contrib", 0)
        # 幂等：再跑一遍应完全一致
        again = P.ensure_tracks(copy.deepcopy(res))
        same_twice = (json.dumps(res, ensure_ascii=False, sort_keys=True)
                      == json.dumps(again, ensure_ascii=False, sort_keys=True))
        out[p.stem] = {
            "design": _r(o["design"]),
            "design_parts": _r(o["design_parts"]),
            "design_verdict": o["design_verdict"],
            "trace": _r(o["trace"]),
            "trace_parts": _r(o["trace_parts"]),
            "trace_verdict": o["trace_verdict"],
            "design_ci": o["design_ci"],
            "trace_ci": o["trace_ci"],
            "design_sum_matches": abs(d_sum - o["design"]) < 2e-3,
            "trace_sum_matches": abs(t_sum - o["trace"]) < 2e-3,
            "breakdown_parts": len(db.get("parts", [])),
            "excluded": len(db.get("excluded", [])),
            "idempotent": same_twice,
        }
    return out


def snapshot() -> dict:
    return {"formulas": formula_snapshot(), "fixtures": fixture_snapshot()}


def _close(a, b, tol=1e-4) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    return a == b


def main(argv: list[str]) -> int:
    cur = snapshot()
    if "--update" in argv:
        GOLDEN.write_text(json.dumps(cur, ensure_ascii=False, indent=1), "utf-8")
        print(f"已写入 {GOLDEN}（fixtures: {', '.join(cur['fixtures'])}）")
        return 0
    if not GOLDEN.exists():
        print("缺少 tools/golden.json，先跑 python tools/regress.py --update")
        return 2
    old = json.loads(GOLDEN.read_text("utf-8"))
    bad = []

    def walk(path, a, b):
        if isinstance(a, dict) and isinstance(b, dict) and not _is_num_dict(a) and not _is_num_dict(b):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    bad.append(f"{path}.{k}: 结构缺字段")
                else:
                    walk(f"{path}.{k}", a[k], b[k])
        elif not _close(a, b):
            bad.append(f"{path}: 现在 {a!r} ≠ golden {b!r}")

    def _is_num_dict(d):
        return bool(d) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d.values())

    walk("formulas", cur["formulas"], old.get("formulas", {}))
    walk("fixtures", cur["fixtures"], old.get("fixtures", {}))

    # 显式不变量（与 golden 无关，永远必须成立）
    for name, snap in cur["fixtures"].items():
        if not snap["design_sum_matches"]:
            bad.append(f"{name}: 设定拆解贡献求和不等于总分")
        if not snap["trace_sum_matches"]:
            bad.append(f"{name}: 描图拆解贡献求和不等于总分")
        if not snap["idempotent"]:
            bad.append(f"{name}: ensure_tracks 不幂等")
        if not (0 <= snap["design_ci"][0] <= snap["design"] <= snap["design_ci"][1] <= 1):
            bad.append(f"{name}: 设定区间没包住总分")
        if not (0 <= snap["trace_ci"][0] <= snap["trace"] <= snap["trace_ci"][1] <= 1):
            bad.append(f"{name}: 描图区间没包住总分")

    n_fx = len(cur["fixtures"])
    if bad:
        print(f"FAIL（{len(bad)} 处不一致）：")
        for b in bad[:40]:
            print("  -", b)
        return 1
    print(f"PASS · 公式检查 + {n_fx} 个 fixture（拆解求和、区间、幂等）全部通过")
    for name, snap in cur["fixtures"].items():
        print(f"  {name}: 设定 {snap['design']:.4f} {snap['design_ci']} / 描图 {snap['trace']:.4f} {snap['trace_ci']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
