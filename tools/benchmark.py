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
"""CharCompare 评测集（真值基准）工具。

用法：
    python tools/benchmark.py eval              # 用当前代码重算每条基准的分数并出 AUC / TPR / FPR
    python tools/benchmark.py eval --stored     # 不改权重（用结果里存的有效权重）只看公式
    python tools/benchmark.py list              # 列出基准条目与当前分数
    python tools/benchmark.py add <rid> same|near|diff [--name 名称] [--note 备注]
    python tools/benchmark.py add --label same --pick    # 从历史里按名称找一个结果（交互式不适用时用 rid）
    python tools/benchmark.py remove <rid>

说明：
  · 条目存在 data/benchmark.jsonl，一行一条 {"rid","label","name","note","added_at"}
  · label：same = 同款/同一角色设定（正例）；near = 神似但不算同一角色（近例）；
           diff = 无关（负例）
  · eval 默认对结果「重新打分」：用当前代码从已存的部件 metrics 重算
    （公式 / 档位权重 / 框质量折扣都会生效，改权重后不用重跑模型就能看基准涨没涨）；
    旧切块扫描（mode=scan 且 overall.parts_a 存在）与手动框选沿用当时的 sqrt(面积) 权重。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import pipeline as P  # noqa: E402

RESULTS = ROOT / "data" / "results"
BENCH = ROOT / "data" / "benchmark.jsonl"
LABEL_CN = {"same": "同款", "near": "近例", "diff": "无关"}
TRACKS = ("design", "trace", "similarity")


def load_entries() -> list[dict]:
    if not BENCH.exists():
        return []
    out = []
    for line in BENCH.read_text("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def save_entries(entries: list[dict]):
    BENCH.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", "utf-8")


def rescore(result: dict, fresh_weights: bool = True) -> dict:
    """按当前代码重算一条结果的 设定/描图/旧口径 分（不写回结果文件）。"""
    d = copy.deepcopy(result)
    o = d.setdefault("overall", {})
    for k in ("design", "design_parts", "design_verdict", "trace", "trace_parts", "trace_verdict",
              "design_breakdown", "trace_breakdown", "design_ci", "trace_ci"):
        o.pop(k, None)
    meta = d.get("meta") or {}
    legacy = meta.get("mode") == "manual" or (
        meta.get("mode") == "scan" and o.get("parts_a") is not None)
    for f in d.get("features") or []:
        f.pop("design", None)
        f.pop("trace", None)
        if not fresh_weights or legacy:
            continue
        if f.get("status") == "missing" or f.get("composite") is None:
            continue
        a, b = f.get("a") or {}, f.get("b") or {}
        area = max(float(a.get("area_ratio") or 0), float(b.get("area_ratio") or 0))
        feat = P.Feature(name=f.get("name", ""), prompt=f.get("prompt", ""),
                         weight=float(f.get("weight") or 1.0),
                         unique=bool(f.get("unique", True)), note=f.get("note", ""))
        w0, _ = P.spec_weight(feat, area)
        q, _ = P.box_quality(min(float(a.get("score") or 0), float(b.get("score") or 0)),
                             float(a.get("area_ratio") or 0), float(b.get("area_ratio") or 0))
        f["weight_eff"] = round(max(0.05, w0 * q), 3)
    return P.ensure_tracks(d)


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def best_youden(pos: list[float], neg: list[float]):
    """最佳 Youden 阈值：只在相邻两个样本点之间取中点，避免把阈值压在某条样本的分数上。"""
    if not pos or not neg:
        return None
    vals = sorted(set(pos + neg))
    cands = [(vals[0] - 1e-6, 0.0)]
    for a, b in zip(vals, vals[1:]):
        cands.append(((a + b) / 2, b - a))
    cands.append((vals[-1] + 1e-6, 0.0))
    best = None
    for t, gap in cands:
        tpr = sum(1 for v in pos if v >= t) / len(pos)
        fpr = sum(1 for v in neg if v >= t) / len(neg)
        j = tpr - fpr
        key = (round(j, 9), gap)
        if best is None or key > best[4]:
            best = (t, tpr, fpr, j, key)
    return best


def at_threshold(pos: list[float], neg: list[float], t: float):
    if not pos or not neg:
        return None
    return (sum(1 for v in pos if v >= t) / len(pos),
            sum(1 for v in neg if v >= t) / len(neg))


def cmd_eval(args) -> int:
    entries = load_entries()
    if not entries:
        print("基准集是空的：先 python tools/benchmark.py add <rid> same|near|diff")
        return 2
    rows = []
    for e in entries:
        p = RESULTS / f"{e['rid']}.json"
        if not p.exists():
            rows.append({"entry": e, "missing": True})
            continue
        res = rescore(json.loads(p.read_text("utf-8")), fresh_weights=not args.stored)
        o = res.get("overall") or {}
        rows.append({"entry": e, "missing": False,
                     "design": o.get("design"), "trace": o.get("trace"),
                     "similarity": o.get("similarity") or o.get("score"),
                     "design_verdict": o.get("design_verdict"), "trace_verdict": o.get("trace_verdict"),
                     "ci": o.get("design_ci")})

    print("基准集：" + " / ".join(f"{LABEL_CN[k]} {sum(1 for r in rows if r['entry']['label'] == k)}"
                               for k in ("same", "near", "diff"))
          + f"  · 共 {len(rows)} 条  · {'用结果里存的有效权重' if args.stored else '按当前代码重算权重（含框质量）'}")
    print()
    print(f"{'标签':<4} {'设定':>6} {'描图':>6} {'旧口径':>6}  名称 / 备注  (rid)")
    print("-" * 92)
    for r in rows:
        e = r["entry"]
        if r["missing"]:
            print(f"{LABEL_CN.get(e['label'], e['label']):<4} {'—':>6} {'—':>6} {'—':>6}  {e.get('name', '')}  ({e['rid']} 结果文件不存在)")
            continue
        note = f"  「{e['note']}」" if e.get("note") else ""
        print(f"{LABEL_CN.get(e['label'], e['label']):<4} {r['design'] * 100:6.1f} {r['trace'] * 100:6.1f} "
              f"{r['similarity'] * 100:6.1f}  {e.get('name', '')}{note}  ({e['rid']})")
    print()

    pos_lab = {"same"}
    neg_lab = {"diff"}
    if args.near == "positive":
        pos_lab.add("near")
    elif args.near == "negative":
        neg_lab.add("near")
    print(f"近例处理：{args.near}（正例={sorted(pos_lab)}，负例={sorted(neg_lab)}）")
    print(f"{'口径':<8} {'正例均值':>8} {'负例均值':>8} {'AUC':>6}  {'Youden阈值':>9} {'TPR':>5} {'FPR':>5}   固定阈值→TPR/FPR")
    print("-" * 100)
    fixed = {"design": (0.75, 0.60, 0.45), "trace": (0.80, 0.60, 0.45), "similarity": (0.75, 0.60, 0.45)}
    names = {"design": "设定相似度", "trace": "描图相似度", "similarity": "旧口径"}
    for key in TRACKS:
        pos = [r[key] for r in rows if not r["missing"] and r["entry"]["label"] in pos_lab
               and r.get(key) is not None]
        neg = [r[key] for r in rows if not r["missing"] and r["entry"]["label"] in neg_lab
               and r.get(key) is not None]
        if not pos or not neg:
            print(f"{names[key]:<8} 正例 {len(pos)} 条 / 负例 {len(neg)} 条 —— 两类都有才能算 AUC")
            continue
        a = auc(pos, neg)
        by = best_youden(pos, neg)
        fx = "  ".join(f"{t:.2f}:{at_threshold(pos, neg, t)[0] * 100:.0f}/{at_threshold(pos, neg, t)[1] * 100:.0f}"
                       for t in fixed[key])
        print(f"{names[key]:<8} {sum(pos) / len(pos) * 100:8.1f} {sum(neg) / len(neg) * 100:8.1f} "
              f"{a:6.3f}  {by[0]:9.3f} {by[1] * 100:4.0f}% {by[2] * 100:4.0f}%   {fx}")
    warns = []
    for key, ths in (("design", (0.75, 0.60)), ("trace", (0.80, 0.60))):
        pos = [r[key] for r in rows if not r["missing"] and r["entry"]["label"] in pos_lab and r.get(key) is not None]
        neg = [r[key] for r in rows if not r["missing"] and r["entry"]["label"] in neg_lab and r.get(key) is not None]
        if not pos or not neg:
            continue
        for t in ths:
            tpr, fpr = at_threshold(pos, neg, t)
            if fpr >= 0.5:
                warns.append(f"{names[key]} 的 {t:.2f} 阈值：基准集上 {round(fpr * len(neg))}/{len(neg)} 条负例也达到该阈值（FPR {fpr * 100:.0f}%），阈值偏松")
            if tpr < 0.5:
                warns.append(f"{names[key]} 的 {t:.2f} 阈值：基准集上只有 {round(tpr * len(pos))}/{len(pos)} 条正例达到（TPR {tpr * 100:.0f}%），阈值偏紧")
    n_near = sum(1 for r in rows if r["entry"]["label"] == "near")
    if n_near == 0:
        warns.append("近例（near）0 条：补几对「同画风/同元素但不是同一角色」的图后，阈值才有中间地带可校准")
    if warns:
        print()
        for w in warns:
            print("  ⚠ " + w)
    if args.json:
        out = {"near": args.near, "warnings": warns, "rows": [
            {"rid": r["entry"]["rid"], "label": r["entry"]["label"],
             **({k: r.get(k) for k in TRACKS} if not r["missing"] else {"missing": True})}
            for r in rows]}
        Path(ROOT / "data" / "benchmark_eval.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return 0


def cmd_list(args) -> int:
    entries = load_entries()
    if not entries:
        print("基准集为空")
        return 0
    for i, e in enumerate(entries, 1):
        print(f"{i:>2}. [{LABEL_CN.get(e['label'], e['label'])}] {e['rid']}  {e.get('name', '')}"
              + (f"  — {e['note']}" if e.get("note") else ""))
    return 0


def cmd_add(args) -> int:
    rid = args.rid
    p = RESULTS / f"{rid}.json"
    if not p.exists():
        print(f"结果不存在：{p}")
        return 2
    if args.label not in ("same", "near", "diff"):
        print("label 只能是 same / near / diff")
        return 2
    d = json.loads(p.read_text("utf-8"))
    entries = [e for e in load_entries() if e.get("rid") != rid]
    entries.append({"rid": rid, "label": args.label,
                    "name": args.name or f"{d.get('meta', {}).get('mode', '')} · {rid}",
                    "note": args.note or "", "added_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    save_entries(entries)
    print(f"已加入基准集：{rid} = {LABEL_CN[args.label]}（共 {len(entries)} 条）")
    return 0


def cmd_remove(args) -> int:
    entries = load_entries()
    keep = [e for e in entries if e.get("rid") != args.rid]
    if len(keep) == len(entries):
        print(f"基准集里没有 {args.rid}")
        return 1
    save_entries(keep)
    print(f"已移除 {args.rid}（剩 {len(keep)} 条）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CharCompare 评测集工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="用当前代码重算基准分数并出指标")
    e.add_argument("--stored", action="store_true", help="不重算权重，直接用结果里存的有效权重")
    e.add_argument("--near", choices=["exclude", "positive", "negative"], default="exclude",
                   help="near（近例）在二分类里怎么算，默认排除")
    e.add_argument("--json", action="store_true", help="同时写 data/benchmark_eval.json")
    sub.add_parser("list", help="列出基准条目")
    a = sub.add_parser("add", help="加一条基准")
    a.add_argument("rid")
    a.add_argument("label", choices=["same", "near", "diff"])
    a.add_argument("--name", default="")
    a.add_argument("--note", default="")
    r = sub.add_parser("remove", help="移除一条基准")
    r.add_argument("rid")
    args = ap.parse_args()
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "add":
        return cmd_add(args)
    if args.cmd == "remove":
        return cmd_remove(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
