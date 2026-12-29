# -*- coding: utf-8 -*-
"""无词扫描「回放」：用某份 historical 结果里的模型清单（clist）+ 当时的两张上传图，
重跑 analyze(listed=True)，不重新问 3b 模型 —— 用来逐项对比算法改动前后的差别（确定性、可复现）。

用法：
  python tools/replay_listed.py a2b2693b1359            # 只打印
  python tools/replay_listed.py a2b2693b1359 --save     # 覆盖写回 data/results/<id>.json（保留原 id 与 images）
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, r"F:\CharCompare\backend")
from PIL import Image  # noqa: E402
import pipeline as P  # noqa: E402
import report_png  # noqa: E402

DATA = Path(r"F:\CharCompare\data")
RESULTS = DATA / "results"
UPLOADS = DATA / "uploads"


def show(res: dict):
    ov = res["overall"]
    print(f"总 {ov['similarity'] * 100:.0f} | 加权 {ov['score'] * 100:.1f} | 覆盖 {ov['coverage'] * 100:.0f}% | "
          f"计分 {ov['matched']} | 单侧 {ov['one_side']} | missing {ov['missing']} | {ov['verdict']}")
    for f in res["features"]:
        flag = "GATE" if f.get("gate") else (f.get("status") or "")
        a, b = f.get("a") or {}, f.get("b") or {}
        def bx(s):
            x = s.get("box")
            return f"[{x[0]:.0f},{x[1]:.0f},{x[2]:.0f},{x[3]:.0f}] {s.get('area_ratio', 0) * 100:.1f}%" if x else "—"
        print(f"· {f['name']:<8} {str(f.get('composite')):>6} {flag:<8} A {bx(a):<26} B {bx(b):<26}")
        if f.get("reject"):
            print(f"      reject: {f['reject']}")
        if "--detail" in sys.argv and f.get("metrics"):
            m = f["metrics"]
            print("      metrics:", {k: (round(v, 3) if isinstance(v, (int, float)) else v)
                                     for k, v in m.items() if k in ("cos", "shape_cos", "patch", "color",
                                                                    "shape", "hash", "color_hex")})


def main():
    rid = sys.argv[1]
    save = "--save" in sys.argv
    old = json.loads((RESULTS / f"{rid}.json").read_text("utf-8"))
    na = old["images"]["a"]["url"].split("/")[-1]
    nb = old["images"]["b"]["url"].split("/")[-1]
    img_a = Image.open(UPLOADS / na).convert("RGB")
    img_b = Image.open(UPLOADS / nb).convert("RGB")
    items = old["clist"]["items"]
    feats = [P.Feature(name=it["name"], prompt=(it["prompt"] or it["name"]), weight=1.0,
                       unique=True, note="模型自列清单") for it in items]
    an = P.Analyzer(DATA / "crops")
    t0 = time.time()
    res = an.analyze(img_a, img_b, feats, struct=False, tight=True, listed=True)
    res["meta"]["mode"] = "scan"
    res["meta"]["vlm"] = old["meta"].get("vlm")
    res["meta"]["elapsed_ms"] = int((time.time() - t0) * 1000)
    res["clist"] = old["clist"]
    res["images"] = old["images"]
    res["created_at"] = old.get("created_at")
    res["id"] = rid
    show(res)
    if save:
        (RESULTS / f"{rid}.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
        print("saved ->", RESULTS / f"{rid}.json")
        try:
            out = DATA / "reports" / f"{rid}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            report_png.render(res, {"crops": DATA / "crops", "uploads": UPLOADS}, out)
            print("report ->", out)
        except Exception as exc:  # noqa: BLE001
            print("report render failed:", exc)


if __name__ == "__main__":
    main()