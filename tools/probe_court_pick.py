# -*- coding: utf-8 -*-
"""复现 a2b2693b1359 的 _pick_cands 决策：打印每个词两侧候选与选中的框。"""
import sys, json
sys.path.insert(0, r"F:\CharCompare\backend")
from pathlib import Path
from PIL import Image
import pipeline as P

R = Path(r"F:\CharCompare\data")
A = Image.open(R / "uploads/e18831d7ba_a.png").convert("RGB")
B = Image.open(R / "uploads/e18831d7ba_b.png").convert("RGB")
res = json.loads((R / "results/a2b2693b1359.json").read_text("utf-8"))
an = P.Analyzer(R / "crops")
det = P.Detector()
da, sa = P.resize_long_edge(A, 1024)
db, sb = P.resize_long_edge(B, 1024)

for it in res["clist"]["items"]:
    f = P.Feature(name=it["name"], prompt=it["prompt"] or it["name"], weight=1.0, unique=True)
    ca = an._candidates(det, da, sa, A, f)
    cb = an._candidates(det, db, sb, B, f)
    print(f"\n### {it['name']}  cap={P.part_area_cap(f)}  prompt={f.prompt}")
    for tag, cands in (("A", ca), ("B", cb)):
        print(f"  {tag} cands:", [(round(c['score'], 2), [int(v) for v in c['box']], c['area_ratio']) for c in cands[:6]])
    ka, na = an._pick_cands(det, da, sa, A, f)
    kb, nb = an._pick_cands(det, db, sb, B, f)
    print("  -> A:", [(round(c['score'], 2), [int(v) for v in c['box']], c['area_ratio']) for c in ka[:3]], "|", na)
    print("  -> B:", [(round(c['score'], 2), [int(v) for v in c['box']], c['area_ratio']) for c in kb[:3]], "|", nb)