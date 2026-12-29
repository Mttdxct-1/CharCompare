# -*- coding: utf-8 -*-
"""看无词扫描里 A/B 两侧留下的块两两之间的 cos / 配色 / match 分，判断是阈值挡掉还是真没有对。"""
import sys
from pathlib import Path

sys.path.insert(0, r"F:\CharCompare\backend")

import numpy as np  # noqa: E402

import pipeline as P  # noqa: E402

A = P.load_image(Path(r"F:\CharCompare\data\uploads\88e29aa07f_a.png"))
B = P.load_image(Path(r"F:\CharCompare\data\whale_song_white.png"))
seg = P.Segmenter()
emb = P.Embedder()
an = P.Analyzer(Path(r"F:\CharCompare\data\crops"))
sa, _ = P.resize_long_edge(A, P.SCAN_EDGE)
sb, _ = P.resize_long_edge(B, P.SCAN_EDGE)
pa = an._scan_parts(sa, seg.masks(sa), A)
pb = an._scan_parts(sb, seg.masks(sb), B)
ea = [emb.encode(p["crop"])[0] for p in pa]
eb = [emb.encode(p["crop"])[0] for p in pb]
print("parts A:", len(pa), "B:", len(pb))
for i, p in enumerate(pa):
    print(f" A{i} {p['name']:<16} area={p['area_ratio']:.3f} q={p['quality']:.2f}")
for j, p in enumerate(pb):
    print(f" B{j} {p['name']:<16} area={p['area_ratio']:.3f} q={p['quality']:.2f}")
print("\ncos matrix (行=A, 列=B):")
print("        " + " ".join(f"B{j:<5}" for j in range(len(pb))))
for i in range(len(pa)):
    print(f"A{i} " + " ".join(f"{float(np.dot(ea[i], eb[j])):.2f} " for j in range(len(pb))))
print("\ncolor sim matrix:")
for i in range(len(pa)):
    print(f"A{i} " + " ".join(
        f"{P.color_similarity_from_de(P.color_delta_e(pa[i]['color']['hex'], pb[j]['color']['hex'])):.2f} "
        for j in range(len(pb))))
print("\ntop match_score = 0.65*cos + 0.35*csim:")
rows = []
for i in range(len(pa)):
    for j in range(len(pb)):
        c = float(np.dot(ea[i], eb[j]))
        cs = P.color_similarity_from_de(P.color_delta_e(pa[i]['color']['hex'], pb[j]['color']['hex']))
        rows.append((0.65 * c + 0.35 * cs, c, cs, i, j))
rows.sort(reverse=True)
for ms, c, cs, i, j in rows[:12]:
    print(f"  ms={ms:.3f} cos={c:.3f} csim={cs:.3f} A{i}({pa[i]['name']} a={pa[i]['area_ratio']:.3f}) "
          f"| B{j}({pb[j]['name']} a={pb[j]['area_ratio']:.3f})")