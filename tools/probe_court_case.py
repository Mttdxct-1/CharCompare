# -*- coding: utf-8 -*-
"""诊断 葫芦娃 vs 福禄娃 判例：GroundingDINO 在各同义词 / 分区 / 全图下的框。"""
import sys, json
sys.path.insert(0, r"F:\CharCompare\backend")
from PIL import Image
import pipeline as P

R = r"F:\CharCompare\data"
A = Image.open(R + r"\uploads\e18831d7ba_a.png").convert("RGB")
B = Image.open(R + r"\uploads\e18831d7ba_b.png").convert("RGB")
res = json.loads(open(R + r"\results\a2b2693b1359.json", encoding="utf-8").read())
det = P.Detector()

def show(side, img, items, labels):
    d, sc = P.resize_long_edge(img, 1024)
    W, H = d.size
    print(f"\n===== {side} ({img.width}x{img.height}, det {W}x{H}, scale {sc:.3f}) =====")
    for it in items:
        print(f"-- {it['name']}: {it['prompt']}")
        for syn in it["prompt"].split("|"):
            syn = syn.strip()
            if not syn: continue
            hits = det.detect(d, syn, 0.25, topk=3)
            txt = "; ".join(f"{b['score']:.2f} [{int(b['box'][0]/sc)},{int(b['box'][1]/sc)},{int(b['box'][2]/sc)},{int(b['box'][3]/sc)}] ar={b['box'][2]*b['box'][3]/(W*H):.3f}" for b in hits)
            print(f"   full  |{syn}| -> {txt or '-'}")
            for y0, y1 in P.ZONE_BANDS:
                top, bot = int(round(H * y0)), int(round(H * y1))
                band = d.crop((0, top, W, bot))
                bw, bh = band.size
                for b in det.detect(band, syn, 0.30, topk=3):
                    x, y, w, h = b["box"]
                    box = [x / sc, (y + top) / sc, w / sc, h / sc]
                    ar = box[2] * box[3] / (img.width * img.height)
                    full_band = (w >= 0.80 * bw and h >= 0.75 * bh)
                    print(f"   zone[{y0:.2f}-{y1:.2f}] |{syn}| {b['score']:.2f} [{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}] ar={ar:.3f} full_band={full_band}")

show("A", A, res["clist"]["items"], None)
show("B", B, res["clist"]["items"], None)
