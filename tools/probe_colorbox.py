"""探针：在检测框里按"中心主色 + 连通域"做确定性收框，看尾巴分能提多少。

不依赖 SAM，没有随机性：取框中心 1/3 的中位色当种子，把框内与该色 ΔE 相近、
且和中心相连的最大连通域当部件，外接框即新框。用来验证"框里混进裙摆"是不是
尾巴 cos/形状偏低的唯一原因。
"""
import os, sys
os.environ.setdefault("HF_HOME", r"F:\CharCompare\models\hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
sys.path.insert(0, r"F:\CharCompare\backend")

import numpy as np
from PIL import Image
from scipy.ndimage import label as ndlabel
from skimage.color import rgb2lab

import pipeline as P


def tighten_by_color(img: Image.Image, box, tol_de=26.0, min_keep=0.25, max_keep=0.97, pad=0.06):
    x, y, w, h = [int(v) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.width, x0 + max(1, w)), min(img.height, y0 + max(1, h))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return list(box), False
    sub = np.asarray(img.convert("RGB").crop((x0, y0, x1, y1)), dtype=np.float32) / 255.0
    lab = rgb2lab(sub)
    H, W = lab.shape[:2]
    ch, cw = max(4, H // 3), max(4, W // 3)
    cy0, cx0 = (H - ch) // 2, (W - cw) // 2
    seed = np.median(lab[cy0:cy0 + ch, cx0:cx0 + cw], axis=(0, 1))
    d = np.linalg.norm(lab - seed, axis=-1)
    near = (d < tol_de).astype(np.uint8)
    lm, n = ndlabel(near)
    if n == 0:
        return list(box), False
    sizes = np.bincount(lm.ravel())
    sizes[0] = 0
    ids = [i for i in np.unique(lm[cy0:cy0 + ch, cx0:cx0 + cw]) if i > 0 and sizes[i] >= 24]
    if not ids:
        return list(box), False
    i0 = max(ids, key=lambda i: sizes[i])
    m = lm == i0
    ys, xs = np.where(m)
    ny0, ny1, nx0, nx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    keep_ratio = ((nx1 - nx0) * (ny1 - ny0)) / float(W * H)
    if keep_ratio < min_keep or keep_ratio > max_keep:
        return list(box), False
    px, py = int((nx1 - nx0) * pad), int((ny1 - ny0) * pad)
    nx0, ny0 = max(0, nx0 - px), max(0, ny0 - py)
    nx1, ny1 = min(W, nx1 + px), min(H, ny1 + py)
    new = [x0 + nx0, y0 + ny0, nx1 - nx0, ny1 - ny0]
    return new, True


def main():
    a = Image.open(r"F:\CharCompare\data\uploads\88e29aa07f_a.png").convert("RGB")
    b = Image.open(r"F:\CharCompare\data\whale_song_white.png").convert("RGB")
    det = P.Detector(); det.load()
    emb = P.Embedder(); emb.load()
    prompt = "whale tail | tail fin"

    def side(img, box):
        crop = P.crop_with_pad(img, [int(v) for v in box], pad=0.0)
        return crop

    for name, img in (("A", a), ("B", b)):
        small, sc = P.resize_long_edge(img, 1024)
        best = None
        for pr in P.split_prompts(prompt):
            for r in det.detect(small, pr, 0.22, topk=3):
                if best is None or r["score"] > best["score"]:
                    best = r
                    best["pr"] = pr
        box = [best["box"][0] / sc, best["box"][1] / sc, best["box"][2] / sc, best["box"][3] / sc]
        ar0 = box[2] * box[3] / (img.width * img.height)
        nb, applied = tighten_by_color(img, box)
        ar1 = nb[2] * nb[3] / (img.width * img.height)
        print(f"{name}: prompt={best['pr']!r} score={best['score']:.3f} box={[round(v) for v in box]} "
              f"area={ar0*100:.1f}% -> {[round(v) for v in nb]} area={ar1*100:.1f}% applied={applied}")
        globals()[f"box_{name}"] = nb if applied else box
        globals()[f"img_{name}"] = img

    ca = side(img_A, box_A)
    cb = side(img_B, box_B)
    va, pa = emb.encode(ca)
    vb, pb = emb.encode(cb)
    cos = float(np.dot(va, vb))
    print(f"tight  cos={cos:.4f} patch={P.patch_similarity(pa, pb):.4f} "
          f"shape={P.shape_similarity(ca, cb):.4f} color={P.color_similarity_masked(ca, cb):.4f}")

    ca0 = side(img_A, [round(v) for v in box_A])
    print(f"bbox sizes: A={ca.size} B={cb.size}")


if __name__ == "__main__":
    main()
