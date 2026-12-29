"""探针：按"中心主色严格连通域 + 掩码裁图"收框，扫描容差看能不能把裙摆去掉。

关键点：光靠外接框不够（外接框会把斜向的裙面一起框进去），要用 mask 直接裁图
（背景填灰），这样即使框里有别的像素也不进 crop。
"""
import os, sys
os.environ.setdefault("HF_HOME", r"F:\CharCompare\models\hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, r"F:\CharCompare\backend")

import numpy as np
from PIL import Image
from scipy.ndimage import label as ndlabel, binary_closing
from skimage.color import rgb2lab
import pipeline as P

A_img = Image.open(r"F:\CharCompare\data\uploads\88e29aa07f_a.png").convert("RGB")
B_img = Image.open(r"F:\CharCompare\data\whale_song_white.png").convert("RGB")
box_a = [797, 906, 249, 454]
box_b = [60, 472, 627, 452]


def tight_mask(img, box, tol_de=16.0, min_keep=0.08, pad=0.06):
    x, y, w, h = [int(v) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.width, x0 + w), min(img.height, y0 + h)
    sub = np.asarray(img.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.float32) / 255.0
    lab = rgb2lab(sub)
    H, W = lab.shape[:2]
    ch, cw = max(4, H // 3), max(4, W // 3)
    cy0, cx0 = (H - ch) // 2, (W - cw) // 2
    seed = np.median(lab[cy0:cy0 + ch, cx0:cx0 + cw], axis=(0, 1))
    near = (np.linalg.norm(lab - seed, axis=-1) < tol_de).astype(np.uint8)
    mean_l = float(np.mean(seed[0]))
    # 同为"深色/浅色"才允许合并，避免亮尾鳍把暗裙面黏上
    mask_l = sub.mean(-1)
    if mean_l < 0.5:
        near = near & (mask_l < 0.62)
    else:
        near = near & (mask_l > 0.35)
    near = binary_closing(near.astype(bool), np.ones((3, 3))).astype(np.uint8)
    lm, n = ndlabel(near)
    if n == 0:
        return None
    sizes = np.bincount(lm.ravel()); sizes[0] = 0
    ids = [i for i in np.unique(lm[cy0:cy0 + ch, cx0:cx0 + cw]) if i > 0]
    if not ids:
        return None
    i0 = max(ids, key=lambda i: sizes[i])
    m = lm == i0
    keep = m.mean()
    if keep < min_keep:
        return None
    ys, xs = np.where(m)
    ny0, ny1, nx0, nx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    px, py = int((nx1 - nx0) * pad), int((ny1 - ny0) * pad)
    bx = [x0 + max(0, nx0 - px), y0 + max(0, ny0 - py),
          min(W, nx1 + px) - max(0, nx0 - px), min(H, ny1 + py) - max(0, ny0 - py)]
    full = np.zeros((img.height, img.width), dtype=bool)
    full[y0:y1, x0:x1] = m
    return {"box": bx, "mask": full, "keep": keep}


ca = P.crop_masked(A_img, np.ones((A_img.height, A_img.width), bool), box_a)[0] if False else P.crop_with_pad(A_img, box_a)
emb = P.Embedder(); emb.load()
va, _ = emb.encode(ca)

for tol in (10., 12., 14., 16., 20., 26.):
    ra = tight_mask(A_img, box_a, tol)
    rb = tight_mask(B_img, box_b, tol)
    if not ra or not rb:
        print(f"tol={tol:>4}: fail A={bool(ra)} B={bool(rb)}")
        continue
    cam = P.crop_masked(A_img, ra["mask"], ra["box"])
    cbm = P.crop_masked(B_img, rb["mask"], rb["box"])
    vam, _ = emb.encode(cam); vbm, _ = emb.encode(cbm)
    cos = float(np.dot(vam, vbm))
    ar_a = ra["box"][2] * ra["box"][3] / (A_img.width * A_img.height)
    ar_b = rb["box"][2] * rb["box"][3] / (B_img.width * B_img.height)
    print(f"tol={tol:>4}: A keep={ra['keep']:.2f} area={ar_a*100:.1f}%  B keep={rb['keep']:.2f} area={ar_b*100:.1f}% "
          f"| cos={cos:.3f} shape={P.shape_similarity(cam, cbm):.3f} color={P.color_similarity_masked(cam, cbm):.3f}")
    if tol == 14.:
        cam.save(r"F:\CharCompare\data\dbg_tail_a_mask.png")
        cbm.save(r"F:\CharCompare\data\dbg_tail_b_mask.png")
