"""探针：给 SAM 固定随机种子后，同一张图两次 masks() 是否完全一致。

如果能复现，收窄就能做成默认开（不再"两次结果不同"）。
"""
import os, sys, random, hashlib
os.environ.setdefault("HF_HOME", r"F:\CharCompare\models\hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, r"F:\CharCompare\backend")

import numpy as np
import torch
from PIL import Image
import pipeline as P


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def fingerprint(ms):
    sig = []
    for m in ms:
        a = m["mask"]
        ys, xs = np.where(a)
        if ys.size == 0:
            sig.append("empty")
            continue
        sig.append(f"{int(ys.min())},{int(xs.min())},{int(ys.max())},{int(xs.max())},{int(a.sum())}")
    sig.sort()
    h = hashlib.md5("|".join(sig).encode()).hexdigest()[:12]
    return len(ms), h, sig[:3]


img = Image.open(r"F:\CharCompare\data\whale_song_white.png").convert("RGB")
seg = P.Segmenter()
seg.load()
print("backend", seg.backend)

seed_all(0)
m1 = seg.masks(img)
print("run1 (seed 0):", fingerprint(m1)[:2])

seed_all(0)
m2 = seg.masks(img)
print("run2 (seed 0):", fingerprint(m2)[:2])

seed_all(7)
m3 = seg.masks(img)
print("run3 (seed 7):", fingerprint(m3)[:2])

print("same as run1:", fingerprint(m1)[1] == fingerprint(m2)[1],
      "| seed7 same:", fingerprint(m1)[1] == fingerprint(m3)[1])
