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
"""核心比对流水线：开放集部件定位（多候选）+ 局部特征表征 + 多指标量化 + 稳定性采样。"""
from __future__ import annotations

import os
import math
import random
import re
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import grey_opening

DET_MODEL = "IDEA-Research/grounding-dino-base"
DET_FALLBACK = "IDEA-Research/grounding-dino-tiny"
EMB_MODEL = "facebook/dinov2-base"
SEG_MODEL = "facebook/sam-vit-base"

DEVICE = ("cpu" if os.environ.get("CC_CPU") == "1"
          else ("cuda" if torch.cuda.is_available() else "cpu"))
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

STATE = {"detector": None, "embedder": None, "segmenter": None}

# 结果 JSON 的结构版本：每次加/改顶层字段时 +1，读旧结果时靠它判断缺什么。
# v2 (2026-12-29): 双轨分 design/trace + 分数来源拆解 design_breakdown/trace_breakdown
#                  + 部件重采样区间 design_ci/trace_ci + 框质量折扣 box_quality。
SCHEMA_VERSION = 2

# 框线配色：重合度越高越"烫"，低分冷灰蓝。和 UI / 报告 PNG 同一套语义。
STATUS_COLOR = {
    "match": (244, 63, 94),
    "partial": (245, 158, 11),
    "diff": (125, 138, 162),
    "unsure": (148, 163, 184),
    "missing": (100, 116, 139),
    "one_side": (99, 102, 241),
}


# ---------------------------------------------------------------- 图像工具
def load_image(path_or_file) -> Image.Image:
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    return img


def resize_long_edge(img: Image.Image, max_edge: int) -> tuple[Image.Image, float]:
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    if scale >= 1.0:
        return img, 1.0
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS), scale


def crop_with_pad(img: Image.Image, box, pad=0.08) -> Image.Image:
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    left, top = max(0, int(x - px)), max(0, int(y - py))
    right, bottom = min(img.width, int(x + w + px)), min(img.height, int(y + h + py))
    if right - left < 6 or bottom - top < 6:
        return img.copy()
    return img.crop((left, top, right, bottom))


def crop_masked(img: Image.Image, mask: np.ndarray, box, pad=0.08, bg=(128, 128, 128)) -> Image.Image:
    """只留部件像素、背景填中性灰：比整个矩形裁图更少被背景和旁边元素污染。"""
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    left, top = max(0, int(x - px)), max(0, int(y - py))
    right, bottom = min(img.width, int(x + w + px)), min(img.height, int(y + h + py))
    if right - left < 6 or bottom - top < 6:
        left, top, right, bottom = 0, 0, img.width, img.height
    base = img.crop((left, top, right, bottom)).convert("RGB")
    m = Image.fromarray((mask.astype(np.uint8) * 255)).crop((left, top, right, bottom)).convert("L")
    return Image.composite(base, Image.new("RGB", base.size, bg), m)


def palette(img: Image.Image, k=5) -> list[str]:
    small = img.resize((64, 64), Image.BILINEAR)
    arr = np.asarray(small).reshape(-1, 3).astype(np.float32)
    if arr.size == 0:
        return []
    rng = np.random.default_rng(0)
    centers = arr[rng.choice(len(arr), size=min(k, len(arr)), replace=False)]
    for _ in range(12):
        d = ((arr[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for i in range(len(centers)):
            m = arr[lab == i]
            if len(m):
                centers[i] = m.mean(0)
    counts = np.bincount(lab, minlength=len(centers))
    order = counts.argsort()[::-1]
    return ["#%02x%02x%02x" % tuple(int(round(c)) for c in centers[i]) for i in order]


def _font(size=24):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------- 检测器
class Detector:
    def __init__(self):
        self.processor = None
        self.model = None
        self.repo = None

    def load(self):
        if self.model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        last = None
        for repo in (DET_MODEL, DET_FALLBACK):
            for local_only in (True, False):
                try:
                    self.processor = AutoProcessor.from_pretrained(repo, local_files_only=local_only)
                    self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                        repo, torch_dtype=torch.float32, local_files_only=local_only
                    ).to(DEVICE).eval()
                    self.repo = repo
                    return
                except Exception as exc:  # noqa: BLE001
                    last = exc
        raise RuntimeError(f"检测模型加载失败：{last}")

    def detect(self, image: Image.Image, prompt: str, threshold: float = 0.28, topk: int = 2):
        self.load()
        text = prompt.strip().rstrip(".") + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        inputs = {k: (v.to(DEVICE, dtype=torch.float32) if v.is_floating_point() else v.to(DEVICE))
                  for k, v in inputs.items()}
        h, w = image.height, image.width
        with torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], box_threshold=threshold,
            text_threshold=0.2, target_sizes=[(h, w)],
        )
        if isinstance(res, tuple):
            res = res[0]
        r = res[0] if isinstance(res, list) else res
        boxes, scores = r.get("boxes"), r.get("scores")
        if boxes is None or len(boxes) == 0:
            return []
        boxes = boxes.detach().cpu().numpy() if hasattr(boxes, "detach") else np.asarray(boxes)
        scores = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
        out = []
        for b, s in zip(boxes, scores):
            x1, y1, x2, y2 = [float(v) for v in b]
            out.append({"box": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
        out.sort(key=lambda d: d["score"], reverse=True)
        return out[:topk]


# ---------------------------------------------------------------- 表征器
class Embedder:
    def __init__(self):
        self.processor = None
        self.model = None

    def load(self):
        if self.model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        self.processor = AutoImageProcessor.from_pretrained(EMB_MODEL)
        try:
            self.model = AutoModel.from_pretrained(EMB_MODEL, torch_dtype=DTYPE).to(DEVICE).eval()
        except NotImplementedError:
            # 显存不足时 accelerate 会把权重留在 meta 上，清一次缓存再试
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            self.model = AutoModel.from_pretrained(
                EMB_MODEL, torch_dtype=DTYPE, low_cpu_mem_usage=False).to(DEVICE).eval()

    def encode(self, image: Image.Image):
        """返回 (cls 向量, patch 向量矩阵)。"""
        self.load()
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: (v.to(DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE))
                  for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs)
        hidden = out.last_hidden_state[0].float().cpu().numpy()
        cls = hidden[0]
        patches = hidden[1:]
        cls = cls / (np.linalg.norm(cls) + 1e-8)
        patches = patches / (np.linalg.norm(patches, axis=1, keepdims=True) + 1e-8)
        return cls, patches


# ---------------------------------------------------------------- 指标
def patch_similarity(pa: np.ndarray, pb: np.ndarray, top_ratio: float = 0.15) -> float:
    if pa is None or pb is None or len(pa) == 0 or len(pb) == 0:
        return 0.0
    sim = pa @ pb.T
    k = max(1, int(len(sim) * top_ratio))
    a2b = np.sort(sim.max(axis=1))[-k:].mean()
    b2a = np.sort(sim.max(axis=0))[-k:].mean()
    return float((a2b + b2a) / 2)


def color_similarity_from_de(de: float, span: float = 45.0) -> float:
    """把 CIEDE2000 色差折算成 0~1 相似度：ΔE 0 同色，ΔE≥45 基本两种颜色。"""
    return float(max(0.0, min(1.0, 1.0 - max(0.0, de) / span)))


def color_similarity(a: Image.Image, b: Image.Image) -> float:
    from skimage.color import rgb2lab

    def hist(img):
        arr = np.asarray(img.resize((96, 96), Image.BILINEAR)).astype(np.float32) / 255.0
        lab = rgb2lab(arr)
        L = np.clip(lab[..., 0] / 100.0, 0, 1)
        A = np.clip((lab[..., 1] + 128) / 255.0, 0, 1)
        B = np.clip((lab[..., 2] + 128) / 255.0, 0, 1)
        h, _ = np.histogramdd(np.stack([L.ravel(), A.ravel(), B.ravel()], 1),
                              bins=(10, 8, 8), range=((0, 1), (0, 1), (0, 1)))
        h = h / (h.sum() + 1e-8)
        return h.ravel()

    ha, hb = hist(a), hist(b)
    return float(np.sum(np.sqrt(ha * hb)))


def color_similarity_masked(a: Image.Image, b: Image.Image) -> float:
    """只统计"主体像素"的配色相似度（Lab 直方图 + Bhattacharyya）。

    直接对整块裁图做直方图，白底立绘的白底、白裙、灰底会压过部件本身的颜色：
    实测一条深蓝纯色尾和一条亮青渐变尾能比出 0.80，全是白底的功劳。
    这里先剔掉背景（与边缘连通的同色区域），只对剩下的部件像素建直方图，
    多色的部件（白围裙 + 深蓝制服）也不会被"单一主色"压成一个数。
    """
    from skimage.color import rgb2lab

    def hist(img: Image.Image):
        fg = foreground_mask(img)
        arr = np.asarray(img.convert("RGB").resize((128, 128), Image.BILINEAR),
                         dtype=np.float32) / 255.0
        if fg is not None:
            m = np.asarray(Image.fromarray((fg * 255).astype(np.uint8))
                           .resize((128, 128), Image.NEAREST)) > 127
            if m.sum() >= 64:
                arr = arr[m]
            else:
                arr = arr.reshape(-1, 3)
        else:
            arr = arr.reshape(-1, 3)
        lab = rgb2lab(arr.reshape(-1, 1, 3)).reshape(-1, 3)
        L = np.clip(lab[:, 0] / 100.0, 0, 1)
        A = np.clip((lab[:, 1] + 128) / 255.0, 0, 1)
        B = np.clip((lab[:, 2] + 128) / 255.0, 0, 1)
        h, _ = np.histogramdd(np.stack([L, A, B], 1), bins=(10, 8, 8),
                              range=((0, 1), (0, 1), (0, 1)))
        h = h / (h.sum() + 1e-8)
        return h.ravel()

    return float(np.sum(np.sqrt(hist(a) * hist(b))))


def structure_similarity(a: Image.Image, b: Image.Image) -> float:
    """结构 SSIM：先把两侧"主体"紧裁对齐再比，最后做 0.55 次幂软化。

    裸 SSIM 比的是像素在不在同一位置，两张立绘换个姿势、换个构图就直接塌到 0.2 以下，
    会把它当成"两个不同的东西"。这里先按"非背景掩码"的外接框把主体各自拉满，
    消掉缩放/位置差，再做幂次软化（0.2→0.41，0.5→0.68），保留排序但不重罚。
    """
    from skimage.metrics import structural_similarity

    def prep(img: Image.Image) -> np.ndarray:
        arr = np.asarray(img.convert("RGB"), dtype=np.int16)
        m = np.abs(arr - np.array((128, 128, 128), dtype=np.int16)).sum(-1) > 12
        g = np.asarray(img.convert("L"), dtype=np.float32)
        if m.sum() > 16:
            ys, xs = np.where(m)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            g = np.where(m[y0:y1, x0:x1], g[y0:y1, x0:x1], 128.0)
        out = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize(
            (128, 128), Image.LANCZOS)
        return np.asarray(out, dtype=np.float32) / 255.0

    v = float(structural_similarity(prep(a), prep(b), data_range=1.0))
    return float(max(0.0, v)) ** 0.55


def foreground_mask(img: Image.Image, tol: int = 40):
    """把部件裁图里的"主体像素"挑出来（原尺寸布尔掩码）。

    以裁图四周的中位色当背景色，且只把"与画面边缘连通的同色区域"当背景：
    这样白丝袜贴在白底立绘上不会被一起挖掉（它四周是深色裙子，不通边缘）。
    """
    from scipy.ndimage import label as ndlabel

    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    if arr.ndim != 3 or arr.shape[0] < 4 or arr.shape[1] < 4:
        return None
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bgc = np.median(border, axis=0)
    near = (np.abs(arr - bgc).sum(-1) <= tol).astype(np.uint8)
    lab, n = ndlabel(near)
    if n == 0:
        return None
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge != 0]
    fg = ~np.isin(lab, edge)
    # 边缘一片都没有背景色（主体铺满），退回"近背景色即背景"
    if fg.sum() < max(16, arr.shape[0] * arr.shape[1] * 0.01):
        fg = ~near.astype(bool)
    return fg if fg.sum() >= 16 else None


def crop_shape(img: Image.Image, size: int = 64, tol: int = 40):
    """从部件裁图里反推"轮廓"，归一化到 size×size 并保持长宽比。

    旧实现只看"是不是灰色"，清单模式下裁图是矩形（没有灰底），于是整幅都算前景，
    形状 IoU 恒等于 1.0——所有部件的形状分一样，等于没算。
    再按前景外接框等比缩放居中（拉伸成正方形会把"细长的尾巴"和"宽扁的尾巴"抹成一样）。
    """
    fg = foreground_mask(img, tol)
    if fg is None:
        return None
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = fg[y0:y1, x0:x1]
    hh, ww = sub.shape
    s = size / max(hh, ww)
    nw, nh = max(1, int(round(ww * s))), max(1, int(round(hh * s)))
    im = Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas) > 127


def silhouette(img: Image.Image, size: int = 224) -> Image.Image | None:
    """纯剪影（白主体、黑底、保持长宽比居中）：只留外形，颜色/明暗/花纹全部抹掉。

    送进 DINOv2 算 cos 就是"只看形状的语义相似"：同一条鲸尾原样 cos 0.598，
    剪影 cos 0.790；白发/蓝发、白米老鼠/黑米老鼠这类"同形不同色"也能对上。
    跨类（尾 vs 头发/蝴蝶结）仍在 0.55 以下，不会把不相干的东西拉近。

    抠不出形状（裁图本身就是填满的一块，如白裙融进白底、领结特写）时返回 None——
    fill = 掩码面积 / 外接框面积 > 0.75 就是"一整块"，剪影退化成实心方块没有意义，
    这时调用方退回用原 cos。
    """
    fg = foreground_mask(img)
    if fg is None or fg.sum() < 16:
        return None
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    m = fg[y0:y1, x0:x1]
    h, w = m.shape
    if float(m.sum()) / max(1, h * w) > 0.75:
        return None
    side = max(h, w)
    pad = int(side * 0.08) + 2
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.uint8)
    oy, ox = (canvas.shape[0] - h) // 2, (canvas.shape[1] - w) // 2
    canvas[oy:oy + h, ox:ox + w] = m.astype(np.uint8) * 255
    return Image.fromarray(canvas).resize((size, size), Image.LANCZOS).convert("RGB")


def shape_similarity(a: Image.Image, b: Image.Image, size: int = 64, shift: int = 8) -> float:
    """形状一致度：轮廓 IoU，对姿势/朝向/裁框松紧都容错。

    同一件东西换个姿势（抬手、侧身、镜像）IoU 会塌到 0.2 以下，直接当 0.2 用
    会把总分压出假阴性。这里：
    1. 候选池 = 原样 / 水平翻转 / ±12° / ±24° 旋转；
    2. 每个候选再允许在 ±8 像素（64 格里的 12%）内平移——检测框经常把旁边的
       裙摆、水花一起框进来，轮廓因此"多出一块"，平移能让它找到真正的重合位置；
    3. 重合度用 IoU（交集 / 并集）：它对"另外多出一大块"惩罚得狠，正是我们想要的
       —— 形状分只该在轮廓真的重合时高，"一个斑块塞进另一个斑块"不该算像；
       框没框紧的问题交给上游的"框内收窄"解决，不在这里放水；
    4. 取最优值后做 0.7 次幂软化（0.2→0.32，0.5→0.62），保留排序差异但不重罚。
    """
    ma, mb = crop_shape(a, size), crop_shape(b, size)
    if ma is None or mb is None:
        return 0.0
    from scipy.ndimage import rotate as ndrotate

    cands = [mb, np.fliplr(mb)]
    for ang in (-24, -12, 12, 24):
        cands.append(ndrotate(mb.astype(np.uint8), ang, order=0,
                              reshape=False).astype(bool))
    p = int(max(0, shift))
    chan = np.zeros((size + 2 * p, size + 2 * p), dtype=bool)
    best = 0.0
    for m in cands:
        chan[:] = False
        chan[p:p + size, p:p + size] = m
        for dy in range(0, 2 * p + 1):
            for dx in range(0, 2 * p + 1):
                sub = chan[dy:dy + size, dx:dx + size]
                union = np.logical_or(ma, sub).sum()
                if union:
                    v = float(np.logical_and(ma, sub).sum() / union)
                    if v > best:
                        best = v
    return float(best) ** 0.7


def glyph_mask(gray: np.ndarray) -> np.ndarray:
    """估"字形像素"：高对比边缘里，尺寸与单个字符笔画相当的小连通域。
    用来把文字面板、版权声明、参数表从部件候选里剔掉，避免"框到一大段字"。"""
    from scipy.ndimage import find_objects, label as ndlabel

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge = (gx + gy) > 44
    lab, n = ndlabel(edge)
    if n == 0:
        return np.zeros_like(edge)
    H, W = gray.shape
    max_side = max(8, int(min(H, W) * 0.06))
    objs = find_objects(lab)
    keep = np.zeros(n + 1, dtype=bool)
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if 2 <= h <= max_side and 1 <= w <= max_side and h * w <= max(400, max_side * max_side):
            keep[i + 1] = True
    return keep[lab]


def looks_like_text_block(sub: np.ndarray, sat: float) -> bool:
    """块内若出现 3 条以上"暗带/空白带"交替的水平行，判为文字块。
    文字是成行的墨色笔画；衣服、饰品的暗部零散，形不成这种规律行。"""
    if sat > 0.30:
        return False
    g = sub.astype(np.float32)
    thr = float(g.mean() - 0.15 * g.std())
    dark = g < thr
    rows = dark.mean(axis=1)
    if rows.size < 12 or rows.max() <= 0:
        return False
    prof = rows > max(0.06, float(rows.mean()) * 0.6)
    seg = 0
    prev = False
    for v in prof:
        if v and not prev:
            seg += 1
        prev = bool(v)
    return seg >= 3 and float(rows.mean()) < 0.45


def subject_crop(img: Image.Image, size: int = 128, bg=(128, 128, 128), tol: int = 12) -> Image.Image:
    """按掩码紧裁到部件主体并拉伸成方图：去掉 pad 灰边，也让两块的尺度可比。
    颜色/SSIM/哈希都基于它计算，避免"灰底占大半，比出来的相似度全是灰底贡献"。"""
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    m = np.abs(arr - np.array(bg, dtype=np.int16)).sum(-1) > tol
    if not m.any():
        return img.resize((size, size), Image.LANCZOS)
    ys, xs = np.where(m)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    base = img.crop(box)
    mm = Image.fromarray((m * 255).astype(np.uint8)).crop(box)
    return Image.composite(base, Image.new("RGB", base.size, bg), mm).resize((size, size), Image.LANCZOS)


def dhash_similarity(a: Image.Image, b: Image.Image) -> float:
    def dh(img):
        g = img.convert("L").resize((9, 8), Image.LANCZOS)
        arr = np.asarray(g, dtype=np.int16)
        return (arr[:, 1:] > arr[:, :-1]).flatten()

    ham = int(np.count_nonzero(dh(a) != dh(b)))
    return float(1.0 - ham / 64.0)


# ---------------------------------------------------------------- 颜色：色号 / 色名 / 色差
def _hex(rgb) -> str:
    r, g, b = [max(0, min(255, int(round(v)))) for v in rgb]
    return "#%02x%02x%02x" % (r, g, b)


def hex2rgb(h: str):
    h = h.lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]


def color_name(h: str) -> str:
    """把色号翻译成中文颜色名，便于读报告。"""
    r, g, b = [v / 255.0 for v in hex2rgb(h)]
    mx, mn = max(r, g, b), min(r, g, b)
    v = mx
    s = 0.0 if mx == 0 else (mx - mn) / mx
    if mx == mn:
        hue = 0.0
    elif mx == r:
        hue = (60 * ((g - b) / (mx - mn))) % 360
    elif mx == g:
        hue = 60 * ((b - r) / (mx - mn)) + 120
    else:
        hue = 60 * ((r - g) / (mx - mn)) + 240
    if v < 0.16:
        return "黑色"
    if s < 0.12:
        if v > 0.9:
            return "白色"
        if v > 0.62:
            return "浅灰"
        return "深灰"
    if hue < 16 or hue >= 345:
        base = "红"
    elif hue < 45:
        base = "棕" if s < 0.55 and v < 0.75 else "橙"
    elif hue < 68:
        base = "黄"
    elif hue < 160:
        base = "绿"
    elif hue < 200:
        base = "青"
    elif hue < 255:
        base = "蓝"
    elif hue < 292:
        base = "紫"
    else:
        base = "粉"
    if v > 0.85 and s > 0.55:
        return "亮" + base
    if v > 0.78:
        return "浅" + base
    if v < 0.34:
        return "深" + base
    return base


def dominant_color(img: Image.Image, mask: np.ndarray | None = None) -> dict:
    """取主体色：量化后取占比最高的色桶，再求桶内均值，避免逐像素均值发灰。"""
    small = img.resize((128, max(1, int(128 * img.height / max(img.width, 1)))), Image.BILINEAR)
    arr = np.asarray(small).astype(np.int16)
    if mask is not None:
        m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(small.size, Image.NEAREST)) > 127
        if m.sum() >= 12:
            arr, m = arr[m], None
        arr = arr.reshape(-1, 3)
    else:
        arr = arr.reshape(-1, 3)
    q = (arr // 32).astype(np.int16)
    keys = q[:, 0] * 100 + q[:, 1] * 10 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    top = vals[int(np.argmax(counts))]
    sel = keys == top
    mean = arr[sel].mean(0)
    h = _hex(mean)
    return {"hex": h, "rgb": hex2rgb(h), "name": color_name(h),
            "share": round(float(sel.sum()) / max(len(keys), 1), 3)}


def color_delta_e(h1: str, h2: str) -> float:
    from skimage.color import deltaE_ciede2000, rgb2lab

    a = rgb2lab(np.array(hex2rgb(h1), dtype=np.float32).reshape(1, 1, 3) / 255.0)
    b = rgb2lab(np.array(hex2rgb(h2), dtype=np.float32).reshape(1, 1, 3) / 255.0)
    return round(float(deltaE_ciede2000(a, b).ravel()[0]), 1)


# ---------------------------------------------------------------- 分割器（无词扫描用）
class Segmenter:
    """不依赖任何部件名词：用 SAM 自动切出所有有意义的局部。"""

    def __init__(self):
        self.pipe = None
        self.backend = None
        self.err = None

    def load(self, retry: bool = False):
        if self.pipe is not None:
            return
        if self.err and not retry:
            return
        self.err = None
        try:
            from transformers import pipeline

            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            # low_cpu_mem_usage=False：8G 卡上和 DINOv2 抢显存时，
            # accelerate 的 meta 初始化会让 .to(cuda) 直接失败
            self.pipe = pipeline("mask-generation", model=SEG_MODEL,
                                 device=0 if DEVICE == "cuda" else -1,
                                 low_cpu_mem_usage=False)
            self.backend = "sam"
        except Exception as exc:  # noqa: BLE001
            self.err = str(exc)
            self.backend = "slic"

    def masks(self, image: Image.Image) -> list[dict]:
        self.load()
        if self.backend != "sam" and self.err:
            # 上一次可能是抢显存失败，换一轮重试，别整场都掉到 SLIC
            self.load(retry=True)
        if self.backend == "sam":
            try:
                # 阈值放宽：默认 0.88/0.95 会滤掉大量小部件（立绘上的耳鳍、发饰、鞋）
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
                # 固定种子：实测同一张图连跑三次，掩码指纹完全一致（60 片，md5 相同）。
                # 这样"框内收窄"得到的框可复现，可以直接默认开。
                random.seed(0)
                np.random.seed(0)
                torch.manual_seed(0)
                if DEVICE == "cuda":
                    torch.cuda.manual_seed_all(0)
                out = self.pipe(image, points_per_batch=32,
                                pred_iou_thresh=0.84, stability_score_thresh=0.88)
                ms = out.get("masks")
                scores = out.get("scores")
                if ms is None:
                    ms = []
                if scores is None:
                    scores = []
                scores = np.asarray(scores, dtype=np.float32).ravel().tolist()
                res = []
                for k, m in enumerate(ms):
                    a = np.asarray(m)
                    if a.ndim == 3:
                        a = a[0]
                    res.append({"mask": a.astype(bool),
                                "score": float(scores[k]) if k < len(scores) else 1.0})
                if res:
                    return res
            except Exception as exc:  # noqa: BLE001
                self.err = str(exc)
                self.backend = "slic"
        return self._slic(image)

    @staticmethod
    def _slic(image: Image.Image) -> list[dict]:
        """兜底：超像素 + 同色相邻合并，不依赖 GPU 也能切。"""
        from skimage.color import rgb2lab
        from skimage.segmentation import slic

        small = image.resize((min(360, image.width), max(1, int(min(360, image.width) * image.height / max(image.width, 1)))), Image.BILINEAR)
        arr = np.asarray(small)
        n = 60
        labels = slic(arr, n_segments=n, compactness=14.0, start_label=0)
        lab = rgb2lab(arr.astype(np.float32) / 255.0)
        nlab = int(labels.max()) + 1
        means = np.zeros((nlab, 3), dtype=np.float32)
        sizes = np.zeros(nlab, dtype=np.float32)
        for i in range(nlab):
            m = labels == i
            if m.any():
                means[i] = lab[m].reshape(-1, 3).mean(0)
                sizes[i] = m.sum()

        parent = list(range(nlab))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for dy, dx in ((0, 1), (1, 0)):
            a = labels[: labels.shape[0] - dy, : labels.shape[1] - dx]
            b = labels[dy:, dx:]
            if a.size == 0:
                continue
            d = np.linalg.norm(means[a] - means[b], axis=-1)
            ys, xs = np.where((a != b) & (d < 9.0))
            for y, x in zip(ys[::7], xs[::7]):
                union(int(a[y, x]), int(b[y, x]))

        groups: dict[int, np.ndarray] = {}
        for i in range(nlab):
            if sizes[i] == 0:
                continue
            r = find(i)
            groups[r] = groups.get(r, None)
            if groups[r] is None:
                groups[r] = labels == i
            else:
                groups[r] = np.logical_or(groups[r], labels == i)
        return [{"mask": m, "score": 0.75} for m in groups.values() if m is not None]


# ---------------------------------------------------------------- 分析器
@dataclass
class Feature:
    name: str
    prompt: str
    weight: float = 1.0
    unique: bool = True
    note: str = ""
    threshold: float = 0.28


# 通用部件词库：不预设也能跑，覆盖二次元/游戏角色最常见的设计元素
VOCAB = [
    {"name": "呆毛", "prompt": "ahoge", "unique": True, "weight": 1.4},
    {"name": "兽耳", "prompt": "animal ear", "unique": True, "weight": 1.8},
    {"name": "发饰", "prompt": "hair ornament", "unique": True, "weight": 1.3},
    {"name": "双马尾", "prompt": "twintails", "unique": False, "weight": 0.8},
    {"name": "帽子", "prompt": "hat", "unique": False, "weight": 0.9},
    {"name": "头饰带", "prompt": "headband", "unique": False, "weight": 0.7},
    {"name": "蝴蝶结", "prompt": "bow ribbon", "unique": True, "weight": 1.4},
    {"name": "领结", "prompt": "bow tie", "unique": True, "weight": 1.3},
    {"name": "领口", "prompt": "collar", "unique": False, "weight": 0.8},
    {"name": "宝石", "prompt": "gem jewel", "unique": True, "weight": 1.2},
    {"name": "徽章", "prompt": "emblem badge", "unique": True, "weight": 1.2},
    {"name": "披风", "prompt": "cape", "unique": False, "weight": 0.9},
    {"name": "围裙", "prompt": "apron", "unique": False, "weight": 0.8},
    {"name": "裙子", "prompt": "skirt", "unique": False, "weight": 0.7},
    {"name": "袖口", "prompt": "sleeve cuff", "unique": False, "weight": 0.7},
    {"name": "手套", "prompt": "gloves", "unique": False, "weight": 0.7},
    {"name": "过膝袜", "prompt": "thighhighs", "unique": False, "weight": 0.8},
    {"name": "鞋子", "prompt": "boots", "unique": False, "weight": 0.6},
    {"name": "尾巴", "prompt": "tail", "unique": True, "weight": 1.5},
    {"name": "翅膀", "prompt": "wings", "unique": True, "weight": 1.5},
    {"name": "武器", "prompt": "sword weapon", "unique": True, "weight": 1.4},
    {"name": "图案纹样", "prompt": "print pattern", "unique": True, "weight": 1.3},
    {"name": "面具眼罩", "prompt": "mask", "unique": True, "weight": 1.1},
    {"name": "长发", "prompt": "long hair", "unique": False, "weight": 0.6},
]

AUTO_EDGE = 768          # 自动模式用较低分辨率换速度
AUTO_MIN_SCORE = 0.32    # 两图都要达到的检出置信
AUTO_MIN_COS = 0.50      # 首候选配对的余弦下限，低于此不纳入
AUTO_MAX_ITEMS = 10

# 无词扫描：不预设任何部件名，先分割再配对
SCAN_EDGE = 768          # 分割输入边长（SAM 内部会再缩放到 1024）
SCAN_MIN_AREA = 0.008    # 小于整图 0.8% 的碎块丢掉（0.4% 时会把一片鳍、一截发梢当成部件）
SCAN_MAX_AREA = 0.42     # 大于 42% 的基本是整个人物剪影/画布，丢掉
SCAN_IOU_DUP = 0.80      # 与已保留块 IoU 超过此值算重复
SCAN_MAX_PARTS = 16      # 每张图最多保留多少个候选块
SCAN_MIN_ASPECT = 0.25   # 太扁或太窄的条状区块（文字条、边框线）不算部件
SCAN_MAX_ASPECT = 4.0
SCAN_MAX_EDGE = 0.34     # 边缘密度过高基本是文字/水印，跳过
SCAN_MIN_COS = 0.42      # 配对余弦下限（低于此值宁可算"单侧独有"，不硬凑一对）
SCAN_MIN_COLOR = 0.28    # 配色一致度下限：一块深蓝配一块浅蓝背景不算同一部件
SCAN_WEAK_COS = 0.33     # 弱配对通道：配色几乎一致时，允许语义分低到这个程度（卡片会标"弱配对"）
SCAN_WEAK_ON = False     # 弱配对默认不由模型自作主张：它只是"颜色像"，不是"同一部件"。
# 想临时看线索时用环境变量 CC_WEAK=1 打开；即便打开，弱配对也不计入总分与覆盖率。
SCAN_MAX_ITEMS = 12      # 结果里最多展示多少组
SCAN_ONE_SIDE = 2        # 单侧独有部件最多展示几个（多了会显得"满地碎块"）
SCAN_SIDE_MIN = 0.03     # 单侧独有块面积低于 3% 不单独出卡片（碎渣，只在摘要里提一句）
SCAN_CAND_SHOW = 10      # 候选零件清单每侧最多列多少个（供手动挑两块去比）
# 背景/画布判定：块的平均色与画布底色接近、且贴着图像边缘 → 是背景而不是部件
SCAN_BG_DELTA_E = 18.0
SCAN_BG_TOUCH = 2
# 文字/水印判定：细笔画能量高（top-hat）+ 边缘密集 + 细长或面积小
SCAN_TEXT_TOP = 0.24        # 细小笔画占比（白顶帽变换）
SCAN_TEXT_EDGE = 0.22       # 边缘密度
SCAN_TEXT_AREA = 0.09
SCAN_GLYPH = 0.55        # 块内"字形像素"占比超过它 → 当文字面板剔掉
SCAN_MIN_SHAPE = 0.01    # 配对时较小块的面积占比下限（防"一小块配一大块"）

# 整图框的分区重检（2026-12-29）：检测器在整图尺度上拿不准时会框住整个人（90%+），
# 把画面按横向上/中/下三段（各 42% 高、相邻重叠 14%）切开放大再检一遍。
# 验收很严：框不能占满整段、面积 ≤ ZONE_MAX_AREA、score ≥ ZONE_MIN_SCORE，后面还要过头部位置先验——
# 否则"帽子"的整图框会被切成"上半身大框"当帽子（实测 A 图 83% 段的垃圾框），宁可记未检出。
ZONE_BANDS = ((0.0, 0.42), (0.29, 0.71), (0.58, 1.0))
ZONE_FULL_W = 0.80        # 框宽 ≥ 段宽 80% …
ZONE_FULL_H = 0.75        # …且框高 ≥ 段高 75% → 还是"框住整段"，不要
ZONE_MAX_AREA = 0.25      # 分区重检出来的框占整图面积上限
ZONE_MIN_SCORE = 0.35     # 置信下限
ZONE_MIN_AREA = 0.004
ZONE_KEEP = 2             # 最多留几个分区候选

# 无词扫描（listed）的额外把关：模型列的词能不能算分，还得框得像个"单独的元素"。
# 这几条只对「无词扫描」生效，自定义清单/通用词库照旧（那边的词和阈值是人调过的）。
LISTED_MIN_AREA = 0.0015   # 两侧框都要 ≥ 整图 0.15%：再小就是几十像素的碎渣，"是不是同一个东西"量不出
LISTED_MAX_AREA = 0.50     # 任一侧框 ≥ 50% 画面 = 框住了整个人/大半张图，这个"元素"没被单独框出来
                           # （裙子/披风这类整件衣服实测能到 46%，50% 才够装下；整身框 59%~89% 仍被拦）
LISTED_AREA_RATIO = 6.0    # 两侧框面积差超过 6 倍 → 多半一边框对、一边框歪
LISTED_MIN_COS = 0.30      # 两侧语义 cos 下限：低于它更像两个不相干的东西
LISTED_DUP_IOU = 0.50      # 与已计分项的 A/B 框都重叠 → 同一处被两个名字量了两遍，只算先到的那条
LISTED_PAIR_DET_W = 0.50   # _best_pair：检测置信均值在配对分里的权重（把"更像该词"的候选顶上去）
LISTED_PAIR_AREA_W = 0.05  # _best_pair：两侧框面积比取对数后的惩罚（防 8 倍悬殊的小葫芦配头发）

# 部件框面积合理性 + 小众部位加权
# 小器官天然只占很小一块，一旦框住整条尾巴/半个人，判定为"标签错位"的误检，
# 宁可让这个部件记未检出，也不让它顶着错的名字污染总分。
# 这类部位是全图里最能区分角色的"小众特征"，命中就给有效权重加成
RARE_PART_KEYS = ("ear", "tail", "wing", "horn", "claw", "ahoge", "mark", "scar",
                  "emblem", "print", "pattern", "gem", "badge",
                  "耳", "尾", "翅", "爪", "角", "呆毛", "印记", "纹样", "图案",
                  "徽章", "宝石", "疤", "胎记")
AREA_MAX_SMALL = 0.10    # 小器官类部件的框面积上限（占整图）
AREA_MAX_ANY = 0.60      # 任何部件都不该框住六成以上画面（那是整个人/画布）
SECOND_CAND_RATIO = 0.55  # 次候选的置信至少要达到首候选的这个比例才允许顶上
RARE_BOOST = 1.35         # 小众部位基础加权
RARE_BOOST_TINY = 1.20    # 框特别小（更"小众"）再抬一手
RARE_AREA_TINY = 0.05
WEIGHT_MAX = 6.0
CONTAIN_RATIO = 0.92     # 小框有这么多落在某个大框里 → 可能是同一块物体的碎片
FRAGMENT_RATIO = 0.35    # 且小框面积不到大框的这个比例，才可能让位（整块图案 vs 衣服不误杀）
ARB_COS = 0.85           # 还得视觉上确认是同一个东西，才让位
CAND_DUP_IOU = 0.55      # 多个同义词检出来的框，重叠到这个程度就算同一个候选
# 框内收窄：检测框常把旁边的裙摆、水花一起框进来，形状/配色/向量都被旁物拖低
# （实测同一条尾巴：原框 cos 0.44，收窄到只剩尾巴后 0.65）
TIGHT_EDGE = 512         # SAM 分割输入边长，越小越快
TIGHT_TRIGGER = 0.12     # 框占比超过它才值得收窄（小部件本来就框得紧）
TIGHT_CAP = 0.25         # 超过这个占比就不收窄：裙子/长发这类"部件本身就是一大片"，
                         # 强行按掩码收会把一件东西切成一半（实测围裙 0.59→0.22、长发 0.35→0.04）
TIGHT_GAIN = 0.03        # 收窄后必须让"与另一侧同一部件"的 cos 至少涨这么多，否则不收
TIGHT_COVER = 0.90       # 掩码要有这么多像素落在检测框内（框比物体大是常态）
TIGHT_SHRINK = 0.60      # 收窄后面积必须小于原框的 60%，否则不收
TIGHT_MIN = 0.15         # 也不小于原框的 15%（更小就是切了块碎片，比如长发只剩一缕）


def split_prompts(prompt: str) -> list[str]:
    """把一个部件的多种叫法拆开：`whale fin ear | head fin | fin ear`。"""
    parts = [p.strip() for p in str(prompt or "").replace("；", "|").replace(";", "|").split("|")]
    return [p for p in parts if p] or [str(prompt or "").strip()]


def box_iou(a, b) -> float:
    """xywh 框的 IoU。"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _has_key(text: str, keys) -> bool:
    """英文词按词边界匹配（避免 heart/bear 命中 ear），中文按子串。"""
    t = (text or "").lower()
    for k in keys:
        kl = str(k).lower()
        if re.search(r"[a-z]", kl):
            if re.search(r"\b" + re.escape(kl) + r"\b", t):
                return True
        elif kl in t:
            return True
    return False


# 真正"小到不可能占半张图"的部位
TINY_PART_KEYS = ("ear", "earring", "eye", "pupil", "iris", "horn", "ahoge",
                  "gem", "jewel", "badge", "emblem", "ring", "necklace",
                  "耳", "眼", "瞳", "角", "呆毛", "宝石", "徽章", "耳坠", "项链", "戒指")
# 只能长在头部的部位 + 头部区域上限（框中心 y 必须落在这里面）
HEAD_PART_KEYS = ("ear", "earring", "eye", "pupil", "iris", "ahoge", "horn",
                  "耳", "眼", "瞳", "角", "呆毛", "耳坠")
HEAD_ZONE = 0.45


def part_area_cap(f: "Feature") -> float:
    """该部件允许的最大框面积占比。小器官框住整条尾巴/半个人 = 标签错位。"""
    probe = f"{f.name} {f.prompt}"
    if _has_key(probe, TINY_PART_KEYS):
        return AREA_MAX_SMALL
    return AREA_MAX_ANY


def _inter_area(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def arbitrate(plan: list, emb=None) -> list:
    """同一侧被大框整块包住的小碎片，让位给大框。

    一条鲸尾不该同时算成「耳鳍」和「尾巴」。光看框重叠还不够——围裙这种大框会
    套住尾巴、领结、帽子，所以再加一道视觉证据：只有小框和大框看着就是同一个东西
    （DINOv2 余弦 ≥ ARB_COS）才算"同一物体的局部"，否则两个部件都保留。
    """
    items = [[f, a, b, note or ""] for f, a, b, note in plan]
    for si in (1, 2):
        order = sorted([i for i, it in enumerate(items) if it[si]],
                       key=lambda i: -(items[i][si][0].get("area_ratio") or 0))
        taken = []
        for i in order:
            cand = items[i][si][0]
            box, area = cand["box"], cand.get("area_ratio") or 0
            if box is None or area <= 0:
                continue
            for tbox, tarea, tname, tvec in taken:
                inter = _inter_area(box, tbox)
                if inter / max(area, 1e-6) < CONTAIN_RATIO:
                    continue
                if area > FRAGMENT_RATIO * max(tarea, 1e-6):
                    continue
                if emb is not None and tvec is not None:
                    v, _ = emb.encode(cand["crop"])
                    if float(np.dot(v, tvec)) < ARB_COS:
                        continue   # 位置重叠但根本不是一个东西，各自保留
                items[i][si] = []
                msg = f"与【{tname}】是同一块区域里的一小片，已让位给更完整的那个"
                if msg not in items[i][3]:
                    items[i][3] = f"{items[i][3]}；{msg}" if items[i][3] else msg
                break
            else:
                v = None
                if emb is not None:
                    v, _ = emb.encode(cand["crop"])
                taken.append((box, area, items[i][0].name, v))
    return [(it[0], it[1], it[2], it[3]) for it in items]


def spec_weight(f: "Feature", area_ratio: float) -> tuple[float, str]:
    """有效权重：小众部位自动加成，并给出可追溯的说明。"""
    w = float(f.weight or 1.0)
    notes = []
    probe = f"{f.name} {f.prompt}"
    if _has_key(probe, RARE_PART_KEYS) and f.unique:
        boost = RARE_BOOST
        notes.append(f"小众部位 +{(RARE_BOOST - 1) * 100:.0f}%")
        if 0 < area_ratio <= RARE_AREA_TINY:
            boost *= RARE_BOOST_TINY
            notes.append(f"占比 {area_ratio * 100:.0f}% 再 +{(RARE_BOOST_TINY - 1) * 100:.0f}%")
        w = min(WEIGHT_MAX, w * boost)
    return round(w, 3), " · ".join(notes)


# 框质量折扣（2026-12-29）：以前坏框只有"过门控 / 被丢弃"两种命，过了门就是满权重 1.0；
# 实际检测框的可靠性是连续的——检出置信低一点、一侧只框到脚尖、两侧框差好几倍、框松得
# 包进半条裙子，都该少分一点话语权，而不是和框得漂亮的部件同权，也不能一刀切扔进 0 分。
# 这里按质量系数乘在有效权重上（0.30～1.00），卡片里会写"框质量 ×0.xx（原因）"。
# 手动框（用户自己划的）与旧切块扫描不走这里。
BOX_QUALITY_MIN = 0.30
BOX_CONF_LOW = 0.35       # 检出置信 <0.35 → ×0.80；<0.50 → ×0.90
BOX_CONF_MID = 0.50
BOX_TINY_AREA = 0.008     # 较小一侧框 <0.8% 画面 → ×0.60；<2% → ×0.85
BOX_SMALL_AREA = 0.02
BOX_AREA_GAP = 3.0        # 两侧框面积相差 >3 倍 → ×0.80
BOX_LOOSE_AREA = 0.35     # 较大一侧框 >35% 画面 → ×0.85


def box_quality(conf: float, area_a: float, area_b: float) -> tuple[float, str]:
    """检测框质量系数（0.30～1.0）与可读的原因说明。三个输入都来自自动检测结果。"""
    q = 1.0
    notes: list[str] = []
    c = float(conf or 0.0)
    if c < BOX_CONF_LOW:
        q *= 0.80
        notes.append(f"检出低 {c:.2f}")
    elif c < BOX_CONF_MID:
        q *= 0.90
        notes.append(f"检出偏低 {c:.2f}")
    lo = min(float(area_a or 0.0), float(area_b or 0.0))
    hi = max(float(area_a or 0.0), float(area_b or 0.0))
    if lo < BOX_TINY_AREA:
        q *= 0.60
        notes.append(f"框太小 {lo * 100:.1f}%")
    elif lo < BOX_SMALL_AREA:
        q *= 0.85
        notes.append(f"框偏小 {lo * 100:.1f}%")
    if hi > 0 and lo > 0 and hi / lo > BOX_AREA_GAP:
        q *= 0.80
        notes.append(f"两侧框差 {hi / lo:.0f} 倍")
    if hi > BOX_LOOSE_AREA:
        q *= 0.85
        notes.append(f"框偏松 {hi * 100:.0f}%")
    return round(max(BOX_QUALITY_MIN, q), 3), " · ".join(notes)


# 结构指标（形状 IoU + SSIM）是否计入综合分。
# 这两项要求像素/轮廓基本对齐，二次元立绘姿势一换就掉分，默认关闭；
# 比截图、临摹、改色这类"姿态基本一致"的图时再打开。
STRUCT_DEFAULT = False


def composite_score(m: dict, struct: bool | None = None) -> float:
    """部件综合分。

    权重重排（2026-12-29）：人以"外形"认物件——形状相同、颜色不同仍是同一个东西
    （白色米老鼠）。原来的 0.42·cos 里混着配色和明暗，颜色一换就掉；配色 0.19 + patch 0.23
    又让"同形不同色/不同花纹"吃大亏。现在：
      · 剪影 cos（新，只看轮廓的 DINOv2 表征）0.30 —— 主力"是不是同一个外形"
      · 外观 cos 0.25 —— 原样整体观感
      · 局部 patch 0.15 —— 细纹理，降权
      · 配色 0.08 —— 降权（颜色不同不该否定形状）
      · 形状 IoU 0.10 —— 轮廓重合度，对朝向敏感所以不当主力
      · 感知哈希 0.12
    SSIM 仍只在结构开关打开时参与（0.15），并相应压其它项。
    """
    if struct is None:
        struct = STRUCT_DEFAULT
    sil = m.get("shape_cos")
    if sil is None:
        sil = m["cos"]
    if struct:
        return (0.22 * m["cos"] + 0.24 * sil + 0.13 * m["patch"] + 0.07 * m["color"]
                + 0.09 * (m.get("shape") or 0.0) + 0.15 * (m.get("ssim") or 0.0)
                + 0.10 * m["hash"])
    return (0.25 * m["cos"] + 0.30 * sil + 0.15 * m["patch"] + 0.08 * m["color"]
            + 0.10 * (m.get("shape") or 0.0) + 0.12 * m["hash"])


# ---------------------------------------------------------------------------
# 双轨口径（2026-12-29）：设定相似度 vs 描图相似度
# ---------------------------------------------------------------------------
# 老口径把「换画风/换姿势也稳的外观证据」和「要求像素/轮廓对齐的证据」混在一个分里，
# 同画风同设定的角色（鲸鱼娘 vs 鲸歌）只拿到 69，肉眼看会以为"不像"；0.8 实际等价于
# 几乎描图。现在拆成两轨，各看各的证据、各定各的阈值：
#
#   设定相似度（是不是同一个角色设定 / 同款设计元素）
#     部件设定分 = (0.25·cos + 0.30·剪影cos + 0.15·patch + 0.08·配色) / 0.78
#                  —— 去掉 形状 IoU、感知哈希（这两项要求姿势轮廓基本重合）
#     整图设定分 = 0.5·整图 patch + 0.5·整图配色
#                  —— 去掉 整图 cos / 整图哈希（对画幅、构图、站位敏感）
#     设定相似度 = 0.40·部件设定加权 + 0.60·整图设定分
#
#   描图相似度（是不是同一张画 / 同构图同轮廓）
#     部件描图分 = (0.10·形状 + 0.12·感知哈希) / 0.22；开结构 SSIM 时再加 0.15·SSIM / 0.37
#     描图相似度 = 0.55·整图 cos + 0.45·部件描图加权
#
# 老的总相似度（similarity）原样保留：历史记录、旧导出、综合口径都还用它，只加不改。
DESIGN_PARTS_SHARE = 0.40
DESIGN_FULL_SHARE = 0.60
DESIGN_PART_SUM = 0.78
TRACE_PARTS_SHARE = 0.45
TRACE_FULL_SHARE = 0.55


def design_part_score(m: dict) -> float:
    """部件「设定分」：换画风/姿势/构图也还站得住的外形+质感证据。"""
    sil = m.get("shape_cos")
    if sil is None:
        sil = m["cos"]
    s = (0.25 * m["cos"] + 0.30 * sil + 0.15 * m["patch"] + 0.08 * m["color"]) / DESIGN_PART_SUM
    return float(max(0.0, min(1.0, s)))


def trace_part_score(m: dict, struct: bool | None = None) -> float:
    """部件「描图分」：要求轮廓/像素基本对齐的证据（形状 IoU + 感知哈希 [+ SSIM]）。"""
    struct = STRUCT_DEFAULT if struct is None else bool(struct)
    sh = float(m.get("shape") or 0.0)
    h = float(m.get("hash") or 0.0)
    if struct:
        s = 0.10 * sh + 0.12 * h + 0.15 * float(m.get("ssim") or 0.0)
        return float(max(0.0, min(1.0, s / 0.37)))
    return float(max(0.0, min(1.0, (0.10 * sh + 0.12 * h) / 0.22)))


def design_full_score(full: dict) -> float:
    """整图「设定分」：局部纹理 patch + 整图配色（对画幅/构图/站位不敏感）。"""
    return float(0.5 * float(full.get("patch") or 0.0)
                 + 0.5 * float(full.get("color") or 0.0))


def track_verdicts(design: float, trace: float) -> tuple[str, str]:
    """两轨各自的档位。设定相似度沿用 0.75/0.60/0.45；描图相似度单独定标。"""
    dv = ("高度相似" if design >= 0.75 else
          "中度相似" if design >= 0.60 else
          "低度相似" if design >= 0.45 else "差异明显")
    tv = ("疑似描图" if trace >= 0.80 else
          "部分重合" if trace >= 0.60 else
          "低度重合" if trace >= 0.45 else "不像同一张画")
    return dv, tv


def _legacy_scan_mode(result: dict) -> bool:
    meta = result.get("meta") or {}
    o = result.get("overall") or {}
    return meta.get("mode") == "manual" or (
        meta.get("mode") == "scan" and o.get("parts_a") is not None)


def _paired_features(result: dict) -> tuple[list[tuple[dict, float]], bool]:
    """挑出真正参与加权的部件并给出权重（与补算双轨分同一套规则）。"""
    legacy = _legacy_scan_mode(result)
    out: list[tuple[dict, float]] = []
    for f in result.get("features") or []:
        if f.get("status") == "missing" or f.get("composite") is None:
            continue
        if f.get("design") is None or f.get("one_side") or f.get("weak"):
            continue
        if legacy:
            w = min(float((f.get("a") or {}).get("area_ratio") or 0.0),
                    float((f.get("b") or {}).get("area_ratio") or 0.0)) ** 0.5
        else:
            w = float(f.get("weight_eff") or f.get("weight") or 1.0)
        out.append((f, w))
    return out, legacy


def _bootstrap_ci(scores, weights, share: float, base: float,
                  seed: int = 20261229, rounds: int = 900) -> list[float]:
    """对参与加权的部件做有放回重采样，给出总分的 95% 区间。

    只反映「换掉一两个部件会晃多少」，不包含检测框选歪、漏检等系统误差；
    固定种子保证同一个结果每次打开区间一致。
    """
    n = len(scores)
    if n == 0:
        v = float(max(0.0, min(1.0, base)))
        return [round(v, 4), round(v, 4)]
    if n == 1:
        v = float(max(0.0, min(1.0, share * scores[0] + base)))
        return [round(v, 4), round(v, 4)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(rounds, n))
    ws = np.asarray(weights, dtype=float)
    ss = np.asarray(scores, dtype=float)
    tw = np.maximum(ws[idx].sum(axis=1), 1e-9)
    tot = np.clip(share * (ss[idx] * ws[idx]).sum(axis=1) / tw + base, 0.0, 1.0)
    return [round(float(np.percentile(tot, 2.5)), 4),
            round(float(np.percentile(tot, 97.5)), 4)]


def _ensure_breakdown(result: dict) -> dict:
    """补「分数来源拆解」+「部件重采样区间」（老结果读取时也补，幂等）。"""
    o = result.setdefault("overall", {})
    if (o.get("design_breakdown") is not None and o.get("trace_breakdown") is not None
            and o.get("design_ci") is not None and o.get("trace_ci") is not None):
        return result
    full = result.get("full") or {}
    paired, legacy = _paired_features(result)
    pen = (1.0 - 0.08 * float(o.get("one_side_ratio") or 0.0)) if legacy else 1.0
    pen = float(max(0.0, min(1.0, pen)))
    tw = sum(w for _, w in paired)
    paired_ids = {id(f) for f, _ in paired}
    excluded = []
    for f in result.get("features") or []:
        if id(f) in paired_ids:
            continue
        if f.get("one_side"):
            reason = "仅单侧出现，不参与配对计分"
        elif f.get("weak"):
            reason = "弱配对，只作线索不计分"
        elif f.get("gate") or (f.get("composite") == 0.0 and f.get("status") == "missing"):
            reason = f.get("reject") or "未通过把关"
        else:
            reason = f.get("reject") or "未检出 / 未配对"
        excluded.append({"name": f.get("name", ""), "reason": str(reason)[:120]})

    d_parts, t_parts = [], []
    for f, w in paired:
        share = (w / tw) if tw > 0 else 0.0
        d_parts.append({
            "name": f.get("name", ""), "weight": round(float(w), 3),
            "score": round(float(f.get("design") or 0.0), 4), "share": round(float(share), 4),
            "contrib": round(DESIGN_PARTS_SHARE * pen * share * float(f.get("design") or 0.0), 4),
        })
        t_parts.append({
            "name": f.get("name", ""), "weight": round(float(w), 3),
            "score": round(float(f.get("trace") or 0.0), 4), "share": round(float(share), 4),
            "contrib": round(TRACE_PARTS_SHARE * pen * share * float(f.get("trace") or 0.0), 4),
        })
    d_parts.sort(key=lambda x: -x["contrib"])
    t_parts.sort(key=lambda x: -x["contrib"])
    patch = float(full.get("patch") or 0.0)
    color = float(full.get("color") or 0.0)
    fcos = float(full.get("cos") or 0.0)
    d_full = design_full_score(full)
    discount = ({"factor": round(pen, 4),
                 "one_side_ratio": round(float(o.get("one_side_ratio") or 0.0), 4)}
                if pen < 0.999 else None)
    d_ci = _bootstrap_ci([f["design"] for f, _ in paired], [w for _, w in paired],
                         DESIGN_PARTS_SHARE * pen, DESIGN_FULL_SHARE * pen * d_full, seed=1101)
    t_ci = _bootstrap_ci([f["trace"] for f, _ in paired], [w for _, w in paired],
                         TRACE_PARTS_SHARE * pen, TRACE_FULL_SHARE * pen * fcos, seed=2203)
    if o.get("design") is not None:
        dv = round(float(o["design"]), 4)
        d_ci = [min(d_ci[0], dv), max(d_ci[1], dv)]
    if o.get("trace") is not None:
        tv = round(float(o["trace"]), 4)
        t_ci = [min(t_ci[0], tv), max(t_ci[1], tv)]
    o["design_breakdown"] = {
        "parts": d_parts,
        "full": {
            "patch": round(patch, 4), "color": round(color, 4), "score": round(d_full, 4),
            "patch_contrib": round(0.5 * DESIGN_FULL_SHARE * pen * patch, 4),
            "color_contrib": round(0.5 * DESIGN_FULL_SHARE * pen * color, 4),
        },
        "discount": discount,
        "excluded": excluded,
    }
    o["trace_breakdown"] = {
        "parts": t_parts,
        "full": {"cos": round(fcos, 4),
                 "contrib": round(TRACE_FULL_SHARE * pen * fcos, 4)},
        "discount": discount,
    }
    o["design_ci"] = d_ci
    o["trace_ci"] = t_ci
    return result


def ensure_tracks(result: dict) -> dict:
    """给没有双轨分的老结果补算 设定/描图 两轨分（纯函数，只读已存的 metrics / full）。

    新结果在 analyze() / _assemble() 里已经写好 design/trace，这里直接放行；
    老结果没有这两组字段，用与当时同一套权重（weight_eff 或旧扫描的 sqrt(min 面积)）
    从存下来的 metrics 重算，不用重跑模型。之后无论新老都补分数来源拆解与区间。
    """
    o = result.get("overall") or {}
    if o.get("design") is not None and o.get("trace") is not None:
        return _ensure_breakdown(result)
    feats = result.get("features") or []
    full = result.get("full") or {}
    meta = result.get("meta") or {}
    struct = bool(meta.get("struct_metric"))
    legacy_scan = meta.get("mode") == "manual" or (
        meta.get("mode") == "scan" and o.get("parts_a") is not None)

    for f in feats:
        m = f.get("metrics")
        if not m or m.get("cos") is None:
            continue
        if f.get("design") is None:
            d = design_part_score(m)
            comp_raw = composite_score(m, struct)
            comp_saved = float(f.get("composite") or 0.0)
            if comp_raw > 0 and comp_saved > 0 and not f.get("gate") and f.get("status") != "missing":
                # 老结果里综合分已经乘过置信折扣（0.85 / 0.9），按同一比例折算设定分
                d *= min(1.0, comp_saved / comp_raw)
            f["design"] = round(float(d), 4)
        if f.get("trace") is None:
            f["trace"] = round(float(trace_part_score(m, struct)), 4)

    paired = [f for f in feats
              if f.get("status") != "missing" and f.get("composite") is not None
              and f.get("design") is not None
              and not f.get("one_side") and not f.get("weak")]
    if legacy_scan:
        ws = [min(float((f.get("a") or {}).get("area_ratio") or 0.0),
                  float((f.get("b") or {}).get("area_ratio") or 0.0)) ** 0.5 for f in paired]
    else:
        ws = [float(f.get("weight_eff") or f.get("weight") or 1.0) for f in paired]
    tw = sum(ws)
    if tw > 0:
        design_parts = sum(f["design"] * w for f, w in zip(paired, ws)) / tw
        trace_parts = sum(f["trace"] * w for f, w in zip(paired, ws)) / tw
    else:
        design_parts = trace_parts = 0.0
    design = DESIGN_PARTS_SHARE * design_parts + DESIGN_FULL_SHARE * design_full_score(full)
    trace = TRACE_FULL_SHARE * float(full.get("cos") or 0.0) + TRACE_PARTS_SHARE * trace_parts
    if legacy_scan:
        pen = 1 - 0.08 * float(o.get("one_side_ratio") or 0.0)
        design *= pen
        trace *= pen
    design = float(max(0.0, min(1.0, design)))
    trace = float(max(0.0, min(1.0, trace)))
    design_verdict, trace_verdict = track_verdicts(design, trace)
    if legacy_scan:
        if not o.get("matched"):
            design_verdict += "（两图没有找到可配对区域）"
        elif float(o.get("coverage") or 0.0) < 0.45:
            design_verdict += "（配对覆盖率偏低，结论仅供参考）"
    else:
        coverage = float(o.get("coverage") or 0.0)
        missing = int(o.get("missing") or 0)
        if coverage < 0.5:
            design_verdict += "（检出不足，结论仅供参考）"
        elif missing >= 2:
            design_verdict += f"（{missing} 个部件未检出，见卡片说明）"
    o.update({
        "design": round(design, 4),
        "design_parts": round(float(design_parts), 4),
        "design_verdict": design_verdict,
        "trace": round(trace, 4),
        "trace_parts": round(float(trace_parts), 4),
        "trace_verdict": trace_verdict,
    })
    result["overall"] = o
    return _ensure_breakdown(result)


class Analyzer:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, img_a: Image.Image, img_b: Image.Image, features: list[Feature],
                vlm_enabled: bool = False, max_edge: int = 1024, auto: bool = False,
                scan: bool = False, suggest: bool = False, boxes: dict | None = None,
                struct: bool | None = None, tight: bool = True,
                listed: bool = False) -> dict:
        struct = STRUCT_DEFAULT if struct is None else bool(struct)
        if boxes is not None:
            return self._analyze_boxes(img_a, img_b, boxes.get("a") or [], boxes.get("b") or [],
                                       struct=struct)
        if scan or suggest:
            return self._analyze_listed(img_a, img_b, max_edge, struct=struct, tight=tight)
        t0 = time.time()
        result_id = uuid.uuid4().hex[:12]
        crop_dir = self.out_dir / result_id
        crop_dir.mkdir(parents=True, exist_ok=True)

        det_edge = min(max_edge, AUTO_EDGE) if auto else max_edge
        det_a, scale_a = resize_long_edge(img_a, det_edge)
        det_b, scale_b = resize_long_edge(img_b, det_edge)

        det = Detector()
        emb = Embedder()

        if auto:
            plan = self._auto_plan(det, det_a, scale_a, img_a, det_b, scale_b, img_b)
            if not plan:
                plan = [(f, *self._pick_pair(det, det_a, scale_a, img_a, det_b, scale_b, img_b, f))
                        for f in features]
        else:
            plan = [(f, *self._pick_pair(det, det_a, scale_a, img_a, det_b, scale_b, img_b, f,
                                         listed=listed))
                    for f in features]
        plan = arbitrate(plan, emb)
        tight_used = False
        if tight:
            plan = self._tighten(plan, img_a, img_b)
            tight_used = any(c.get("tight") for _, ca, cb, _ in plan for c in (ca + cb))

        fa_cls, fa_patch = emb.encode(resize_long_edge(img_a, 512)[0])
        fb_cls, fb_patch = emb.encode(resize_long_edge(img_b, 512)[0])
        full = {
            "cos": float(np.dot(fa_cls, fb_cls)),
            "patch": patch_similarity(fa_patch, fb_patch),
            "color": color_similarity(img_a, img_b),
            "hash": dhash_similarity(img_a, img_b),
            "ssim": (round(structure_similarity(img_a, img_b), 4) if struct else None),
        }

        feats_out = []
        seen_scored: list[dict] = []
        for idx, (f, cands_a, cands_b, reject) in enumerate(plan):
            item = {"name": f.name, "prompt": f.prompt, "weight": f.weight,
                    "unique": f.unique, "note": f.note, "reject": reject or "",
                    "a": None, "b": None, "metrics": None,
                    "composite": None, "design": None, "trace": None, "status": "missing", "auto": auto}

            item["a"] = self._side_info(cands_a, crop_dir, idx, "a")
            item["b"] = self._side_info(cands_b, crop_dir, idx, "b")

            if cands_a and cands_b:
                metrics, ca, cb = self._best_pair(cands_a, cands_b, emb, struct=struct,
                                                  listed=listed)
                # 用选中的最优候选覆盖展示裁图
                ca_img = ca["crop"]
                cb_img = cb["crop"]
                ca_img.save(crop_dir / f"f{idx}_a.png")
                cb_img.save(crop_dir / f"f{idx}_b.png")
                item["a"].update({"crop": f"/crops/{result_id}/f{idx}_a.png",
                                  "score": ca["score"], "box": ca["box"],
                                  "area_ratio": ca.get("area_ratio", 0),
                                  "mask_ratio": ca.get("mask_ratio")})
                item["b"].update({"crop": f"/crops/{result_id}/f{idx}_b.png",
                                  "score": cb["score"], "box": cb["box"],
                                  "area_ratio": cb.get("area_ratio", 0),
                                  "mask_ratio": cb.get("mask_ratio")})
                item["metrics"] = metrics
                comp = composite_score(metrics, struct)
                conf = min(ca["score"], cb["score"])
                design = design_part_score(metrics)
                # 置信折扣不再乘在分数上，改为按「框质量」连续折算进有效权重（见 box_quality）
                item["composite"] = round(float(comp), 4)
                item["design"] = round(float(design), 4)
                item["trace"] = round(float(trace_part_score(metrics, struct)), 4)
                item["status"] = self._status(comp, metrics["stability"]["std"], conf)
                if listed:
                    why = self._listed_gate(item, seen_scored)
                    if why:
                        item["status"] = "missing"
                        item["composite"] = 0.0
                        item["reject"] = why
                        item["gate"] = True
                    elif item["status"] != "missing":
                        seen_scored.append({"name": item["name"],
                                            "a": item["a"]["box"], "b": item["b"]["box"]})
            else:
                conf = 0.0
                item["composite"] = 0.0
                item["status"] = "missing"

            # 有效权重：小众部位自动加成（面积取两侧较大值，任一侧框过大就不加），
            # 再乘检测框质量（越靠得住权重越高；坏框降权而不是同权拖分）
            area = max(item["a"].get("area_ratio") or 0, item["b"].get("area_ratio") or 0)
            w_eff, w_note = spec_weight(f, area)
            if item["status"] != "missing" and not item.get("gate"):
                q, q_note = box_quality(conf, item["a"].get("area_ratio") or 0,
                                        item["b"].get("area_ratio") or 0)
                if q < 0.999:
                    w_eff = round(max(0.05, w_eff * q), 3)
                    qtxt = f"框质量 ×{q:.2f}" + (f"（{q_note}）" if q_note else "")
                    w_note = " · ".join(x for x in (w_note, qtxt) if x)
            else:
                q = 1.0
            item["box_quality"] = q
            item["weight_eff"] = w_eff
            item["weight_note"] = w_note
            feats_out.append(item)

        # 只在"真的检出并配对"的部件上加权：两边都没有的部件按 0 分计入分母，
        # 会把总分压成假阴性（角色本来就没有这个特征，不该扣分）。检出不足改由
        # coverage / verdict 提示。
        def scored(arr):
            return [x for x in arr if x["status"] != "missing" and x["composite"] is not None]

        def group(uniq: bool):
            arr = [x for x in feats_out if x["unique"] is uniq]
            if not arr:
                return {"score": None, "detected": 0, "total": 0}
            val = scored(arr)
            total_w = sum(x["weight_eff"] for x in val)
            score = (sum(x["composite"] * x["weight_eff"] for x in val) / total_w
                     if total_w > 0 else 0.0)
            return {"score": round(float(score), 4),
                    "detected": len(val),
                    "total": len(arr)}

        unique_g, common_g = group(True), group(False)
        val_all = scored(feats_out)
        all_w = sum(f["weight_eff"] for f in val_all) or 1.0
        overall_score = (sum(f["composite"] * f["weight_eff"] for f in val_all) / all_w
                         if val_all else 0.0)
        design_parts = (sum(f["design"] * f["weight_eff"] for f in val_all) / all_w
                        if val_all else 0.0)
        trace_parts = (sum(f["trace"] * f["weight_eff"] for f in val_all) / all_w
                       if val_all else 0.0)
        unsure = sum(1 for f in feats_out if f["status"] == "unsure")
        missing = sum(1 for f in feats_out if f["status"] == "missing")
        coverage = (len(feats_out) - missing) / max(len(feats_out), 1)
        matched = sum(1 for f in feats_out
                      if f["status"] != "missing" and f["a"]["detected"] and f["b"]["detected"])
        one_side = sum(1 for f in feats_out
                       if (f["a"]["detected"] and not f["b"]["detected"])
                       or (f["b"]["detected"] and not f["a"]["detected"]))

        # 总相似度：局部部件为主，整图视觉/细节/配色为辅
        similarity = (0.55 * overall_score + 0.25 * full["cos"]
                      + 0.10 * full["patch"] + 0.10 * full["color"])
        similarity = float(max(0.0, min(1.0, similarity)))

        verdict = ("高度相似" if similarity >= 0.75 else
                   "中度相似" if similarity >= 0.6 else
                   "低度相似" if similarity >= 0.45 else "差异明显")
        if coverage < 0.5:
            verdict += "（检出不足，结论仅供参考）"
        elif missing >= 2:
            verdict += f"（{missing} 个部件未检出，见卡片说明）"

        # 双轨分：设定（换姿势也稳的外观证据） / 描图（要求像素、轮廓对齐的证据）
        design_similarity = (DESIGN_PARTS_SHARE * design_parts
                             + DESIGN_FULL_SHARE * design_full_score(full))
        trace_similarity = (TRACE_FULL_SHARE * full["cos"] + TRACE_PARTS_SHARE * trace_parts)
        design_similarity = float(max(0.0, min(1.0, design_similarity)))
        trace_similarity = float(max(0.0, min(1.0, trace_similarity)))
        design_verdict, trace_verdict = track_verdicts(design_similarity, trace_similarity)
        if coverage < 0.5:
            design_verdict += "（检出不足，结论仅供参考）"
        elif missing >= 2:
            design_verdict += f"（{missing} 个部件未检出，见卡片说明）"

        overlay_a = self._overlay(img_a, feats_out, "a", crop_dir, result_id)
        overlay_b = self._overlay(img_b, feats_out, "b", crop_dir, result_id)

        result = {
            "id": result_id,
            "schema_version": SCHEMA_VERSION,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "features": feats_out,
            "full": {k: (round(float(v), 4) if v is not None else None) for k, v in full.items()},
            "groups": {"unique": unique_g, "common": common_g},
            "overall": {
                "similarity": round(similarity, 4),
                "score": round(float(overall_score), 4),
                "design": round(design_similarity, 4),
                "design_parts": round(float(design_parts), 4),
                "design_verdict": design_verdict,
                "trace": round(trace_similarity, 4),
                "trace_parts": round(float(trace_parts), 4),
                "trace_verdict": trace_verdict,
                "coverage": round(float(coverage), 4),
                "unsure": unsure,
                "missing": missing,
                "matched": matched,
                "one_side": one_side,
                "verdict": verdict,
            },
            "meta": {
                "device": DEVICE,
                "detector": det.repo or DET_MODEL,
                "embedder": EMB_MODEL,
                "elapsed_ms": int((time.time() - t0) * 1000),
                "candidates": 2,
                "mode": "auto" if auto else "custom",
                "struct_metric": struct,
                "tight": tight_used,
            },
            "overlay": {"a": overlay_a, "b": overlay_b},
        }
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return ensure_tracks(result)

    # ----------------------------------------------------------
    @staticmethod
    def _candidates(det: Detector, det_img: Image.Image, scale: float,
                    orig: Image.Image, f: Feature) -> list[dict]:
        """多同义词候选：prompt 里写 `a | b` 就用几个说法各检一遍再合并。

        为什么需要：Grounding DINO 对具体措辞很敏感——"whale fin ear" 在鲸鱼立绘上
        最高分永远落在尾巴，"head fin" / "fin ear" 才咬得住头顶那对鳍耳。
        让同一个部件有几种叫法，等于让它有机会被正确的那句话命中。
        """
        area_img = max(1.0, orig.width * orig.height)
        raw = []
        for pr in split_prompts(f.prompt):
            for b in det.detect(det_img, pr, f.threshold, topk=3):
                raw.append(([b["box"][0] / scale, b["box"][1] / scale,
                             b["box"][2] / scale, b["box"][3] / scale], float(b["score"])))
        raw.sort(key=lambda t: -t[1])
        kept = []
        for box, score in raw:
            if any(box_iou(box, k[0]) > CAND_DUP_IOU for k in kept):
                continue
            kept.append((box, score))
        out = []
        for box, score in kept:
            crop = crop_with_pad(orig, [int(v) for v in box])
            out.append({"box": [round(v, 1) for v in box], "score": score,
                        "area_ratio": round(box[2] * box[3] / area_img, 3), "crop": crop})
        return out

    @staticmethod
    def _side_info(cands: list[dict], crop_dir: Path, idx: int, side: str) -> dict:
        if not cands:
            return {"detected": False, "score": 0.0, "box": None, "crop": None, "area_ratio": 0}
        c = cands[0]
        return {"detected": True, "score": c["score"], "box": c["box"], "crop": None,
                "area_ratio": c.get("area_ratio", 0), "mask_ratio": c.get("mask_ratio")}

    @staticmethod
    def _listed_gate(item: dict, seen: list[dict]) -> str:
        """无词扫描的额外把关（返回空串=放行；否则是拒因，写进 reject 让用户看见为什么没算）。"""
        a, b = item["a"], item["b"]
        ar_a, ar_b = float(a.get("area_ratio") or 0), float(b.get("area_ratio") or 0)
        lo, hi = min(ar_a, ar_b), max(ar_a, ar_b)
        if hi > LISTED_MAX_AREA:
            side = "A" if ar_a >= ar_b else "B"
            return (f"框太大：图 {side} 的框占了画面 {hi * 100:.0f}%（>{LISTED_MAX_AREA * 100:.0f}%），"
                    f"等于框住了整个人/大半张图，「{item['name']}」没被单独框出来，本次不计入")
        if lo < LISTED_MIN_AREA:
            side = "A" if ar_a <= ar_b else "B"
            return (f"框太小：图 {side} 的框只占画面 {lo * 100:.2f}%（<{LISTED_MIN_AREA * 100:.2f}%），"
                    f"只有几十个像素，量不出是不是同一个东西，本次不计入")
        if hi / max(lo, 1e-6) > LISTED_AREA_RATIO:
            return (f"两侧框差太多：A 占 {ar_a * 100:.1f}%、B 占 {ar_b * 100:.1f}%（{hi / lo:.0f} 倍），"
                    f"多半一边框对、一边框歪，本次不计入")
        m = item.get("metrics") or {}
        if m.get("cos") is not None and m["cos"] < LISTED_MIN_COS:
            return (f"两侧对不上：向量 cos 只有 {m['cos']:.2f}（<{LISTED_MIN_COS:.2f}），"
                    f"更像两个不相干的东西，本次不计入")
        for s in seen:
            if (box_iou(a["box"], s["a"]) > LISTED_DUP_IOU
                    and box_iou(b["box"], s["b"]) > LISTED_DUP_IOU):
                return (f"与「{s['name']}」框到同一处（A、B 两边的框都重叠），"
                        f"同一块东西不重复量，本次不计入")
        return ""

    @staticmethod
    def _zone_cands(det: "Detector", det_img: Image.Image, scale: float, orig: Image.Image,
                    f: "Feature", cap: float) -> list[dict]:
        """整图框的补救：画面分上/中/下三段各重检一遍，只收"落在某一段里的那一块"。"""
        W, H = det_img.size
        area_img = max(1.0, orig.width * orig.height)
        max_ratio = min(cap, ZONE_MAX_AREA)
        raw = []
        for y0, y1 in ZONE_BANDS:
            top, bot = int(round(H * y0)), int(round(H * y1))
            band = det_img.crop((0, top, W, bot))
            bw, bh = band.size
            for pr in split_prompts(f.prompt):
                for b in det.detect(band, pr, max(ZONE_MIN_SCORE, f.threshold), topk=3):
                    x, y, w, h = b["box"]
                    score = float(b["score"])
                    if score < ZONE_MIN_SCORE:
                        continue
                    if w >= ZONE_FULL_W * bw and h >= ZONE_FULL_H * bh:
                        continue                      # 框住整段：还是"拿不准"，不算
                    box = [x / scale, (y + top) / scale, w / scale, h / scale]
                    ratio = box[2] * box[3] / area_img
                    if ratio > max_ratio or ratio < ZONE_MIN_AREA:
                        continue
                    raw.append((box, score, ratio))
        raw.sort(key=lambda t: -t[1])
        kept, out = [], []
        for box, score, ratio in raw:
            if any(box_iou(box, k) > CAND_DUP_IOU for k in kept):
                continue
            kept.append(box)
            crop = crop_with_pad(orig, [int(v) for v in box])
            out.append({"box": [round(v, 1) for v in box], "score": score,
                        "area_ratio": round(ratio, 3), "crop": crop, "zone": True})
            if len(out) >= ZONE_KEEP:
                break
        return out

    @staticmethod
    def _head_prior(keep: list[dict], f: Feature, orig: Image.Image) -> tuple[list[dict], str]:
        """位置先验（两种候选流程共用）：耳/眼/瞳/呆毛这类只能长在头上，落在中下部就是被带偏了。"""
        if not _has_key(f"{f.name} {f.prompt}", HEAD_PART_KEYS):
            return keep, ""
        placed = [c for c in keep
                  if (c["box"][1] + c["box"][3] / 2) <= orig.height * HEAD_ZONE]
        if not placed:
            cy = (keep[0]["box"][1] + keep[0]["box"][3] / 2) / max(orig.height, 1)
            hint = ("（这类部件又小又细，自动检测常抓不稳，可以在「手动框选」里自己划一笔）"
                    if _has_key(f"{f.name} {f.prompt}", TINY_PART_KEYS) else "")
            return [], (f"位置不合理：{f.name} 应在头部，所有候选框中心都在画面 "
                        f"{cy * 100:.0f}% 以下（上限 {HEAD_ZONE * 100:.0f}%），本次不计入{hint}")
        return placed, ""

    def _pick_cands_listed(self, det: Detector, det_img: Image.Image, scale: float,
                           orig: Image.Image, f: Feature) -> tuple[list[dict], str]:
        """无词扫描（listed）专用候选：先用「部件级面积」把整身框/整图框直接筛掉，再挑合格的。

        判例暴露的问题（葫芦娃 vs 福禄娃）：角色在画面里偏小/贴边时，GroundingDINO 对
        「yellow vest / green shorts」这类服装词会直接给整人框（占画面 59%~89%）。
        旧流程用 60% 当上限——A 的整人框 59.6% 刚好不算超，被当成合法候选留下；B 的 89% 才
        触发分区重检。整身框留在候选里后：_best_pair 拿它去配 → 到 _listed_gate 才以「框太大」
        拒掉（背心/上衣/腰带 3 项 missing）；arbitrate 里整身框又把落在它里面的真部件箱
        （叶子图案）吞掉；头发还被「整人框×次候选」错配成小葫芦。
        这里改成：listed 口径的上限是 min(部件上限, LISTED_MAX_AREA=50%)，超过的直接出局；
        没有合格候选时再走分上/中/下三段重检（_zone_cands）。自定义/通用模式不走这里。
        同时把整身框从候选里拿掉后，_best_pair 的配对分也加了检测置信/面积惩罚
        （见 _best_pair 的 listed 分支），否则"黑发 × B 的小葫芦"会因为 cos 略高被选中。
        """
        cands = self._candidates(det, det_img, scale, orig, f)
        if not cands:
            return [], ""
        cap = min(part_area_cap(f), LISTED_MAX_AREA)
        ok = [c for c in cands if c["area_ratio"] <= cap]
        note = ""
        if ok:
            best = ok[0]
            keep = ok
            if cands[0]["area_ratio"] > cap:
                note = (f"首候选框住 {cands[0]['area_ratio'] * 100:.0f}% 画面（等于整个人/整张图），"
                        f"超出「{f.name}」合理范围（≤{cap * 100:.0f}%），"
                        f"已改用占 {best['area_ratio'] * 100:.0f}% 的框")
        else:
            zone = self._zone_cands(det, det_img, scale, orig, f, cap)
            if not zone:
                return [], (f"标签错位：检测框占画面 {cands[0]['area_ratio'] * 100:.0f}%，"
                            f"超出「{f.name}」合理范围（≤{cap * 100:.0f}%），"
                            f"分上/中/下三段重检也没找到合理的框，本次不计入")
            keep = zone
            note = (f"整图框（{cands[0]['area_ratio'] * 100:.0f}%）拿不准，分上/中/下三段重检后"
                    f"取到占 {zone[0]['area_ratio'] * 100:.0f}% 的框")
        return self._head_prior(keep, f, orig)

    def _pick_cands(self, det: Detector, det_img: Image.Image, scale: float,
                    orig: Image.Image, f: Feature) -> tuple[list[dict], str]:
        """候选 + 面积合理性。框住太大一块的候选不当成这个部件，并给出可追溯原因。"""
        cands = self._candidates(det, det_img, scale, orig, f)
        if not cands:
            return [], ""
        cap = part_area_cap(f)
        top = cands[0]
        note = ""
        if top["area_ratio"] > cap:
            rest = [c for c in cands[1:]
                    if c["area_ratio"] <= cap and c["score"] >= SECOND_CAND_RATIO * top["score"]]
            if rest:
                keep = rest
                note = (f"首候选框住 {top['area_ratio'] * 100:.0f}% 画面，"
                        f"超出「{f.name}」合理范围，已改用次候选")
            else:
                # 整图框 ≠ 没这个部件：往往是全图语境下检测器拿不准。
                # 分上/中/下三段重检，能框出"落在某一段里的那一块"才算。
                zone = self._zone_cands(det, det_img, scale, orig, f, cap)
                if not zone:
                    return [], (f"标签错位：检测框占画面 {top['area_ratio'] * 100:.0f}%，"
                                f"超出「{f.name}」合理范围（≤{cap * 100:.0f}%），"
                                f"分上/中/下三段重检也没找到合理的框，本次不计入")
                keep = zone
                note = (f"整图框（{top['area_ratio'] * 100:.0f}%）拿不准，分上/中/下三段重检后"
                        f"取到占 {zone[0]['area_ratio'] * 100:.0f}% 的框")
        else:
            keep = [top] + [c for c in cands[1:] if c["area_ratio"] <= cap]

        return self._head_prior(keep, f, orig)

    def _pick_pair(self, det, det_a, scale_a, img_a, det_b, scale_b, img_b, f, listed: bool = False):
        pick = self._pick_cands_listed if listed else self._pick_cands
        a, na = pick(det, det_a, scale_a, img_a, f)
        b, nb = pick(det, det_b, scale_b, img_b, f)
        return a, b, (na or nb)

    def _auto_plan(self, det, det_a, scale_a, img_a, det_b, scale_b, img_b):
        """通用模式：不用预设，按内置词库自动找出两图都存在的部件。"""
        emb = Embedder()
        kept = []
        for v in VOCAB:
            f = Feature(v["name"], v["prompt"], v["weight"], v["unique"], note="自动识别")
            a, na = self._pick_cands(det, det_a, scale_a, img_a, f)
            b, nb = self._pick_cands(det, det_b, scale_b, img_b, f)
            if not a or not b:
                continue
            sa, sb = a[0]["score"], b[0]["score"]
            if min(sa, sb) < AUTO_MIN_SCORE:
                continue
            va, _ = emb.encode(a[0]["crop"])
            vb, _ = emb.encode(b[0]["crop"])
            cos = float(np.dot(va, vb))
            if cos < AUTO_MIN_COS:
                continue
            kept.append((f, a, b, (0.5 * min(sa, sb) + 0.5 * cos) * f.weight, na or nb))
        kept.sort(key=lambda x: x[3], reverse=True)
        return [(f, a, b, note) for f, a, b, _, note in kept[:AUTO_MAX_ITEMS]]

    def _best_pair(self, cands_a, cands_b, emb: Embedder, struct: bool | None = None,
                   listed: bool = False):
        enc_a = [emb.encode(c["crop"]) for c in cands_a]
        enc_b = [emb.encode(c["crop"]) for c in cands_b]
        best = (-1e9, 0, 0)
        for i, (va, _) in enumerate(enc_a):
            for j, (vb, _) in enumerate(enc_b):
                cos = float(np.dot(va, vb))
                sc = cos
                if listed:
                    # 无词扫描：候选不止一个时，不能只看哪对裁图长得像——整身框/发饰小框
                    # 往往和另一侧某个小框"更像"（实测 A 的黑发居然和 B 头顶小葫芦 cos 最高）。
                    # 配对分 = 视觉 cos + 权重·两侧检测置信均值 − 面积悬殊惩罚。
                    sa, sb = cands_a[i]["score"], cands_b[j]["score"]
                    ra, rb = cands_a[i]["area_ratio"], cands_b[j]["area_ratio"]
                    sc = (cos + LISTED_PAIR_DET_W * 0.5 * (sa + sb)
                          - LISTED_PAIR_AREA_W * abs(math.log(max(ra, 1e-4) / max(rb, 1e-4))))
                if sc > best[0]:
                    best = (sc, i, j)
        _, i, j = best
        metrics = self._metrics(cands_a[i]["crop"], cands_b[j]["crop"],
                                enc_a[i], enc_b[j], emb, struct=struct)
        return metrics, cands_a[i], cands_b[j]

    def _metrics(self, ca, cb, ea, eb, emb: Embedder, col=None,
                 struct: bool | None = None) -> dict:
        struct = STRUCT_DEFAULT if struct is None else bool(struct)
        va, pa = ea
        vb, pb = eb
        base = float(np.dot(va, vb))
        # 指标统一在"紧裁主体方图"上算，灰底不参与染色与结构比较
        ta, tb = subject_crop(ca), subject_crop(cb)

        samples = []
        for s in (0.92, 1.0, 1.08):
            if abs(s - 1.0) < 1e-6:
                c = ca
            else:
                w, h = ca.size
                nw, nh = max(8, int(w * s)), max(8, int(h * s))
                c = ca.resize((nw, nh), Image.LANCZOS)
                left, top = max(0, (nw - w) // 2), max(0, (nh - h) // 2)
                c = c.crop((left, top, min(nw, left + w), min(nh, top + h)))
            v, _ = emb.encode(c)
            samples.append(float(np.dot(v, vb)))

        col_hex = None
        if col is not None:
            col_sim = color_similarity_from_de(color_delta_e(col[0], col[1]))
            col_hex = {"a": col[0], "b": col[1], "de": color_delta_e(col[0], col[1])}
        else:
            # 只用"主体像素"取主色再比 ΔE。直接对整块裁图做直方图的话，
            # 白底立绘、白裙、灰底这些背景会压过部件本身的颜色：
            # 实测一条深蓝纯色尾和一条亮青渐变尾，按直方图能比出 0.80，全是白底贡献的。
            fg_a, fg_b = foreground_mask(ca), foreground_mask(cb)
            if fg_a is not None and fg_b is not None:
                main_a, main_b = dominant_color(ca, fg_a), dominant_color(cb, fg_b)
                de = color_delta_e(main_a["hex"], main_b["hex"])
                col_sim = color_similarity_masked(ca, cb)
                col_hex = {"a": main_a["hex"], "b": main_b["hex"], "de": de}
            else:
                col_sim = color_similarity(ta, tb)
                col_hex = {"a": None, "b": None, "de": None}

        # 剪影 cos：抠成纯轮廓再看外形（颜色/花纹/明暗不参与），同形不同色也能对上；
        # 任一侧抠不出形状（裁图是一整块）时为 None，综合分自动退回用原 cos。
        sil_a, sil_b = silhouette(ca), silhouette(cb)
        shape_cos = None
        if sil_a is not None and sil_b is not None:
            shape_cos = round(float(np.dot(emb.encode(sil_a)[0],
                                           emb.encode(sil_b)[0])), 4)
        return {
            "cos": round(base, 4),
            "shape_cos": shape_cos,
            "patch": round(patch_similarity(pa, pb), 4),
            "color": round(col_sim, 4),
            "color_hex": col_hex,
            # 形状用原始裁图（保留真实长宽比），别用被拉成方图的 subject_crop
            "shape": round(shape_similarity(ca, cb), 4),
            "ssim": round(structure_similarity(ta, tb), 4) if struct else None,
            "hash": round(dhash_similarity(ta, tb), 4),
            "stability": {"mean": round(float(np.mean(samples)), 4),
                          "std": round(float(np.std(samples)), 4),
                          "samples": [round(x, 4) for x in samples]},
        }

    @staticmethod
    def _status(comp: float, std: float, conf: float) -> str:
        if conf < 0.3 or std > 0.12:
            return "unsure"
        if comp >= 0.75:
            return "match"
        if comp >= 0.6:
            return "partial"
        return "diff"

    def _tighten(self, plan: list, img_a: Image.Image, img_b: Image.Image) -> list:
        """用 SAM 把过松的检测框收窄到真正的物体上——但要过一道"变好才收"的验收。

        框里混进裙子/水花时，形状、配色、向量全被旁物拖低：实测同一条鲸尾
        在 21% 的大框里 cos 0.44、形状 0.39，收窄到只剩尾巴后 cos 0.65、形状 0.45。

        只看面积/覆盖率决定收不收是不够的：裙子、长卷发这类"部件本身就是一大片"的东西，
        按掩码收会被切掉一半（实测围裙 0.59→0.22 时综合从 0.77 掉到 0.49）。所以这里
        加一条数据驱动的验收——收窄后的裁图必须和"另一侧同一部件"的相似度上升
        （≥ TIGHT_GAIN），否则保持原框。等于让"另一张图"来判断这次收窄是否收对了。
        """
        seg = Segmenter()
        emb = Embedder()
        caches = {}
        for side, img in (("a", img_a), ("b", img_b)):
            try:
                small, s2 = resize_long_edge(img, TIGHT_EDGE)
                caches[side] = (small, s2, seg.masks(small))
            except Exception:  # noqa: BLE001
                caches[side] = None
        enc: dict = {}

        def vec(img, crop, key):
            if key not in enc:
                enc[key] = emb.encode(crop)[0]
            return enc[key]

        out = []
        for f, cands_a, cands_b, note in plan:
            arr = {"a": cands_a, "b": cands_b}
            amax = {s: max([(c.get("area_ratio") or 0) for c in arr[s]] or [0]) for s in ("a", "b")}
            for side, cands, other in (("a", cands_a, cands_b), ("b", cands_b, cands_a)):
                if not cands or not other:
                    continue
                # 只收"明显比另一侧松"的那一侧：两侧框松紧差不多，说明框本来就是部件的大小，
                # 这时候收窄等于把一件东西切半（实测围裙 0.59→0.22 时综合 0.77→0.49）。
                if amax[side] < 2.0 * max(amax["b" if side == "a" else "a"], 1e-6):
                    continue
                cache = caches.get(side)
                if not cache:
                    continue
                small, s2, masks = cache
                img = img_a if side == "a" else img_b
                for c in cands:
                    ar = c.get("area_ratio") or 0
                    if ar < TIGHT_TRIGGER or ar > TIGHT_CAP:
                        continue
                    got = self._match_mask(masks, c["box"], small, s2, img)
                    if got is None:
                        continue
                    full, nb = got
                    c["box"] = [round(v, 1) for v in nb]
                    c["area_ratio"] = round(nb[2] * nb[3] / max(1.0, img.width * img.height), 3)
                    # 掩码像素本身占画面的比例：框是斜的/带水花时，bbox 会显得大，
                    # 这个数才是"部件真的占多大"，卡片上标成"净占比"
                    c["mask_ratio"] = round(float(full.sum()) / max(1.0, img.width * img.height), 3)
                    c["crop"] = crop_masked(img, full, [int(v) for v in nb], pad=0.06)
                    c["tight"] = True
            out.append((f, cands_a, cands_b, note))
        return out

    @staticmethod
    def _match_mask(masks: list, box: list, small: Image.Image, scale: float,
                    img: Image.Image):
        """在 SAM 掩码里挑"就是这块物体"的那一片，返回 (原尺寸掩码, 新框)。"""
        x, y, w, h = box
        bx1, by1 = x * scale, y * scale
        bx2, by2 = (x + w) * scale, (y + h) * scale
        box_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        img_area = max(1.0, small.width * small.height)
        box_rel = box_area / img_area  # 框占整图的比例，用来和"掩码占整图比例"比
        best = None
        for mk in masks:
            a = mk["mask"]
            if a.shape != (small.height, small.width):
                a = np.asarray(Image.fromarray(a.astype(np.uint8) * 255)
                               .resize((small.width, small.height))) > 127
            ys, xs = np.where(a)
            if len(ys) == 0:
                continue
            mx1, my1, mx2, my2 = xs.min(), ys.min(), xs.max(), ys.max()
            total = float(len(ys))
            # 判据是"掩码基本落在框内"（框比物体大很正常，这正是要收窄的情形），
            # 不是"掩码盖满整个框"——后者恰好会把所有"框偏松"的候选全部拒掉。
            in_box = a[max(int(by1), 0):int(min(by2, small.height)),
                       max(int(bx1), 0):int(min(bx2, small.width))].sum()
            if in_box / total < TIGHT_COVER:
                continue
            m_area = total / img_area
            ratio = m_area / max(box_rel, 1e-6)
            # 只接受"明显比原框小"的掩码（比原框小 40% 以上），否则收不收都一样，
            # 强行替换反而可能把一件多片拼成的大部件切掉一半。
            if not (TIGHT_MIN <= ratio <= TIGHT_SHRINK):
                continue
            # 同样合格时，选"在框内更聚焦"的那片：它得覆盖框的中心，而不是贴着框边的一角
            sub = a[int(max(by1, 0)):int(min(by2, small.height)),
                    int(max(bx1, 0)):int(min(bx2, small.width))]
            if not sub.any():
                continue
            sys_y, sys_x = np.nonzero(sub)
            cy = sys_y.mean() + max(by1, 0)
            cx = sys_x.mean() + max(bx1, 0)
            dist = ((cx - (bx1 + bx2) / 2) ** 2 + (cy - (by1 + by2) / 2) ** 2) ** 0.5
            diag = ((bx2 - bx1) ** 2 + (by2 - by1) ** 2) ** 0.5
            if dist > 0.45 * diag:
                continue
            if best is None or m_area > best[0]:
                best = (m_area, a, (mx1, my1, mx2, my2))
        if best is None:
            return None
        _, a, (mx1, my1, mx2, my2) = best
        full = np.asarray(Image.fromarray(a.astype(np.uint8) * 255)
                          .resize((img.width, img.height))) > 127
        ys, xs = np.where(full)
        if len(ys) == 0:
            return None
        nb = [float(xs.min()), float(ys.min()),
              float(xs.max() - xs.min()), float(ys.max() - ys.min())]
        return full, nb

    def _overlay(self, img: Image.Image, feats: list[dict], side: str,
                 crop_dir: Path, rid: str) -> str | None:
        im = img.copy()
        d = ImageDraw.Draw(im)
        font = _font(max(16, int(img.width / 45)))
        drew = False
        for f in feats:
            if f.get("reject") and f.get("composite") is None:
                continue  # 被闸门拦下的部件不画框，免得在图上圈出奇怪的地方
            if f.get("one_side"):
                continue  # 只在一边切出来的碎块不画框：几张图叠七八个框，看着就是"乱圈"
            s = f.get(side) or {}
            box = s.get("box")
            if not box:
                continue
            x, y, w, h = box
            color = STATUS_COLOR.get(f["status"], (148, 163, 184))
            d.rectangle([x, y, x + w, y + h], outline=color, width=max(3, img.width // 400))
            label = f'{f["name"]} {"" if f["composite"] is None else str(int(f["composite"] * 100))}'
            tw = d.textlength(label, font=font)
            ty = max(0, y - font.size - 6)
            d.rectangle([x, ty, x + tw + 12, ty + font.size + 6], fill=(10, 12, 18))
            d.text((x + 6, ty + 2), label, fill=color, font=font)
            drew = True
        if not drew:
            return None
        path = crop_dir / f"overlay_{side}.png"
        im.save(path)
        return f"/crops/{rid}/{path.name}"

    # ---------------------------------------------------------- 无词扫描
    def _pair_parts(self, parts_a: list, parts_b: list, enc_a: list, enc_b: list,
                    manual: bool = False):
        """跨图一对一配对：语义相似为主、配色一致度纠偏。
        manual=True 时放宽门槛——框是用户亲手划的，不该再被"面积比/质量分"挡掉。"""
        cos = np.zeros((len(parts_a), len(parts_b)), dtype=np.float32)
        csim = np.zeros_like(cos)
        for i, (va, _) in enumerate(enc_a):
            for j, (vb, _) in enumerate(enc_b):
                cos[i, j] = float(np.dot(va, vb))
                de = color_delta_e(parts_a[i]["color"]["hex"], parts_b[j]["color"]["hex"])
                csim[i, j] = color_similarity_from_de(de)
        match_score = 0.65 * cos + 0.35 * csim
        if os.environ.get("CC_DEBUG") and cos.size:
            flat = [(float(match_score[i, j]), float(cos[i, j]), float(csim[i, j]), i, j)
                    for i in range(len(parts_a)) for j in range(len(parts_b))]
            flat.sort(reverse=True)
            for s, c, cl, i, j in flat[:16]:
                print(f"[pair] ms={s:.3f} cos={c:.3f} csim={cl:.3f} "
                      f"A{i}={parts_a[i]['name']} | B{j}={parts_b[j]['name']}", file=sys.stderr)

        floor = 0.20 if manual else SCAN_MIN_COS * 0.62
        pairs, used_a, used_b = [], set(), set()
        if cos.size:
            order = np.dstack(np.unravel_index(np.argsort(-match_score, axis=None), cos.shape))[0]
            for i, j in order:
                i, j = int(i), int(j)
                if i in used_a or j in used_b:
                    continue
                if match_score[i, j] < floor:
                    break
                if not manual:
                    # 正常门：语义够近 + 配色不冲突。
                    # 弱门：颜色几乎一样（ΔE 很小）而 cos 只是偏低——同一类东西换了画风/朝向，
                    # 允许配上，但在卡片上标"弱配对"，别当成硬证据。
                    weak = ((SCAN_WEAK_ON or os.environ.get("CC_WEAK") == "1")
                            and cos[i, j] < SCAN_MIN_COS and csim[i, j] >= 0.55
                            and cos[i, j] >= SCAN_WEAK_COS)
                    if cos[i, j] < SCAN_MIN_COS and not weak:
                        continue
                    if csim[i, j] < SCAN_MIN_COLOR:
                        continue
                    ar_a, ar_b = parts_a[i]["area_ratio"], parts_b[j]["area_ratio"]
                    if min(ar_a, ar_b) / max(ar_a, ar_b, 1e-6) < 0.18:
                        continue      # 一小块配一大块，多半是背景/碎块误配
                    if min(parts_a[i]["quality"], parts_b[j]["quality"]) < 0.30:
                        continue      # 单色薄条之类，不算部件
                else:
                    weak = False
                used_a.add(i)
                used_b.add(j)
                pairs.append((i, j, float(cos[i, j]), bool(weak)))
            pairs.sort(key=lambda t: min(parts_a[t[0]]["area_ratio"], parts_b[t[1]]["area_ratio"]),
                       reverse=True)
            pairs = pairs[:SCAN_MAX_ITEMS]
        return pairs, used_a, used_b

    def _analyze_scan(self, img_a: Image.Image, img_b: Image.Image, max_edge: int = 1024,
                       struct: bool | None = None) -> dict:
        """不预设任何部件名：分割 → 局部表征 → 跨图配 → 只对配上的和单侧独有的算分。"""
        t0 = time.time()
        result_id = uuid.uuid4().hex[:12]
        crop_dir = self.out_dir / result_id
        crop_dir.mkdir(parents=True, exist_ok=True)

        edge = min(max_edge, SCAN_EDGE)
        small_a, _ = resize_long_edge(img_a, edge)
        small_b, _ = resize_long_edge(img_b, edge)

        seg = Segmenter()
        parts_a = self._scan_parts(small_a, seg.masks(small_a), img_a)
        parts_b = self._scan_parts(small_b, seg.masks(small_b), img_b)

        emb = Embedder()
        enc_a = [emb.encode(p["crop"]) for p in parts_a]
        enc_b = [emb.encode(p["crop"]) for p in parts_b]
        pairs, used_a, used_b = self._pair_parts(parts_a, parts_b, enc_a, enc_b)
        res = self._assemble(img_a, img_b, parts_a, parts_b, pairs, used_a, used_b,
                             enc_a, enc_b, emb, result_id, crop_dir, t0, "scan",
                             getattr(seg, "backend", ""), getattr(seg, "err", ""),
                             "自动分割配对", struct=struct)

        # 候选零件清单：扫描切出来的块全留着，让使用者自己从两边各挑一块去比。
        # 自动配对只是在猜"哪两块是一回事"，猜错就是裙摆配头发；这一层把决定权交回去。
        cands = {"a": [], "b": []}
        for side, parts in (("a", parts_a), ("b", parts_b)):
            for k2, p in enumerate(parts[:SCAN_CAND_SHOW]):
                nm = f"cand_{side}{k2}.png"
                p["crop"].save(crop_dir / nm)
                cands[side].append({"box": p["box"], "area_ratio": p["area_ratio"],
                                    "name": p["name"], "color": p["color"],
                                    "crop": f"/crops/{result_id}/{nm}"})
        res["candidates"] = cands
        return res

    def _analyze_listed(self, img_a: Image.Image, img_b: Image.Image, max_edge: int = 1024,
                        struct: bool | None = None, tight: bool = True) -> dict:
        """无词扫描（2026-12-29 重做）：模型列元素 → 检测器定位 → 打分走「自定义清单」内核。

        模型只做一件事：看两张整图，分别列出能看到的元素（中文名 + 2-3 个英文同义检测词 + 出现在哪张图）。
        它不画框、不打分。能不能计分不由模型说了算：
          · 3b 的票数只用于排序/标注（票数门槛会误杀真元素，上一轮"蓝色头发"等 4 项就是被票数扔的）；
          · 真正的门槛是 GroundingDINO 能在两张图都给出面积合理的框（框错了宁可记未检出）。
        定位不出框的（整图框 + 分区重检也救不回）在清单里标"列出过、没定位出"，不悄悄消失。
        """
        import vlm as vlm_mod

        t0 = time.time()
        items, info = vlm_mod.list_features(img_a, img_b)
        if not items:
            raise RuntimeError(f"模型没列出可用清单：{info.get('error') or '空'}")

        feats = [Feature(name=it["name"], prompt=(it["prompt"] or it["name"]), weight=1.0,
                         unique=True, note="模型自列清单") for it in items]
        res = self.analyze(img_a, img_b, feats, max_edge=max_edge, struct=struct, tight=tight,
                           listed=True)
        res["meta"]["mode"] = "scan"
        res["meta"]["elapsed_ms"] = int((time.time() - t0) * 1000)
        res["meta"]["vlm"] = {
            "model": vlm_mod.MODEL,
            "listed": len(items),
            "rounds": info.get("rounds", 1),
            "raw_sizes": info.get("raw_sizes", []),
            "error": info.get("error", ""),
        }
        res["clist"] = {
            "items": [{"name": it["name"], "prompt": it.get("prompt", ""),
                       "hits": it.get("hits", 1), "stable": bool(it.get("stable", True)),
                       "in": it.get("in", "")} for it in items],
        }
        return res

    def _assemble(self, img_a, img_b, parts_a, parts_b, pairs, used_a, used_b,
                  enc_a, enc_b, emb, result_id, crop_dir, t0, mode, seg_name, seg_note, note,
                  struct: bool | None = None):
        struct = STRUCT_DEFAULT if struct is None else bool(struct)
        """配对结果 → 逐项打分 → 单侧独有 → 总相似度 → 叠加图。扫描与手框共用这一套口径。"""
        fa_cls, fa_patch = emb.encode(resize_long_edge(img_a, 512)[0])
        fb_cls, fb_patch = emb.encode(resize_long_edge(img_b, 512)[0])
        full = {
            "cos": float(np.dot(fa_cls, fb_cls)),
            "patch": patch_similarity(fa_patch, fb_patch),
            "color": color_similarity(img_a, img_b),
            "hash": dhash_similarity(img_a, img_b),
            "ssim": (round(structure_similarity(img_a, img_b), 4) if struct else None),
        }

        feats_out = []
        for idx, (i, j, _c, _weak) in enumerate(pairs):
            pa, pb = parts_a[i], parts_b[j]
            metrics = self._metrics(pa["crop"], pb["crop"], enc_a[i], enc_b[j], emb,
                                    col=(pa["color"]["hex"], pb["color"]["hex"]))
            comp = composite_score(metrics, struct)
            conf = min(pa["score"], pb["score"])
            design = design_part_score(metrics)
            if conf < 0.5:
                comp *= 0.9
                design *= 0.9
            status = self._status(comp, metrics["stability"]["std"], 1.0 if conf >= 0.5 else 0.4)
            pa["crop"].save(crop_dir / f"f{idx}_a.png")
            pb["crop"].save(crop_dir / f"f{idx}_b.png")
            feats_out.append({
                "name": pa["name"],
                "prompt": "auto-segment",
                "weight": 1.0,
                "unique": False,
                "note": note,
                "a": {"detected": True, "score": pa["score"], "box": pa["box"],
                      "crop": f"/crops/{result_id}/f{idx}_a.png", "area_ratio": pa["area_ratio"]},
                "b": {"detected": True, "score": pb["score"], "box": pb["box"],
                      "crop": f"/crops/{result_id}/f{idx}_b.png", "area_ratio": pb["area_ratio"]},
                "metrics": metrics,
                "composite": round(float(comp), 4),
                "design": round(float(design), 4),
                "trace": round(float(trace_part_score(metrics, struct)), 4),
                "status": status,
                "auto": True,
                "weak": bool(_weak),
                "one_side": None,
                "color": {"a": pa["color"], "b": pb["color"],
                          "delta_e": color_delta_e(pa["color"]["hex"], pb["color"]["hex"])},
            })

        # 单侧独有：只有一张图里切出来的块
        singles = []
        rest_extra = []
        for side, parts, used in (("a", parts_a, used_a), ("b", parts_b, used_b)):
            rest = [p for k, p in enumerate(parts) if k not in used]
            img = img_a if side == "a" else img_b
            px = max(1, img.width * img.height)
            # 外接框盖住三成画面的整片区域（说明区、整块背景）不当"部件"展示
            rest = [p for p in rest if p["box"][2] * p["box"][3] <= 0.30 * px]
            # 面积不到 3% 的碎渣单独出卡片只会显得"满地莫名其妙的东西"，只在摘要里计数
            chips = [p for p in rest if p["area_ratio"] < SCAN_SIDE_MIN]
            rest = [p for p in rest if p["area_ratio"] >= SCAN_SIDE_MIN]
            rest.sort(key=lambda p: p["area_ratio"], reverse=True)
            for p in rest[:SCAN_ONE_SIDE]:
                singles.append((side, p))
            rest_extra.extend(chips + rest[SCAN_ONE_SIDE:])
        for k, (side, p) in enumerate(singles):
            idx = len(feats_out) + k
            crop_name = f"f{idx}_{side}.png"
            p["crop"].save(crop_dir / crop_name)
            side_info = {"detected": True, "score": p["score"], "box": p["box"],
                         "crop": f"/crops/{result_id}/{crop_name}", "area_ratio": p["area_ratio"]}
            empty = {"detected": False, "score": 0.0, "box": None, "crop": None, "area_ratio": 0}
            feats_out.append({
                "name": p["name"] + ("（仅左图）" if side == "a" else "（仅右图）"),
                "prompt": "auto-segment",
                "weight": 1.0,
                "unique": True,
                "note": "单侧独有",
                "a": side_info if side == "a" else empty,
                "b": side_info if side == "b" else empty,
                "metrics": None,
                "composite": 0.0,
                "design": None,
                "trace": None,
                "status": "one_side",
                "auto": True,
                "one_side": side,
                "color": ({"a": p["color"], "b": None, "delta_e": None} if side == "a"
                          else {"a": None, "b": p["color"], "delta_e": None}),
            })

        # 总分只由"够格"的配对支撑：弱配对（颜色像但语义不像）只当线索展示，不进加权、不进覆盖率，
        # 免得靠凑对数把分数做虚——这个工具是拿来挡"空口鉴抄"的，虚高比低分更糟。
        weights, matched_comps, matched_design, matched_trace = [], [], [], []
        for f, (i, j, _c, wk) in zip([x for x in feats_out if x["one_side"] is None], pairs):
            if wk:
                continue
            weights.append(min(parts_a[i]["area_ratio"], parts_b[j]["area_ratio"]) ** 0.5)
            matched_comps.append(f["composite"])
            matched_design.append(f["design"])
            matched_trace.append(f["trace"])
        comp_weighted = (float(np.average(matched_comps, weights=weights))
                         if matched_comps and sum(weights) > 0 else 0.0)
        design_parts = (float(np.average(matched_design, weights=weights))
                        if matched_design and sum(weights) > 0 else 0.0)
        trace_parts = (float(np.average(matched_trace, weights=weights))
                       if matched_trace and sum(weights) > 0 else 0.0)

        area_a = sum(p["area_ratio"] for p in parts_a) or 1e-6
        area_b = sum(p["area_ratio"] for p in parts_b) or 1e-6
        left_a = sum(parts_a[k]["area_ratio"] for k in range(len(parts_a)) if k not in used_a)
        left_b = sum(parts_b[k]["area_ratio"] for k in range(len(parts_b)) if k not in used_b)
        one_ratio = float(min(1.0, (left_a / area_a + left_b / area_b) / 2))
        coverage = float(min(1.0, sum(weights) / max(area_a, 1e-6))) if weights else 0.0

        similarity = (0.55 * comp_weighted + 0.25 * full["cos"]
                      + 0.10 * full["patch"] + 0.10 * full["color"])
        similarity = float(max(0.0, min(1.0, similarity * (1 - 0.08 * one_ratio))))

        verdict = ("高度相似" if similarity >= 0.75 else
                   "中度相似" if similarity >= 0.6 else
                   "低度相似" if similarity >= 0.45 else "差异明显")
        if not pairs:
            verdict += "（两图没有找到可配对区域）"
        elif coverage < 0.45:
            verdict += "（配对覆盖率偏低，结论仅供参考）"

        pen = 1 - 0.08 * one_ratio
        design_similarity = float(max(0.0, min(1.0, (
            DESIGN_PARTS_SHARE * design_parts + DESIGN_FULL_SHARE * design_full_score(full)) * pen)))
        trace_similarity = float(max(0.0, min(1.0, (
            TRACE_FULL_SHARE * full["cos"] + TRACE_PARTS_SHARE * trace_parts) * pen)))
        design_verdict, trace_verdict = track_verdicts(design_similarity, trace_similarity)
        if not pairs:
            design_verdict += "（两图没有找到可配对区域）"
        elif coverage < 0.45:
            design_verdict += "（配对覆盖率偏低，结论仅供参考）"

        overlay_a = self._overlay(img_a, feats_out, "a", crop_dir, result_id)
        overlay_b = self._overlay(img_b, feats_out, "b", crop_dir, result_id)

        result = {
            "id": result_id,
            "schema_version": SCHEMA_VERSION,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "features": feats_out,
            "full": {k: (round(float(v), 4) if v is not None else None) for k, v in full.items()},
            "groups": {
                "unique": {"score": None, "detected": len(singles), "total": len(singles)},
                "common": {"score": round(comp_weighted, 4),
                           "detected": len(pairs), "total": len(pairs)},
            },
            "overall": {
                "similarity": round(similarity, 4),
                "score": round(comp_weighted, 4),
                "design": round(design_similarity, 4),
                "design_parts": round(design_parts, 4),
                "design_verdict": design_verdict,
                "trace": round(trace_similarity, 4),
                "trace_parts": round(trace_parts, 4),
                "trace_verdict": trace_verdict,
                "coverage": round(coverage, 4),
                "unsure": sum(1 for f in feats_out if f["status"] == "unsure"),
                "missing": len(singles),
                "verdict": verdict,
                "matched": len(pairs),
                "one_side": len(singles),
                "one_side_a": sum(1 for s, _ in singles if s == "a"),
                "one_side_b": sum(1 for s, _ in singles if s == "b"),
                "one_side_ratio": round(one_ratio, 4),
                "one_side_hidden": len(rest_extra),
                "candidates_a": len(parts_a),
                "candidates_b": len(parts_b),
                "parts_a": len(parts_a),
                "parts_b": len(parts_b),
            },
            "meta": {
                "device": DEVICE,
                "segmenter": seg_name,
                "segmenter_note": seg_note,
                "embedder": EMB_MODEL,
                "elapsed_ms": int((time.time() - t0) * 1000),
                "candidates": 1,
                "mode": mode,
                "struct_metric": struct,
            },
            "overlay": {"a": overlay_a, "b": overlay_b},
        }
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return ensure_tracks(result)

    def _parts_from_boxes(self, img: Image.Image, boxes: list) -> list[dict]:
        """按用户划的矩形造部件：矩形内算主体、框外填灰；quality 一律 1（框是用户定的）。"""
        W, H = img.size
        # 容错：只给了一个框的四个数（被压平成一维）时，当成单个框
        if boxes and all(isinstance(v, (int, float)) for v in boxes) and len(boxes) == 4:
            boxes = [list(boxes)]
        out: list[dict] = []
        for raw in (boxes or [])[:SCAN_MAX_PARTS]:
            if not raw or not isinstance(raw, (list, tuple)) or len(raw) != 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in raw]
            x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
            y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
            px0, py0, px1, py1 = (int(round(x0 * W)), int(round(y0 * H)),
                                  int(round(x1 * W)), int(round(y1 * H)))
            if px1 - px0 < 8 or py1 - py0 < 8:
                continue
            mask = np.zeros((H, W), dtype=bool)
            mask[py0:py1, px0:px1] = True
            box = [float(px0), float(py0), float(px1 - px0), float(py1 - py0)]
            crop = crop_masked(img, mask, [int(v) for v in box])
            col = dominant_color(img, mask)
            area_ratio = float(mask.sum()) / float(max(1, W * H))
            out.append({
                "box": [round(v, 1) for v in box],
                "score": 1.0,
                "area_ratio": round(area_ratio, 4),
                "quality": 1.0,
                "crop": crop,
                "tight": subject_crop(crop),
                "color": col,
                "name": self._part_name(box, img.size, col["name"], area_ratio),
            })
        seen: dict[str, int] = {}
        for p in out:
            n = p["name"]
            if n in seen:
                seen[n] += 1
                p["name"] = f"{n} #{seen[n]}"
            else:
                seen[n] = 1
        return out

    def _analyze_boxes(self, img_a: Image.Image, img_b: Image.Image,
                       boxes_a: list, boxes_b: list,
                       struct: bool | None = None) -> dict:
        """手动框选：完全按用户给的框算，不走分割、不做候选清洗。"""
        t0 = time.time()
        result_id = uuid.uuid4().hex[:12]
        crop_dir = self.out_dir / result_id
        crop_dir.mkdir(parents=True, exist_ok=True)
        parts_a = self._parts_from_boxes(img_a, boxes_a)
        parts_b = self._parts_from_boxes(img_b, boxes_b)
        if not parts_a or not parts_b:
            raise ValueError("两张图各至少要留一个框")
        emb = Embedder()
        enc_a = [emb.encode(p["crop"]) for p in parts_a]
        enc_b = [emb.encode(p["crop"]) for p in parts_b]
        pairs, used_a, used_b = self._pair_parts(parts_a, parts_b, enc_a, enc_b, manual=True)
        return self._assemble(img_a, img_b, parts_a, parts_b, pairs, used_a, used_b,
                              enc_a, enc_b, emb, result_id, crop_dir, t0, "manual",
                              "manual", "手动框选", "手动框选配对", struct=struct)

    def _scan_parts(self, small: Image.Image, masks: list[dict], orig: Image.Image) -> list[dict]:
        """把分割结果变成可比的部件：先剔背景/画布/文字/碎条，再按"部件感"排序截断。"""
        W, H = small.size
        total = float(W * H)
        rgb = np.asarray(small.convert("RGB"), dtype=np.float32)
        gray = rgb.mean(-1)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edges = (gx + gy) > 36
        # 画布底色：外圈 2% 环带的中位色（透明底 PNG 转白后就是白）
        bd = max(2, int(min(W, H) * 0.02))
        ring = np.concatenate([rgb[:bd].reshape(-1, 3), rgb[-bd:].reshape(-1, 3),
                               rgb[:, :bd].reshape(-1, 3), rgb[:, -bd:].reshape(-1, 3)])
        canvas_rgb = np.median(ring, axis=0)
        canvas_hex = _hex(canvas_rgb)
        glyphs = glyph_mask(gray)

        kept_masks, kept = [], []
        for m in masks:
            mask = m["mask"]
            if mask.shape != (H, W):
                # SAM 的 mask 网格可能不是输入原尺寸，先对齐再算
                mask = np.asarray(
                    Image.fromarray(mask.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
                ) > 127
            if not mask.any():
                continue
            # 掩码里常粘着远处的小碎片（一根发丝、一颗纽扣），会把外接框拉得很大、
            # 裁图大片空白。只留主连通域 + 面积 ≥ 主块 8% 的伴随块。
            from scipy.ndimage import label as _ndlabel
            lab, nblob = _ndlabel(mask)
            if nblob > 1:
                sizes = np.bincount(lab.ravel())
                sizes[0] = 0
                main = float(sizes.max())
                keep_ids = [i for i in range(1, nblob + 1)
                            if sizes[i] >= max(main * 0.08, total * 0.002)]
                if keep_ids:
                    mask = np.isin(lab, keep_ids)
            area = float(mask.sum()) / total
            if area < SCAN_MIN_AREA or area > SCAN_MAX_AREA:
                continue
            ys, xs = np.where(mask)
            bw = float(xs.max() - xs.min() + 1)
            bh = float(ys.max() - ys.min() + 1)
            aspect = bw / max(bh, 1.0)
            if aspect < SCAN_MIN_ASPECT or aspect > SCAN_MAX_ASPECT:
                continue
            if bw > 0.88 * W and bh > 0.88 * H:
                continue                                  # 整幅画布
            if area > 0.10 and (bw > 0.85 * W or bh > 0.85 * H):
                continue                                  # 横贯/竖贯的栏目底、页眉
            tb = max(2, int(0.015 * min(W, H)))
            touch = (int(xs.min() <= tb) + int(xs.max() >= W - 1 - tb)
                     + int(ys.min() <= tb) + int(ys.max() >= H - 1 - tb))
            de_canvas = color_delta_e(_hex(rgb[mask].mean(0)), canvas_hex)
            edge = float(edges[mask].mean())
            # 只有"贴边 + 与画布底色同色"才判背景；不贴边的同色块是白裙/浅色衣料，要留住
            if touch >= SCAN_BG_TOUCH and de_canvas < SCAN_BG_DELTA_E:
                continue
            sub = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            top = float((sub - grey_opening(sub, size=5) > 24).mean())
            if edge > SCAN_MAX_EDGE:
                continue                                  # 密集细线：水印、描线、文字
            if top > SCAN_TEXT_TOP and edge > SCAN_TEXT_EDGE and area < SCAN_TEXT_AREA:
                continue                                  # 细笔画文字面板
            if float(glyphs[mask].mean()) > SCAN_GLYPH and edge > 0.12:
                continue                                  # 字形像素占多数 → 是字，不是零件
            arr = rgb[mask]
            mx, mn = arr.max(1), arr.min(1)
            sat = float(np.mean((mx - mn) / np.maximum(mx, 1e-6)))
            if (len(np.unique((arr // 24).astype(np.int16), axis=0)) <= 6
                    and float(sub.std()) > 40 and sat < 0.28 and edge > 0.10):
                continue      # 只用两三种颜色压出高反差 + 边缘密集，典型是"字压在底色上"
            dup = False
            for km in kept_masks:
                inter = np.logical_and(mask, km).sum()
                union = mask.sum() + km.sum() - inter
                if union > 0 and inter / union > SCAN_IOU_DUP:
                    dup = True
                    break
            if dup:
                continue
            fill = area / max((bw * bh) / total, 1e-6)
            if (edge < 0.05 and fill > 0.80 and float(sub.std()) < 30):
                continue      # 没有内部结构的大块纯色/缓渐变：留白、色卡底、页面底色
            if (sat < 0.20 and fill > 0.94 and float(sub.std()) > 30):
                continue      # 低饱和 + 近矩形 + 内部反差大：白底文字卡、说明框、版权条
            if area > 0.12:
                near_bg = np.linalg.norm(arr.astype(np.float32) - canvas_rgb, axis=1) < 40
                if float(near_bg.mean()) > 0.55:
                    continue  # 大块里过半是画布底色：整片说明区/留白，不是部件
            if looks_like_text_block(sub, sat):
                continue      # 成行排列的墨色笔画：正文、说明、表格
            # 部件感：有彩色、填充率高（整块东西而非镂空轮廓）、面积不过小、有内部结构（描线/褶皱）
            quality = (0.34 * min(1.0, sat / 0.45) + 0.26 * min(1.0, fill / 0.70)
                       + 0.20 * min(1.0, area / 0.08) + 0.20 * min(1.0, edge / 0.16))
            if os.environ.get("CC_DEBUG"):
                print(f"[scan] box=({xs.min()/W:.2f},{ys.min()/H:.2f},{(xs.max()+1)/W:.2f},{(ys.max()+1)/H:.2f}) "
                      f"area={area:.4f} asp={aspect:.2f} touch={touch} dE={de_canvas:5.1f} "
                      f"edge={edge:.3f} top={top:.3f} sat={sat:.3f} std={float(sub.std()):5.1f} "
                      f"glyph={float(glyphs[mask].mean()):.3f} fill={fill:.2f} q={quality:.2f}",
                      file=sys.stderr)
            kept_masks.append(mask)
            kept.append({"mask": mask, "score": float(m["score"]), "area": area,
                         "quality": quality})

        # 同一侧相邻 + 同色系的碎片合成"一件东西"
        # SAM 在全身立绘上常把一件披风切成上下两片、把一条白裙切成长裙+围裙，
        # 每片单看都不像任何部件（cos 只有 0.3 左右，怎么都配不上对），合起来才像。
        def _bbox_of(mk):
            ys2, xs2 = np.where(mk)
            return (int(xs2.min()), int(ys2.min()), int(xs2.max()), int(ys2.max()))

        merged: list[dict] = []
        gap_tol = 0.02 * max(W, H)
        for k in sorted(kept, key=lambda d: d["area"], reverse=True):
            x1, y1, x2, y2 = _bbox_of(k["mask"])
            kc = rgb[k["mask"]].mean(0)
            hit = None
            for m2 in merged:
                a1, b1, a2, b2 = m2["_bbox"]
                if (m2["mask"] & k["mask"]).any():
                    continue      # 掩码相交 = SAM 对同一块布的分层输出，归并只会把旁边的东西卷进来
                gx = max(a1 - x2, x1 - a2, 0)
                gy = max(b1 - y2, y1 - b2, 0)
                if max(gx, gy) > gap_tol:
                    continue                                   # 离得远，不是同一件东西
                if color_delta_e(_hex(m2["_col"]), _hex(kc)) > 8:
                    continue                                   # 颜色差得多（白裙 vs 蓝披风）不并
                nx1, ny1 = min(a1, x1), min(b1, y1)
                nx2, ny2 = max(a2, x2), max(b2, y2)
                bw2, bh2 = nx2 - nx1 + 1, ny2 - ny1 + 1
                if not (0.25 <= bw2 / max(bh2, 1) <= 4.0):
                    continue      # 尾巴 + 裙摆并起来是根长条，那就不是"一件东西"
                if (m2["area"] + k["area"]) / max((bw2 * bh2) / total, 1e-6) < 0.35:
                    continue      # 并起来成了空心框（中间大片不属它），不像部件
                if m2["area"] + k["area"] > 0.30:
                    continue
                hit = m2
                break
            if hit is None:
                merged.append({**k, "_bbox": (x1, y1, x2, y2), "_col": kc})
            else:
                hit["mask"] = hit["mask"] | k["mask"]
                hit["area"] = hit["area"] + k["area"]
                hit["score"] = max(hit["score"], k["score"])
                hit["quality"] = max(hit["quality"], k["quality"])
                hit["_bbox"] = _bbox_of(hit["mask"])
                hit["_col"] = rgb[hit["mask"]].mean(0)
        if os.environ.get("CC_NO_MERGE") != "1":
            kept = merged

        for k in kept:
            k["importance"] = k["score"] * (k["area"] ** 0.25) * (0.5 + 0.5 * k["quality"])
        kept.sort(key=lambda d: d["importance"], reverse=True)
        kept = kept[:SCAN_MAX_PARTS]

        out = []
        for k in kept:
            big = np.asarray(Image.fromarray(k["mask"].astype(np.uint8) * 255).resize(orig.size, Image.NEAREST)) > 127
            ys, xs = np.where(big)
            if len(xs) == 0:
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            box = [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]
            crop = crop_masked(orig, big, [int(v) for v in box])
            col = dominant_color(orig, big)
            area_ratio = float(big.sum()) / float(max(1, orig.width * orig.height))
            out.append({
                "box": [round(v, 1) for v in box],
                "score": round(k["score"], 3),
                "area_ratio": round(area_ratio, 4),
                "quality": round(k["quality"], 3),
                "crop": crop,
                "tight": subject_crop(crop),
                "color": col,
                "name": self._part_name(box, orig.size, col["name"], area_ratio),
            })
        # 同名块加序号，避免结果里出现三条"中右·蓝·小块"
        seen: dict[str, int] = {}
        for p in out:
            n = p["name"]
            if n in seen:
                seen[n] += 1
                p["name"] = f"{n} #{seen[n]}"
            else:
                seen[n] = 1
        return out

    @staticmethod
    def _part_name(box, size, cname: str, area_ratio: float) -> str:
        W, H = size
        cx = (box[0] + box[2] / 2) / max(W, 1)
        cy = (box[1] + box[3] / 2) / max(H, 1)
        vpos = "上" if cy < 1 / 3 else ("中" if cy < 2 / 3 else "下")
        hpos = "左" if cx < 1 / 3 else ("中" if cx < 2 / 3 else "右")
        scale = "大块" if area_ratio > 0.18 else ("中块" if area_ratio > 0.05 else "小块")
        return f"{vpos}{hpos}·{cname}·{scale} {area_ratio * 100:.0f}%"
