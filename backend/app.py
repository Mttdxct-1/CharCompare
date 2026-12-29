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
"""CharCompare 后端：本地角色部件相似度分析服务。"""
from __future__ import annotations

import csv
import html as html_lib
import io
import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from pipeline import (DEVICE, SCHEMA_VERSION, Analyzer, Feature, ensure_tracks, load_image,
                      palette)

WEB = ROOT / "web"
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
CROPS = DATA / "crops"
RESULTS = DATA / "results"
for p in (UPLOADS, CROPS, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

FEATURE_FILE = DATA / "features.json"
CALIB_FILE = DATA / "calibration.jsonl"
SETTINGS_FILE = DATA / "settings.json"

DEFAULTS = {"struct_metric": False, "tight_parts": True}

DEFAULT_FEATURES = [
    {"name": "鲸鱼耳鳍", "prompt": "whale fin ear | head fin | fin ear", "weight": 3.0, "unique": True,
     "note": "专属造型标识", "threshold": 0.28},
    {"name": "围裙鲸鱼印花", "prompt": "whale pattern on apron", "weight": 3.2, "unique": True,
     "note": "专属纹样", "threshold": 0.24},
    {"name": "蓝宝石领结", "prompt": "blue gem bow tie", "weight": 2.2, "unique": True,
     "note": "专属配饰", "threshold": 0.26},
    {"name": "鲸鱼尾巴", "prompt": "whale tail | tail fin", "weight": 2.0, "unique": True,
     "note": "专属造型", "threshold": 0.26},
    {"name": "呆毛", "prompt": "ahoge | cowlick", "weight": 1.2, "unique": True,
     "note": "发型特征", "threshold": 0.22},
    {"name": "蓝色长卷发", "prompt": "long blue curly hair", "weight": 0.8, "unique": False,
     "note": "通用元素", "threshold": 0.28},
    {"name": "女仆围裙", "prompt": "maid apron", "weight": 0.8, "unique": False,
     "note": "通用元素", "threshold": 0.28},
    {"name": "帽子", "prompt": "hat", "weight": 0.6, "unique": False,
     "note": "差异项", "threshold": 0.30},
]

app = FastAPI(title="CharCompare", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.mount("/crops", StaticFiles(directory=str(CROPS)), name="crops")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS)), name="uploads")
app.mount("/static", StaticFiles(directory=str(WEB)), name="static")

analyzer = Analyzer(CROPS)


def save_result(result: dict) -> dict:
    """统一落盘：盖结构版本号，写结果文件。"""
    result.setdefault("schema_version", SCHEMA_VERSION)
    (RESULTS / f"{result['id']}.json").write_text(
        json.dumps(result, ensure_ascii=False), "utf-8")
    return result


def load_images_of(prev: dict):
    imgs = prev.get("images") or {}
    url_a = (imgs.get("a") or {}).get("url") or ""
    url_b = (imgs.get("b") or {}).get("url") or ""
    img_a = load_image(UPLOADS / url_a.split("/")[-1])
    img_b = load_image(UPLOADS / url_b.split("/")[-1])
    return img_a, img_b, url_a, url_b


def load_features() -> list[dict]:
    if FEATURE_FILE.exists():
        try:
            data = json.loads(FEATURE_FILE.read_text("utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_FEATURES))


def save_features(items: list[dict]):
    FEATURE_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")


def load_settings() -> dict:
    data = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            raw = json.loads(SETTINGS_FILE.read_text("utf-8"))
            if isinstance(raw, dict):
                for k in DEFAULTS:
                    if k in raw:
                        data[k] = bool(raw[k])
        except Exception:
            pass
    return data


def save_settings(patch: dict) -> dict:
    data = load_settings()
    for k, v in (patch or {}).items():
        if k in DEFAULTS:
            data[k] = bool(v)
    SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    return data


@app.get("/api/settings")
def get_settings():
    return load_settings()


@app.post("/api/settings")
def set_settings(payload: dict):
    return save_settings(payload or {})


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text("utf-8")


@app.get("/api/status")
def status():
    import torch

    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else None
    vram = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1) if cuda else None
    return {
        "device": DEVICE,
        "gpu": gpu,
        "vram_gb": vram,
        "torch": torch.__version__,
        "models_ready": (ROOT / "models" / "hf").exists(),
        "features": load_features(),
    }


@app.post("/api/warmup")
def warmup():
    """预加载分割器、检测器与表征器，避免首次点击等待过久。"""
    from pipeline import Detector, Embedder, Segmenter

    Segmenter().load()
    Detector().load()
    Embedder().load()
    return {"ok": True}


@app.get("/api/vocab")
def vocab():
    from pipeline import AUTO_MAX_ITEMS, VOCAB

    return {"items": VOCAB, "max_items": AUTO_MAX_ITEMS}


@app.get("/api/features")
def get_features():
    return {"items": load_features()}


@app.post("/api/features")
async def set_features(payload: dict):
    items = payload.get("items") or []
    if not isinstance(items, list):
        raise HTTPException(400, "items 必须是数组")
    cleaned = []
    for it in items[:16]:
        name = str(it.get("name", "")).strip()
        prompt = str(it.get("prompt", "")).strip()
        if not name or not prompt:
            continue
        cleaned.append({
            "name": name,
            "prompt": prompt,
            "weight": float(it.get("weight", 1.0)),
            "unique": bool(it.get("unique", True)),
            "note": str(it.get("note", "")),
            "threshold": float(it.get("threshold", 0.28)),
        })
    if not cleaned:
        raise HTTPException(400, "至少需要一个有效部件")
    save_features(cleaned)
    return {"ok": True, "items": cleaned}


@app.post("/api/recompute")
def recompute(payload: dict):
    """按用户手划的框重算一版：boxes 用归一化坐标 [[x0,y0,x1,y1], ...]。"""
    rid = (payload or {}).get("rid")
    boxes = (payload or {}).get("boxes") or {}
    if not rid:
        raise HTTPException(400, "缺少 rid")
    src = RESULTS / f"{rid}.json"
    if not src.exists():
        raise HTTPException(404, "原结果不存在")
    prev = json.loads(src.read_text("utf-8"))
    imgs = prev.get("images") or {}
    try:
        url_a = (imgs.get("a") or {}).get("url") or ""
        url_b = (imgs.get("b") or {}).get("url") or ""
        img_a = load_image(UPLOADS / url_a.split("/")[-1])
        img_b = load_image(UPLOADS / url_b.split("/")[-1])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"原图读不回来了：{exc}") from exc

    try:
        cfg = load_settings()
        result = analyzer.analyze(img_a, img_b, [], boxes={"a": boxes.get("a") or [],
                                                          "b": boxes.get("b") or []},
                                  struct=bool((payload or {}).get("struct", cfg["struct_metric"])))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    result["images"] = {
        "a": {"url": url_a, "width": img_a.width, "height": img_a.height, "palette": palette(img_a)},
        "b": {"url": url_b, "width": img_b.width, "height": img_b.height, "palette": palette(img_b)},
    }
    result["meta"]["from"] = rid
    save_result(result)
    return result


@app.post("/api/rerun_clist")
def rerun_clist(payload: dict):
    """按用户修订 / 勾选后的清单重跑（无词扫描结果页里改完词后调用）。

    payload: {"rid": 原结果 id, "items": [{"name": 中文名, "prompt": 英文同义检测词}]}
    复用原图，不重新问 3b——直接拿修订后的清单走 listed 口径的检测与计分。
    """
    payload = payload or {}
    rid = payload.get("rid")
    raw_items = payload.get("items") or []
    if not rid:
        raise HTTPException(400, "缺少 rid")
    src = RESULTS / f"{rid}.json"
    if not src.exists():
        raise HTTPException(404, "原结果不存在")
    prev = json.loads(src.read_text("utf-8"))
    if not (prev.get("images") or {}).get("a") or not (prev.get("images") or {}).get("b"):
        raise HTTPException(400, "原结果没有保存原图，无法重跑")
    items, seen = [], set()
    for it in raw_items[:24]:
        name = str((it or {}).get("name", "")).strip()[:30]
        prompt = str((it or {}).get("prompt", "")).strip()[:120]
        if not name or not prompt:
            continue
        key = name + "\x00" + prompt
        if key in seen:
            continue
        seen.add(key)
        items.append({"name": name, "prompt": prompt})
    if not items:
        raise HTTPException(400, "至少保留一条有效条目（名称 + 检测提示词）")
    try:
        img_a, img_b, url_a, url_b = load_images_of(prev)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"原图读不回来了：{exc}") from exc

    cfg = load_settings()
    feats = [Feature(name=i["name"], prompt=i["prompt"], weight=1.0, unique=True,
                     note="模型自列清单（手动修订）") for i in items]
    t0 = time.time()
    try:
        result = analyzer.analyze(img_a, img_b, feats, max_edge=1024,
                                  struct=bool(cfg["struct_metric"]),
                                  tight=bool(cfg.get("tight_parts", True)), listed=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    result["meta"]["mode"] = "scan"
    result["meta"]["elapsed_ms"] = int((time.time() - t0) * 1000)
    old_vlm = (prev.get("meta") or {}).get("vlm") or {}
    result["meta"]["vlm"] = {
        "model": f"{old_vlm.get('model', '模型')}（手动修订清单）",
        "listed": len(items),
        "rounds": 0,
        "raw_sizes": [],
        "error": "",
    }
    result["clist"] = {"items": [{"name": i["name"], "prompt": i["prompt"], "hits": 0,
                                  "stable": True, "in": ""} for i in items]}
    result["meta"]["from"] = rid
    result["meta"]["clist_edited"] = True
    result["images"] = {
        "a": {"url": url_a, "width": img_a.width, "height": img_a.height, "palette": palette(img_a)},
        "b": {"url": url_b, "width": img_b.width, "height": img_b.height, "palette": palette(img_b)},
    }
    save_result(result)
    return result


@app.post("/api/analyze")
async def analyze(file_a: UploadFile = File(...), file_b: UploadFile = File(...),
                 features: str = Form(default=""), vlm: str = Form(default="0"),
                 mode: str = Form(default="scan")):
    if not file_a or not file_b:
        raise HTTPException(400, "需要两张图片")
    uid = uuid.uuid4().hex[:10]
    ext = lambda n: Path(n or "x.png").suffix.lower() or ".png"
    path_a = UPLOADS / f"{uid}_a{ext(file_a.filename)}"
    path_b = UPLOADS / f"{uid}_b{ext(file_b.filename)}"
    path_a.write_bytes(await file_a.read())
    path_b.write_bytes(await file_b.read())

    try:
        img_a, img_b = load_image(path_a), load_image(path_b)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"图片解析失败：{exc}") from exc

    items = json.loads(features) if features else load_features()
    feats = [Feature(name=i["name"], prompt=i["prompt"], weight=float(i.get("weight", 1)),
                     unique=bool(i.get("unique", True)), note=i.get("note", ""),
                     threshold=float(i.get("threshold", 0.28))) for i in items]

    cfg = load_settings()
    result = analyzer.analyze(img_a, img_b, feats, vlm_enabled=vlm in ("1", "true"),
                              auto=(mode == "auto"), scan=(mode == "scan"),
                              suggest=(mode == "suggest"),
                              struct=bool(cfg["struct_metric"]),
                              tight=bool(cfg.get("tight_parts", True)))
    result["images"] = {
        "a": {"url": f"/uploads/{path_a.name}", "width": img_a.width, "height": img_a.height,
              "palette": palette(img_a)},
        "b": {"url": f"/uploads/{path_b.name}", "width": img_b.width, "height": img_b.height,
              "palette": palette(img_b)},
    }
    save_result(result)
    return result


@app.get("/api/results")
def list_results():
    out = []
    for p in sorted(RESULTS.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = ensure_tracks(json.loads(p.read_text("utf-8")))
        except Exception:
            continue
        o = d.get("overall", {})
        out.append({
            "id": d["id"], "created_at": d.get("created_at"),
            "verdict": o.get("verdict"),
            "score": o.get("score"),
            "similarity": o.get("similarity"),
            "design": o.get("design"),
            "design_verdict": o.get("design_verdict"),
            "trace": o.get("trace"),
            "trace_verdict": o.get("trace_verdict"),
            "mode": d.get("meta", {}).get("mode"),
            "thumb_a": d.get("images", {}).get("a", {}).get("url"),
            "thumb_b": d.get("images", {}).get("b", {}).get("url"),
        })
    return {"items": out[:50]}


@app.get("/api/results/{rid}")
def get_result(rid: str):
    p = RESULTS / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "结果不存在")
    return JSONResponse(ensure_tracks(json.loads(p.read_text("utf-8"))))


@app.post("/api/label")
def label_result(payload: dict):
    rid = payload.get("id")
    label = payload.get("label")
    if label not in ("same", "near", "diff"):
        raise HTTPException(400, "label 必须是 same/near/diff")
    p = RESULTS / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "结果不存在")
    d = json.loads(p.read_text("utf-8"))
    d["label"] = label
    p.write_text(json.dumps(d, ensure_ascii=False), "utf-8")
    entries = [json.loads(line) for line in CALIB_FILE.read_text("utf-8").splitlines()] \
        if CALIB_FILE.exists() else []
    entries = [e for e in entries if e.get("id") != rid]
    entries.append({
        "id": rid, "label": label, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features": [{"name": f["name"], "composite": f.get("composite"),
                      "cos": (f.get("metrics") or {}).get("cos"),
                      "shape_cos": (f.get("metrics") or {}).get("shape_cos"),
                      "color": (f.get("metrics") or {}).get("color"),
                      "patch": (f.get("metrics") or {}).get("patch")}
                     for f in d.get("features", []) if f.get("composite") is not None],
    })
    CALIB_FILE.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries), "utf-8")
    return {"ok": True}


@app.get("/api/calibration")
def calibration():
    if not CALIB_FILE.exists():
        return {"count": 0, "labels": {}, "metrics": {}, "thresholds": {}}
    rows = [json.loads(l) for l in CALIB_FILE.read_text("utf-8").splitlines() if l.strip()]
    labels = {k: sum(1 for r in rows if r["label"] == k) for k in ("same", "near", "diff")}
    metrics = {}
    for key in ("composite", "cos", "shape_cos", "color", "patch"):
        by = {}
        for lab in ("same", "near", "diff"):
            vals = [f[key] for r in rows if r["label"] == lab for f in r.get("features", [])
                    if f.get(key) is not None]
            if vals:
                mean = sum(vals) / len(vals)
                std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
                by[lab] = {"n": len(vals), "mean": round(mean, 4), "std": round(std, 4)}
        metrics[key] = by

    # 阈值建议：在 same vs 其他 上取 Youden J 最大点
    thresholds = {}
    for key in ("composite", "cos"):
        pos = [f[key] for r in rows if r["label"] == "same" for f in r.get("features", [])
               if f.get(key) is not None]
        neg = [f[key] for r in rows if r["label"] != "same" for f in r.get("features", [])
               if f.get(key) is not None]
        if len(pos) >= 5 and len(neg) >= 5:
            best, best_j = 0.5, -1
            for t in [i / 100 for i in range(30, 96)]:
                tpr = sum(1 for v in pos if v >= t) / len(pos)
                fpr = sum(1 for v in neg if v >= t) / len(neg)
                j = tpr - fpr
                if j > best_j:
                    best_j, best = j, t
            thresholds[key] = {"value": round(best, 2), "youden_j": round(best_j, 3),
                               "tpr": round(sum(1 for v in pos if v >= best) / len(pos), 3),
                               "fpr": round(sum(1 for v in neg if v >= best) / len(neg), 3)}
    return {"count": len(rows), "labels": labels, "metrics": metrics, "thresholds": thresholds}


@app.get("/api/export/{rid}")
def export(rid: str, fmt: str = "json"):
    p = RESULTS / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "结果不存在")
    d = ensure_tracks(json.loads(p.read_text("utf-8")))
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["部件", "专属", "权重", "有效权重", "权重说明", "检出A", "检出B", "向量cos",
                    "剪影cos", "局部patch", "颜色", "形状", "SSIM", "哈希", "综合", "稳定性σ",
                    "A色号", "B色号", "色差ΔE", "状态", "备注"])
        for f in d["features"]:
            m = f.get("metrics") or {}
            col = f.get("color") or {}
            w.writerow([f["name"], "是" if f["unique"] else "否", f["weight"],
                        f.get("weight_eff", ""), f.get("weight_note", ""),
                        round(f["a"]["score"], 3) if f.get("a") else 0,
                        round(f["b"]["score"], 3) if f.get("b") else 0,
                        m.get("cos", ""), m.get("shape_cos", ""), m.get("patch", ""), m.get("color", ""),
                        m.get("shape") if m.get("shape") is not None else "",
                        m.get("ssim") if m.get("ssim") is not None else "",
                        m.get("hash", ""), f.get("composite", ""),
                        (m.get("stability") or {}).get("std", ""),
                        (col.get("a") or {}).get("hex", ""), (col.get("b") or {}).get("hex", ""),
                        col.get("delta_e", ""), f["status"], f.get("reject", "")])
        w.writerow([])
        o = d["overall"]

        def _ci(key):
            v = o.get(key)
            return f"{v[0] * 100:.0f}–{v[1] * 100:.0f}" if v else ""

        w.writerow(["综合相似度（旧口径）", o.get("similarity"), "部件加权分", o["score"],
                    "结论", o["verdict"]])
        w.writerow(["设定相似度", o.get("design"), "结论", o.get("design_verdict", ""),
                    "部件设定分", o.get("design_parts", ""), "部件重采样95%区间", _ci("design_ci")])
        w.writerow(["描图相似度", o.get("trace"), "结论", o.get("trace_verdict", ""),
                    "部件描图分", o.get("trace_parts", ""), "部件重采样95%区间", _ci("trace_ci")])
        w.writerow(["结构指标", "启用（形状+SSIM 计入综合分）"
                    if d.get("meta", {}).get("struct_metric")
                    else "关闭（形状/SSIM 不计入综合分，空列即未计算）"])
        return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{rid}.csv"'})
    return JSONResponse(d, headers={"Content-Disposition": f'attachment; filename="{rid}.json"'})


@app.get("/api/export_png/{rid}")
def export_png(rid: str, force: bool = False):
    """把结果渲染成一张 PNG 报告，方便直接发给别人。"""
    from report_png import render

    p = RESULTS / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "结果不存在")
    d = ensure_tracks(json.loads(p.read_text("utf-8")))
    out = DATA / "reports" / f"{rid}.png"
    # 每次导出都重渲染：报告里带双轨分（设定/描图），旧报告 PNG 没有这俩字段
    render(d, {"crops": CROPS, "uploads": UPLOADS}, out)
    # 直接返回字节流：Windows 上 FileResponse 流式读取偶发 Content-Length 不一致
    return Response(out.read_bytes(), media_type="image/png",
                    headers={"Content-Disposition": f'attachment; filename="CharCompare_{rid}.png"'})


@app.get("/api/export_html/{rid}", response_class=HTMLResponse)
def export_html(rid: str):
    p = RESULTS / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "结果不存在")
    d = ensure_tracks(json.loads(p.read_text("utf-8")))
    rows = "".join(
        f"<tr><td>{f['name']}</td><td>{'是' if f['unique'] else '否'}</td>"
        f"<td>{f['weight']}</td><td>{f.get('composite')}</td>"
        f"<td>{(f.get('metrics') or {}).get('cos','-')}</td>"
        f"<td>{(f.get('metrics') or {}).get('shape_cos','-')}</td>"
        f"<td>{(f.get('metrics') or {}).get('color','-')}</td>"
        f"<td>{((f.get('color') or {}).get('a') or {}).get('hex','-')}</td>"
        f"<td>{((f.get('color') or {}).get('b') or {}).get('hex','-')}</td>"
        f"<td>{(f.get('color') or {}).get('delta_e','-')}</td>"
        f"<td>{(f.get('metrics') or {}).get('stability',{}).get('std','-')}</td>"
        f"<td>{f['status']}</td></tr>"
        for f in d["features"])
    o = d["overall"]

    def _ci(key):
        v = o.get(key) or []
        return f"{v[0] * 100:.0f}–{v[1] * 100:.0f}" if len(v) == 2 else ""

    bd_rows = ""
    db = o.get("design_breakdown") or {}
    for p in (db.get("parts") or []):
        bd_rows += (f"<tr><td>设定 · 部件</td><td>{html_lib.escape(p['name'])}</td>"
                    f"<td>{p['weight']}</td><td>{p['share'] * 100:.0f}%</td>"
                    f"<td>{p['score'] * 100:.0f}</td><td>+{p['contrib'] * 100:.1f}</td></tr>")
    df = db.get("full") or {}
    if df:
        bd_rows += (f"<tr><td>设定 · 整图</td><td>局部 patch / 配色</td><td>—</td><td>60%</td>"
                    f"<td>{df.get('score', 0) * 100:.0f}</td>"
                    f"<td>+{(df.get('patch_contrib', 0) + df.get('color_contrib', 0)) * 100:.1f}</td></tr>")
    tb = o.get("trace_breakdown") or {}
    for p in (tb.get("parts") or []):
        bd_rows += (f"<tr><td>描图 · 部件</td><td>{html_lib.escape(p['name'])}</td>"
                    f"<td>{p['weight']}</td><td>{p['share'] * 100:.0f}%</td>"
                    f"<td>{p['score'] * 100:.0f}</td><td>+{p['contrib'] * 100:.1f}</td></tr>")
    tf = tb.get("full") or {}
    if tf:
        bd_rows += (f"<tr><td>描图 · 整图</td><td>整图向量 cos</td><td>—</td><td>55%</td>"
                    f"<td>{tf.get('cos', 0) * 100:.0f}</td><td>+{tf.get('contrib', 0) * 100:.1f}</td></tr>")
    excl = db.get("excluded") or []
    excl_txt = "；".join(f"{html_lib.escape(e['name'])}（{html_lib.escape(e['reason'])}）"
                         for e in excl[:5]) if excl else "无"
    html = f"""<!doctype html><meta charset="utf-8"><title>比对报告 {rid}</title>
<style>body{{font-family:Segoe UI,Microsoft YaHei;background:#0b0d12;color:#e8ecf6;padding:40px}}
h1{{font-size:24px}}h2{{font-size:16px;margin-top:28px}}table{{border-collapse:collapse;width:100%;margin-top:12px}}
th,td{{border:1px solid #2a2f3a;padding:8px 10px;font-size:13px;text-align:left}}
th{{background:#151a24}}.score{{font-size:64px;background:linear-gradient(90deg,#7c5cff,#22d3ee);
-webkit-background-clip:text;color:transparent;font-weight:700}}</style>
<h1>角色部件相似度报告</h1><div class="score">{o.get('design', o.get('similarity', o['score'])):.2f}</div>
<p>设定相似度 · {o.get('design_verdict', o.get('verdict'))}（波动 {_ci("design_ci")}，部件重采样 95%）
· 描图相似度 {o.get('trace', 0):.2f}（{o.get('trace_verdict', '')}，波动 {_ci("trace_ci")}）
· 部件设定分 {o.get('design_parts', 0):.2f} / 部件描图分 {o.get('trace_parts', 0):.2f}
· 旧口径综合 {o.get('similarity', o['score']):.2f}（{o.get('verdict')}）
· 覆盖率 {o['coverage']:.0%} · 结构指标 {"启用" if d.get('meta', {}).get('struct_metric') else "关闭（不计入综合分）"}
· 生成于 {d['created_at']}</p>
<h2>分数从哪来（贡献 = 权重占比 × 分 × 档位权重）</h2>
<table><tr><th>档位</th><th>项</th><th>有效权重</th><th>权重占比</th><th>分</th><th>贡献</th></tr>
{bd_rows}</table>
<p style="color:#8a93a6">未参与计分：{excl_txt}</p>
<h2>部件明细</h2>
<table><tr><th>部件</th><th>专属</th><th>权重</th><th>综合</th><th>向量cos</th><th>剪影cos</th><th>颜色</th><th>A色号</th><th>B色号</th><th>ΔE</th><th>σ</th><th>状态</th></tr>
{rows}</table>
<p style="color:#8a93a6;margin-top:20px">分数为视觉特征统计结果，不能直接用于版权或抄袭判定。</p>"""
    return HTMLResponse(html)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7733)
