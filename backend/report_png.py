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
"""把一次比对结果渲染成单张 PNG 报告（浅色卡片风，直接可分享）。"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:  # 老结果没存双轨分时，用已存的 metrics 补算（纯函数，只依赖 numpy，不加载模型）
    from pipeline import ensure_tracks
except Exception:  # noqa: BLE001
    def ensure_tracks(result):  # type: ignore
        return result

BG = (239, 242, 247)
CARD = (255, 255, 255)
INK = (23, 28, 40)
SUB = (110, 120, 140)
LINE = (223, 228, 238)
GREY = (238, 241, 246)

W = 1560
PAD = 44
GAP = 20


def font(size: int, bold: bool = False):
    for p in ((r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
              r"C:\Windows\Fonts\msyh.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def heat(p: float):
    v = max(0.0, min(1.0, p or 0.0))
    if v >= 0.75:
        return (244, 63, 94), (251, 146, 60)
    if v >= 0.6:
        return (245, 158, 11), (252, 211, 77)
    if v >= 0.45:
        return (99, 102, 241), (139, 149, 173)
    return (100, 116, 139), (148, 163, 184)


def open_img(p: Path):
    try:
        return Image.open(p).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def fit(img: Image.Image, w: int, h: int):
    canvas = Image.new("RGB", (w, h), GREY)
    if img is None:
        return canvas
    i = img.copy()
    i.thumbnail((w, h), Image.LANCZOS)
    canvas.paste(i, ((w - i.width) // 2, (h - i.height) // 2))
    return canvas


def rounded(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def render(result: dict, roots: dict, out_path: Path):
    result = ensure_tracks(result)
    rid = result["id"]
    o = result["overall"]
    sim = o.get("similarity") if o.get("similarity") is not None else o.get("score", 0)
    design = o.get("design") if o.get("design") is not None else sim
    trace = o.get("trace") if o.get("trace") is not None else sim
    d_ci = o.get("design_ci") or [design, design]
    t_ci = o.get("trace_ci") or [trace, trace]
    scan = (result.get("meta") or {}).get("mode") in ("scan", "manual")

    feats = result.get("features", [])
    paired = [f for f in feats if not f.get("one_side")]
    singles = [f for f in feats if f.get("one_side")]
    # 被面积合理性检查拦下的部件优先露出，别让"标签错位"悄悄沉到底部看不到
    flagged = [f for f in paired if f.get("reject") and not f.get("metrics") and not f.get("gate")]
    rest = [f for f in paired if f not in flagged]
    show = (flagged[:2] + rest[:6])[:6] + (singles[:2] if not scan else [])
    side_note = ""
    if scan and (singles or o.get("one_side_hidden")):
        side_note = (f'另有 {len(singles)} 处只在单侧出现、未参与打分'
                     + (f'；另略去 {o.get("one_side_hidden")} 处面积不足 3% 的碎块' if o.get("one_side_hidden") else ""))
    if (result.get("meta") or {}).get("mode") == "scan" and result.get("clist") and o.get("missing"):
        side_note = (f'模型列了 {len(feats)} 项，计分 {o.get("matched", 0)} 项；'
                     f'另有 {o.get("missing")} 项没计入（没定位到 / 框太大 / 框太小 / 两侧差太多 / 与别的元素框到同一处），详见界面清单')

    # ---- 版面计算
    head_h, img_h = 250, 520
    kpi_h = 122
    bd_h = 236
    cols = 2
    card_w = (W - PAD * 2 - GAP) * 1 // cols
    card_h = 396
    rows = max(1, (len(show) + cols - 1) // cols)
    footer_h = 132
    H = (PAD + head_h + GAP + img_h + GAP + kpi_h + GAP + bd_h + GAP + rows * card_h
         + (rows - 1) * GAP + GAP + footer_h + PAD)

    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    f_title, f_sub = font(40, True), font(19)
    f_num, f_lab = font(112, True), font(19, True)
    f_card, f_body, f_small = font(24, True), font(17), font(15)

    # ---- 标题卡
    rounded(d, (PAD, PAD, W - PAD, PAD + head_h), 24, CARD, LINE)
    d.text((PAD + 34, PAD + 34), "角色部件相似度报告", font=f_title, fill=INK)
    mode_label = {"scan": "无词扫描", "auto": "通用词库", "custom": "自定义清单"}.get(
        (result.get("meta") or {}).get("mode"), "比对")
    d.text((PAD + 36, PAD + 96),
           f'{result.get("created_at","")} · {mode_label} · '
           f'{(result.get("meta") or {}).get("device","").upper()} · '
           f'{(result.get("meta") or {}).get("elapsed_ms",0)} ms · 结果 {rid}',
           font=f_sub, fill=SUB)

    # ---- 双轨分：设定相似度（主）/ 描图相似度
    def _split_verdict(txt: str):
        v = (txt or "").split("（")[0]
        s = (txt or "").split("（")[1].rstrip("）") if "（" in (txt or "") else ""
        return v, s

    x1 = W - PAD - 580
    c1, _ = heat(round(design, 2))       # 配色跟显示的整数分一致，避免"60 分却显示低档颜色"
    d.text((x1, PAD + 20), f"{design * 100:.0f}", font=f_num, fill=c1)
    v1, note1 = _split_verdict(o.get("design_verdict") or o.get("verdict"))
    d.text((x1, PAD + 152), f"设定相似度 · {v1}", font=f_sub, fill=SUB)
    if note1:
        d.text((x1, PAD + 180), note1, font=font(14), fill=(190, 120, 60))
    d.text((x1, PAD + 204), f"波动 {d_ci[0] * 100:.0f}–{d_ci[1] * 100:.0f}（部件重采样 95%）",
           font=font(13), fill=SUB)

    x2 = W - PAD - 270
    c2n, _ = heat(round(trace, 2))
    d.text((x2, PAD + 20), f"{trace * 100:.0f}", font=f_num, fill=c2n)
    v2, _ = _split_verdict(o.get("trace_verdict") or "")
    d.text((x2, PAD + 152), f"描图相似度 · {v2}", font=f_sub, fill=SUB)
    d.text((x2, PAD + 180), f"旧口径综合 {sim * 100:.0f}", font=font(14), fill=SUB)
    d.text((x2, PAD + 204), f"波动 {t_ci[0] * 100:.0f}–{t_ci[1] * 100:.0f}",
           font=font(13), fill=SUB)

    # ---- 两图
    top = PAD + head_h + GAP
    half = (W - PAD * 2 - GAP) // 2
    for side, x in (("a", PAD), ("b", PAD + half + GAP)):
        rounded(d, (x, top, x + half, top + img_h), 22, CARD, LINE)
        url = (result.get("overlay") or {}).get(side)
        path = None
        if url:
            name = url.split("/")[-1]
            path = roots["crops"] / rid / name
        if path is None or not Path(path).exists():
            raw = (result.get("images") or {}).get(side, {}).get("url")
            if raw:
                path = roots["uploads"] / raw.split("/")[-1]
        pic = fit(open_img(Path(path)) if path else None, half - 28, img_h - 62)
        im.paste(pic, (x + 14, top + 14))
        label = f'图 {"A" if side == "a" else "B"} · 部件定位' + (
            f" · {result['images'][side]['width']}×{result['images'][side]['height']}"
            if (result.get("images") or {}).get(side) else "")
        d.text((x + 18, top + img_h - 40), label, font=f_small, fill=SUB)

    # ---- KPI
    listed = (result.get("meta") or {}).get("mode") == "scan" and bool(result.get("clist"))
    top += img_h + GAP
    rounded(d, (PAD, top, W - PAD, top + kpi_h), 22, CARD, LINE)
    kpis = [
        (f'{o.get("design_parts",0)*100:.0f}', "部件设定分"),
        (f'{o.get("trace_parts",0)*100:.0f}', "部件描图分"),
        (str(o.get("matched", 0)), "计分元素数" if listed else "配对部件数"),
        (f'{(result.get("full") or {}).get("cos",0)*100:.0f}', "整图视觉相似"),
        (f'{(result.get("full") or {}).get("color",0)*100:.0f}', "整图配色相似"),
        (f'{o.get("one_side",0)}', "单侧定位" if listed else "单侧独有"),
        (f'{o.get("coverage",0)*100:.0f}%', "检出覆盖率"),
    ]
    step = (W - PAD * 2 - 60) // len(kpis)
    for k, (val, lab) in enumerate(kpis):
        x = PAD + 34 + k * step
        d.text((x, top + 22), str(val), font=font(40, True), fill=INK)
        d.text((x, top + 74), lab, font=f_small, fill=SUB)

    # ---- 分数从哪来（拆解 + 区间）
    top += kpi_h + GAP
    rounded(d, (PAD, top, W - PAD, top + bd_h), 22, CARD, LINE)
    d.text((PAD + 28, top + 16),
           "分数从哪来（每项贡献 = 权重占比 × 档位分 × 档位权重，加起来就是大数字）",
           font=font(19, True), fill=INK)
    legend_ci = "波动 = 部件有放回重采样 2.5%–97.5%"
    d.text((W - PAD - 28 - d.textlength(legend_ci, font=font(13)), top + 20),
           legend_ci, font=font(13), fill=SUB)
    col_w = (W - PAD * 2 - 60 - 26) // 2
    f_b, f_bv = font(13), font(13, True)

    def _bd_items(kind):
        b = o.get(f"{kind}_breakdown") or {}
        parts = b.get("parts") or []
        full_b = b.get("full") or {}
        slots = 6 - (2 if kind == "design" else 1)
        items = [(f"部件 · {p['name'][:12]}", p["contrib"]) for p in parts[:slots]]
        if len(parts) > slots:
            if slots >= 2:
                items = items[:slots - 1]
            items.append((f"其他 {len(parts) - len(items)} 个部件",
                          sum(p["contrib"] for p in parts[len(items):])))
        if kind == "design":
            if full_b:
                items.append(("整图 · 局部 patch", full_b.get("patch_contrib", 0)))
                items.append(("整图 · 配色", full_b.get("color_contrib", 0)))
        elif full_b:
            items.append(("整图 · 向量 cos", full_b.get("contrib", 0)))
        return items[:6]

    for kind, x0, title, score_v, ci in (
            ("design", PAD + 28, "设定相似度", design, d_ci),
            ("trace", PAD + 28 + col_w + 26, "描图相似度", trace, t_ci)):
        items = _bd_items(kind)
        cc, _ = heat(round(score_v, 2))
        dis = (o.get(f"{kind}_breakdown") or {}).get("discount")
        dis_txt = (f" · 已含单侧独有折减 ×{dis['factor']:.2f}" if dis and dis.get("factor", 1) < 0.999 else "")
        d.text((x0, top + 48),
               f"{title} {score_v * 100:.0f}（波动 {ci[0] * 100:.0f}–{ci[1] * 100:.0f}）{dis_txt}",
               font=font(15, True), fill=cc)
        maxv = max([abs(v) for _, v in items] + [1e-6])
        lab_w, val_w = 172, 64
        bar_x = x0 + lab_w
        bar_max = col_w - lab_w - val_w - 10
        for i2, (lab2, val2) in enumerate(items):
            ry = top + 78 + i2 * 24
            d.text((x0, ry), lab2, font=f_b, fill=SUB)
            d.rounded_rectangle((bar_x, ry + 5, bar_x + bar_max, ry + 15), 4, GREY)
            wpx = int(bar_max * min(1.0, abs(val2) / maxv))
            if wpx > 0:
                col_bar = heat(score_v)[0] if val2 >= 0 else (148, 163, 184)
                d.rounded_rectangle((bar_x, ry + 5, bar_x + max(2, wpx), ry + 15), 4, col_bar)
            txt = f"{val2 * 100:+.1f}"
            d.text((x0 + col_w - d.textlength(txt, font=f_bv) - 2, ry), txt, font=f_bv,
                   fill=INK if val2 >= 0 else SUB)

    # ---- 部件卡片
    top += bd_h + GAP
    for k, f in enumerate(show):
        r_, c_ = divmod(k, cols)
        x = PAD + c_ * (card_w + GAP)
        y = top + r_ * (card_h + GAP)
        one = f.get("one_side")
        rounded(d, (x, y, x + card_w, y + card_h), 20, CARD, LINE)

        # 状态点 + 名称
        st, lab = ((244, 63, 94), "高度重合") if (f.get("composite") or 0) >= 0.75 else \
                  ((251, 146, 60), "部分重合") if (f.get("composite") or 0) >= 0.6 else \
                  ((148, 163, 184), "差异明显")
        if one:
            st, lab = (129, 140, 248), "仅单侧出现"
        if f.get("gate"):
            st, lab = (194, 65, 12), "未计入"
        elif f.get("reject") and not f.get("metrics"):
            st, lab = (194, 65, 12), "标签错位"
        d.ellipse((x + 22, y + 24, x + 36, y + 38), fill=st)
        d.text((x + 46, y + 18), f.get("name", ""), font=f_card, fill=INK)
        wv = f.get("weight_eff") if f.get("metrics") else None
        if wv is None:
            wv = f.get("weight")
        tag = f"{lab} · ×{float(wv):g}" if wv is not None else lab
        if f.get("weak"):
            tag += " · 弱配对（颜色近、语义远）"
        d.text((x + card_w - 22 - d.textlength(tag, font=f_small), y + 24), tag, font=f_small, fill=st)

        # 两张裁图（单侧块只画存在的那一侧，占满整行）
        if one:
            sides = [s for s in ("a", "b") if (f.get(s) or {}).get("crop")]
            if len(sides) < 2:
                slots = [(sides[0], x + 20, card_w - 40)] if sides else []
            else:
                pw = (card_w - 40 - 12) // 2
                slots = [("a", x + 20, pw), ("b", x + 20 + pw + 12, pw)]
        else:
            pw = (card_w - 40 - 12) // 2
            slots = [("a", x + 20, pw), ("b", x + 20 + pw + 12, pw)]
        for side, px, pw in slots:
            crop = (f.get(side) or {}).get("crop")
            pic = fit(open_img(roots["crops"].joinpath(*crop.split("/")[2:])) if crop else None, pw, 210)
            rounded(d, (px, y + 62, px + pw, y + 272), 12, GREY)
            im.paste(pic, (px, y + 62))
            d.text((px + 8, y + 238), "A" if side == "a" else "B", font=f_small, fill=(150, 160, 178))

        col = f.get("color") or {}
        ca, cb = (col.get("a") or {}), (col.get("b") or {})
        cx = x + 20
        cy = y + 286
        for side, cc in (("图A", ca), ("图B", cb)):
            if not cc.get("hex"):
                continue
            rgb = tuple(int(cc["hex"][i:i + 2], 16) for i in (1, 3, 5))
            d.rounded_rectangle((cx, cy + 2, cx + 16, cy + 18), 4, rgb, (200, 205, 215))
            d.text((cx + 22, cy), f'{side} {cc["hex"]} {cc.get("name","")}', font=f_small, fill=SUB)
            cx += 250
        if col.get("delta_e") is not None:
            de = col["delta_e"]
            dtxt = f"ΔE {de}"
            dw = d.textlength(dtxt, font=f_small)
            d.rounded_rectangle((x + card_w - 24 - dw - 16, cy, x + card_w - 24, cy + 22), 8,
                                (243, 237, 255) if de < 20 else (255, 241, 235))
            d.text((x + card_w - 24 - dw - 8, cy + 2), dtxt, font=f_small,
                   fill=(109, 40, 217) if de < 20 else (194, 65, 12))

        # 指标条（未计入的把关项不画指标：留着 metrics 只是诊断用，画出来会被当成"计了 0 分"）
        m = f.get("metrics") or {}
        if m.get("cos") is not None and not f.get("gate"):
            rows_kv = [("cos", m.get("cos")), ("剪影", m.get("shape_cos")), ("patch", m.get("patch")),
                       ("配色", m.get("color")), ("形状", m.get("shape")), ("SSIM", m.get("ssim")),
                       ("设定", f.get("design")), ("综合", f.get("composite"))]
            rows_kv = [(a, b) for a, b in rows_kv if b is not None]
            bw = (card_w - 40) // max(1, len(rows_kv))
            for i2, (lab2, val2) in enumerate(rows_kv):
                bx = x + 20 + i2 * bw
                by = y + 326
                d.text((bx, by), lab2, font=font(13), fill=SUB)
                d.rounded_rectangle((bx, by + 22, bx + bw - 16, by + 30), 4, GREY)
                c1b, c2b = heat(val2)
                fill_w = int((bw - 16) * max(0.0, min(1.0, val2)))
                if fill_w > 0:
                    d.rounded_rectangle((bx, by + 22, bx + fill_w, by + 30), 4, c1b)
                d.text((bx + bw - 16 - d.textlength(f"{val2*100:.0f}", font=font(12)), by + 34),
                       f"{val2*100:.0f}", font=font(12), fill=SUB)
        else:
            if f.get("reject"):
                txt = f["reject"]
                d.text((x + 20, y + 306), "未计入本次统计：", font=f_small, fill=(194, 65, 12))
                for li, seg in enumerate([txt[i:i + 26] for i in range(0, len(txt), 26)][:3]):
                    d.text((x + 20, y + 332 + li * 22), seg, font=font(14), fill=SUB)
            else:
                side = one or "a"
                cc = (f.get(side) or {})
                d.text((x + 20, y + 320),
                       f'只在{"图 A" if side == "a" else "图 B"} 切出，另一张没有对应区域 · '
                       f'框占比 {(cc.get("area_ratio", 0) or 0) * 100:.0f}%',
                       font=f_small, fill=SUB)

    # ---- 脚注
    top = H - PAD - footer_h
    struct_on = bool((result.get("meta") or {}).get("struct_metric"))
    if not struct_on:
        foot_lines = [
            "双轨口径：设定相似度 = 0.40·部件设定加权 + 0.60·整图设定分（patch 0.5 + 配色 0.5）；"
            "部件设定分 = (0.25·cos + 0.30·剪影cos + 0.15·patch + 0.08·配色)÷0.78，不含形状/哈希。",
            "描图相似度 = 0.55·整图cos + 0.45·部件描图加权；部件描图分 = (0.10·形状 + 0.12·哈希)÷0.22（同姿势同轮廓）；"
            "旧口径综合仍保留在 JSON / 历史。SSIM 本次已关闭。",
        ]
    else:
        foot_lines = [
            "双轨口径：设定相似度 = 0.40·部件设定加权 + 0.60·整图设定分（patch 0.5 + 配色 0.5）；"
            "部件设定分 = (0.25·cos + 0.30·剪影cos + 0.15·patch + 0.08·配色)÷0.78。",
            "描图相似度 = 0.55·整图cos + 0.45·部件描图加权；部件描图分 = (0.10·形状 + 0.12·哈希 + 0.15·SSIM)÷0.37；"
            "旧口径综合仍保留在 JSON / 历史。",
        ]
    d.text((PAD + 6, top + 6), foot_lines[0], font=f_small, fill=SUB)
    d.text((PAD + 6, top + 28), foot_lines[1], font=f_small, fill=SUB)
    if side_note:
        d.text((PAD + 6, top + 56), side_note, font=f_small, fill=(120, 130, 150))
        d.text((PAD + 6, top + 82),
               "分数是视觉证据的统计，不能直接用于版权或抄袭判定。",
               font=f_small, fill=SUB)
    else:
        d.text((PAD + 6, top + 60),
               "分数是视觉证据的统计，不能直接用于版权或抄袭判定。",
               font=f_small, fill=SUB)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "PNG", optimize=True)
    return out_path


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent
    rid = sys.argv[1]
    res = json.loads((root / "data" / "results" / f"{rid}.json").read_text("utf-8"))
    p = render(res, {"crops": root / "data" / "crops", "uploads": root / "data" / "uploads"},
               root / "data" / "reports" / f"{rid}.png")
    print(p)
