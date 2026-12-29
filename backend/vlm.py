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
"""让本地视觉模型"看两张图，自己列清单"。

模型只做一件事：看完整的两张角色立绘，自己列出一份特征清单（中文名 + 英文检测词）。
框、检测、配对、打分全部交给项目里已经跑通的那套清单内核（GroundingDINO + DINOv2），
不让 3B 模型去画框、也不给它任何预设词表。

模型走 ollama（默认 qwen2.5vl:3b），地址与模型名可用环境变量改。
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image, ImageDraw, ImageFont

OLLAMA = os.environ.get("CC_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("CC_VLM_MODEL", "qwen2.5vl:3b")
CELL = 200
COLS = 3
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"

PROMPT = (
    "这是两张角色立绘被自动切成的零件图册。图1 是角色 A 的零件，图2 是角色 B 的零件，"
    "每一小格左上角有编号（A1、A2… 和 B1、B2…）。\n"
    "请逐个说出每格里是什么部件，然后只输出一个 JSON 数组，不要任何解释和多余文字：\n"
    '[{"id":"A1","name":"<名称>"},{"id":"B3","name":"<名称>"}]\n'
    "要求：\n"
    "1) name 用 2-6 个汉字，尽量具体，例如 鲸鱼耳鳍 / 鲸鱼尾巴 / 蓝宝石领结 / 围裙鲸鱼印花 / "
    "女仆围裙 / 蓝色长卷发 / 呆毛 / 女仆帽 / 发箍 / 披风 / 裙摆 / 蝴蝶结 / 兽耳 / 手套 / 鞋；\n"
    "2) 看不清、只是空白、背景或文字时，name 填 \"未知\"；\n"
    "3) 每格都要有一条，不要漏，也不要编造不存在的编号。"
)

# 单格问法：一次只给一块裁图，模型不用去对齐编号
NAME_PROMPT = (
    "这是一张二次元角色立绘里被自动切出来的一块局部（灰底是填充的空白，不是画面内容）。\n"
    "它最像什么部件或物件？只回答一个 2-6 个字的名称，不要解释、不要句子、不要标点。\n"
    "若它只是空白、背景、文字或完全看不出，就回答：未知"
)

# 第一步：让模型自由描述两张图（刻意不列"按部位扫"的提纲——3b 会照抄提纲、把两图说成一样）。
DESC_PROMPT = (
    "图里并排是两个二次元角色：左边 A，右边 B。\n"
    "请分别把 A 和 B 的样子仔细描述一遍，尽量具体：头发什么颜色、穿什么、身上戴了什么、"
    "衣服上有什么图案、身后有什么、和普通人不一样的地方在哪。\n"
    "每个角色写 80-150 字，不要客套，直接描述。"
)

# 第二步：把描述整理成清单（纯文本活，不给图）。给图反而会让它每轮看到的细节不一样。
TO_LIST_PROMPT = (
    "下面是一位比对工具收到的、对两个角色 A 和 B 外观的描述。\n"
    "请把描述里提到的、能拿来比对的实物逐一提取出来：头发和发型、头饰、衣服、衣服上的图案/纹样、"
    "配饰、鞋、身后或身旁的东西（尾巴、翅膀、武器、道具）——凡是描述里点到的具体东西都要，"
    "不管大小、不管显不显眼。\n"
    "每条写三样：\n"
    "1) name：2-6 个汉字的中文叫法（用描述里的词，别编描述里没提的）；\n"
    "2) prompt：给英文目标检测模型用的英文词，给 2-3 个同义说法、用 | 隔开（例：\"ribbon | bow\"），只写英文；\n"
    "3) in：这个东西出现在哪个角色身上——\"A\"、\"B\" 或 \"AB\"（两段描述都提到才写 AB）。\n"
    "同一件东西只写一条，最多 14 条。只输出 JSON 数组，不要解释：\n"
    '[{"name":"<中文名>","prompt":"<english>","in":"AB"}]\n\n'
    "描述如下：\n<DESC>"
)

# 一次性问法（保留作对照：3b 直接让它列清单会大量脑补）
LIST_PROMPT = (
    "图里并排是两个二次元角色：左边 A，右边 B（图上分别标了 A、B）。\n"
    "请你先自己看一遍这两张图，再列一份「特征清单」——后面会拿这份清单去两张图里逐一找同一个部件做比对，"
    "所以每一条都得是图上真实看得见、有辨识度的设计细节"
    "（特殊的部位、头饰、饰物、纹样、衣服上的图案、随身物、特别的发型……）。\n"
    "不要写「人物」「衣服」「头发」这种笼统的词；同一个东西只写一条。\n"
    "要求：\n"
    "1) 5-10 条，越独特越靠前；\n"
    "2) 每条写两样：name 是 2-6 个汉字的中文叫法；prompt 是英文检测词，同义词用 | 隔开，只写英文；\n"
    "3) 只输出一个 JSON 数组，不要解释和多余文字：\n"
    '[{"name":"<中文名>","prompt":"<english>"}]'
)


def _font(size: int = 22):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _cover(crop: Image.Image, size: int) -> Image.Image:
    w, h = crop.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (size, size), (222, 222, 226))
    s = min(size / w, size / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    out = Image.new("RGB", (size, size), (222, 222, 226))
    out.paste(crop.convert("RGB").resize((nw, nh), Image.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
    return out


def build_sheet(parts: list[dict], tag: str, cols: int = COLS) -> Image.Image:
    """把一侧的零件排成带编号的图册，编号顺序与 parts 下标一致（tag1、tag2…）。"""
    if not parts:
        return Image.new("RGB", (CELL, CELL), (255, 255, 255))
    rows = (len(parts) + cols - 1) // cols
    pad, label = 6, 26
    sheet = Image.new("RGB", (cols * (CELL + pad) + pad, rows * (CELL + pad + label) + pad),
                      (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f = _font(22)
    for k, p in enumerate(parts):
        r, c = divmod(k, cols)
        x = pad + c * (CELL + pad)
        y = pad + r * (CELL + pad + label)
        sheet.paste(_cover(p["crop"], CELL), (x, y + label))
        d.text((x + 3, y + 2), f"{tag}{k + 1}", fill=(20, 20, 24), font=f)
        d.rectangle([x, y + label, x + CELL, y + label + CELL], outline=(200, 200, 208))
    return sheet


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _extract_json(text: str) -> list:
    """从模型的啰嗦回答里抠出 JSON 数组。"""
    for m in re.finditer(r"\[[\s\S]*?\]", text):
        seg = m.group(0)
        for cand in (seg, re.sub(r",\s*([\]}])", r"\1", seg)):
            try:
                data = json.loads(cand)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(data, list):
                return data
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            data = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0)))
            if isinstance(data, dict):
                for key in ("items", "parts", "list", "result"):
                    if isinstance(data.get(key), list):
                        return data[key]
        except Exception:  # noqa: BLE001
            pass
    return []


def _post(prompt: str, images: list[str], timeout: int, temperature: float = 0.1) -> str:
    body = {
        "model": MODEL,
        "prompt": prompt,
        "images": images,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        f"{OLLAMA}/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (json.loads(r.read().decode()).get("response") or "").strip()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode()[:300]
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def _clean_name(text: str) -> str:
    """模型爱啰嗦，抠出最像名字的那一小段。"""
    if not text:
        return ""
    line = text.strip().splitlines()[0]
    line = re.split(r"[，。,.：:；;！!？?（(、\s]", line)[0]
    line = re.sub(r"^(这是|一个|一块|图中|画面里|应该是|看起来像)*", "", line)
    line = re.sub(r"(的一部分|局部|部件|区域)$", "", line)
    line = line.strip(" \"'“”‘’「」【】[]")
    if not line or len(line) > 8:
        return ""
    if any(k in line for k in ("未知", "无法", "看不出", "空白", "背景", "文字")):
        return ""
    return line[:8]


def name_one(crop: Image.Image, timeout: int = 120) -> str:
    return _clean_name(_post(NAME_PROMPT, [_b64(_cover(crop, 384))], timeout))


def name_parts(parts_a: list[dict], parts_b: list[dict], timeout: int = 120):
    """逐块问名字（一次一块，模型不用对齐编号），返回 ({"A1": "鲸鱼尾巴", ...}, 错误信息)。"""
    jobs: list[tuple[str, dict]] = []
    for side, parts in (("a", parts_a), ("b", parts_b)):
        for k, p in enumerate(parts):
            jobs.append((f"{side.upper()}{k + 1}", p))
    if not jobs:
        return {}, "没有可命名的零件"

    out: dict[str, str] = {}
    errs: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(name_one, p["crop"], timeout): key for key, p in jobs}
        for f in as_completed(futs):
            key = futs[f]
            try:
                nm = f.result()
            except Exception as exc:  # noqa: BLE001
                errs.append(str(exc))
                continue
            if nm:
                out[key] = nm
    err = ""
    if not out:
        err = errs[0] if errs else "模型没给出可用的名称"
    return out, err


def build_pair_sheet(img_a: Image.Image, img_b: Image.Image,
                     cell: int = 640, tag_h: int = 40) -> Image.Image:
    """把两张立绘并排拼成一张图，左上角各标 A / B，让模型能分清左右是谁。"""
    a = img_a.convert("RGB")
    b = img_b.convert("RGB")
    for im in (a, b):
        im.thumbnail((cell, cell), Image.LANCZOS)
    gap = 24
    w = a.width + b.width + gap * 3
    h = max(a.height, b.height) + tag_h + gap * 2
    sheet = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f = _font(32)
    xa = gap
    xb = gap * 2 + a.width
    d.text((xa, 6), "A", fill=(20, 20, 24), font=f)
    d.text((xb, 6), "B", fill=(20, 20, 24), font=f)
    sheet.paste(a, (xa, tag_h + gap // 2))
    sheet.paste(b, (xb, tag_h + gap // 2))
    return sheet


def _clean_side(raw) -> str:
    """把模型写的 in 字段规整成 "A" / "B" / "AB" / ""。"""
    s = str(raw or "").strip().upper().replace(" ", "")
    if not s:
        return ""
    if s in ("AB", "BA", "BOTH", "ALL", "A+B", "A,B", "A/B", "都", "都有"):
        return "AB"
    has_a, has_b = "A" in s, "B" in s
    if has_a and has_b:
        return "AB"
    if has_a:
        return "A"
    if has_b:
        return "B"
    return ""


def _clean_item(raw) -> dict | None:
    """把模型吐的一条整理成 {"name","prompt","side"}；不合格的返回 None。"""
    side = ""
    if isinstance(raw, dict):
        name = str(raw.get("name") or raw.get("中文") or "").strip()
        prompt = str(raw.get("prompt") or raw.get("en") or raw.get("英文") or "").strip()
        side = _clean_side(raw.get("in") or raw.get("side") or raw.get("img")
                           or raw.get("which") or raw.get("图") or "")
    elif isinstance(raw, str):
        name, prompt = raw.strip(), ""
    else:
        return None
    name = re.sub(r"[，。,.：:；;！!？?（(）)\[\]【】「」\"'“”‘’\s]", "", name)
    if not (2 <= len(name) <= 8):
        return None
    if any(k in name for k in ("未知", "无法", "看不出", "空白", "背景", "文字")):
        return None
    prompt = re.sub(r"[\u4e00-\u9fff，。、；：（）()【】「」]+", " ", prompt)
    prompt = re.sub(r"\s+", " ", prompt).strip(" |")
    return {"name": name, "prompt": prompt, "side": side}


def _parse_list(text: str) -> list[dict]:
    out, seen = [], set()
    for raw in _extract_json(text):
        it = _clean_item(raw)
        if not it or it["name"] in seen:
            continue
        seen.add(it["name"])
        out.append(it)
    return out


_COLOR_WORDS = {
    "blue", "white", "black", "red", "gold", "golden", "silver", "gray", "grey", "pink",
    "purple", "green", "yellow", "orange", "brown", "light", "dark", "deep", "pale",
    "a", "an", "the", "of", "and", "on", "with", "in", "to", "at", "for", "small", "big",
    "long", "short", "style", "pattern",
}
_COLOR_ZH = re.compile(r"(深|浅|亮|暗|大|小|长|短)?[红橙黄绿青蓝紫黑白灰金银棕粉]+色?")


def _norm_name(name: str) -> str:
    s = _COLOR_ZH.sub("", name).replace("的", "").strip()
    return s or name


def _tokens(prompt: str) -> set:
    words = re.findall(r"[a-z]+", (prompt or "").lower())
    return {w for w in words if w not in _COLOR_WORDS and len(w) > 1}


def _same_thing(a: dict, b: dict) -> bool:
    """两条清单说的是不是同一个东西：中文名去颜色词后相近，或英文词高度重叠。"""
    import difflib
    na, nb = _norm_name(a["name"]), _norm_name(b["name"])
    if na == nb:
        return True
    if difflib.SequenceMatcher(None, na, nb).ratio() >= 0.72:
        return True
    ta, tb = a.get("_tok") or set(), b.get("_tok") or set()
    if ta and tb:
        inter = len(ta & tb)
        union = len(ta | tb)
        if union and (inter / union >= 0.5 or (inter == min(len(ta), len(tb)) and min(len(ta), len(tb)) >= 1
                                               and max(len(ta), len(tb)) <= 2)):
            return True
    return False


def _merge_prompts(a: str, b: str, max_syn: int = 5) -> str:
    """合并两轮的英文检测词（去重，保持先后顺序，最多 max_syn 个同义词）。"""
    parts = [p.strip() for p in (a or "").split("|") if p.strip()]
    for p in (b or "").split("|"):
        p = p.strip()
        if p and all(p.lower() != x.lower() for x in parts):
            parts.append(p)
    return " | ".join(parts[:max_syn])


def list_features(img_a: Image.Image, img_b: Image.Image, rounds: int = 3,
                  max_items: int = 12, timeout: int = 240):
    """模型看两张整图，自己列一份"该查哪些元素"的清单。

    两步：① 让它自由描述这两张图（不加任何部位提纲）；② 把描述整理成 name + 英文同义词 + 出现在哪张图。
    同一组图问 rounds 遍（温度 0.1），跨轮把同一个东西（"蓝色尾巴"/"蓝色的鱼尾"）归成一条并计票。
    票数只用于排序与标注，**不再当门槛**——能不能进打分由检测器在两图都框出来决定。

    返回 (items, info)。items = [{"name","prompt","hits","stable","in"}]，
    in ∈ {"A","B","AB",""}，表示模型说它出现在哪张图（只作提示，最终以检测器为准）。
    """
    sheet = build_pair_sheet(img_a, img_b)
    b64 = _b64(sheet)
    runs, errs, descs = [], [], []
    for _ in range(max(1, rounds)):
        try:
            desc = _post(DESC_PROMPT, [b64], timeout, temperature=0.1)
            descs.append(desc)
            txt = _post(TO_LIST_PROMPT.replace("<DESC>", desc), [], timeout, temperature=0.1)
            runs.append(_parse_list(txt))
        except Exception as exc:  # noqa: BLE001
            errs.append(str(exc))
            runs.append([])

    clusters: list[dict] = []
    for ri, run in enumerate(runs):
        for it in run:
            probe = {"name": it["name"], "prompt": it["prompt"], "_tok": _tokens(it["prompt"])}
            hit = next((c for c in clusters if _same_thing(c, probe)), None)
            if hit is None:
                clusters.append({"name": it["name"], "prompt": it["prompt"],
                                 "_tok": probe["_tok"], "hits": 0, "_runs": set(),
                                 "_sides": set()})
                hit = clusters[-1]
            if ri not in hit["_runs"]:
                hit["_runs"].add(ri)
                hit["hits"] += 1
            hit["prompt"] = _merge_prompts(hit.get("prompt", ""), it["prompt"])
            sd = it.get("side") or ""
            if sd == "AB":
                hit["_sides"].update(("A", "B"))
            elif sd in ("A", "B"):
                hit["_sides"].add(sd)
    items = clusters
    need = max(2, len(runs) - 1)      # 三遍里至少两遍都提到 → 标"稳定"（只作排序/标注）
    for it in items:
        it["stable"] = it["hits"] >= need
        sides = it.pop("_sides")
        it["in"] = ("AB" if "A" in sides and "B" in sides
                    else "A" if "A" in sides else "B" if "B" in sides else "")
        it.pop("_tok", None)
        it.pop("_runs", None)
    items.sort(key=lambda x: (not x["stable"], -x["hits"]))
    items = items[:max_items]
    err = ""
    if not items:
        err = errs[0] if errs else "模型没列出可用条目"
    return items, {"rounds": len(runs), "raw_sizes": [len(r) for r in runs],
                   "descs": descs, "error": err}


def available() -> tuple[bool, str]:
    """本地有没有这个模型。"""
    try:
        req = urllib.request.Request(f"{OLLAMA}/api/tags")
        with urllib.request.urlopen(req, timeout=6) as r:
            tags = json.loads(r.read().decode())
        names = [m.get("name", "") for m in tags.get("models", [])]
        if any(n == MODEL or n.startswith(MODEL.split(":")[0]) for n in names):
            return True, ""
        return False, f"本地没有 {MODEL}（已装：{'、'.join(names) or '无'}）"
    except Exception as exc:  # noqa: BLE001
        return False, f"ollama 没响应：{exc}"
