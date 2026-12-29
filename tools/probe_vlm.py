"""看 VLM 到底回了什么：造两张零件图册，直接打 raw response。"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from PIL import Image  # noqa: E402

import vlm  # noqa: E402

# 用真实结果里的候选裁图造图册（不加载模型）
rid = sys.argv[1] if len(sys.argv) > 1 else "5ba6cf396a8d"
crop_root = Path(r"F:\CharCompare\data\crops") / rid


def fake_parts(tag: str, n: int, offset: int = 0):
    out = []
    for k in range(n):
        f = crop_root / f"cand_{tag}{k}.png"
        if not f.exists():
            continue
        out.append({"crop": Image.open(f), "name": f"{tag}{k}"})
    return out


pa = fake_parts("a", 9)
pb = fake_parts("b", 7)
print("A 块:", len(pa), "B 块:", len(pb))

sheet_a = vlm.build_sheet(pa, "A")
sheet_b = vlm.build_sheet(pb, "B")
sheet_a.save(r"F:\CharCompare\docs\sheet_a.png")
sheet_b.save(r"F:\CharCompare\docs\sheet_b.png")

body = {
    "model": vlm.MODEL,
    "prompt": vlm.PROMPT,
    "images": [vlm._b64(sheet_a), vlm._b64(sheet_b)],
    "stream": False,
    "options": {"temperature": 0.1, "num_ctx": 4096},
}
req = urllib.request.Request(f"{vlm.OLLAMA}/api/generate", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=300) as r:
    raw = json.loads(r.read().decode())
text = raw.get("response", "")
print("=== 模型原始回答 ===")
print(text[:1500])
print("=== 解析结果 ===")
print(vlm._extract_json(text))
