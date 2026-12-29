# -*- coding: utf-8 -*-
"""端到端跑指定模式并存结果，用来做改权重前后的对照。

用法：.venv\\Scripts\\python.exe tools\\run_modes.py scan custom suggest
"""
import json
import sys
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(r"F:\CharCompare")
A = ROOT / "data" / "uploads" / "88e29aa07f_a.png"
B = ROOT / "data" / "whale_song_white.png"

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


def post(mode, out_name):
    boundary = uuid.uuid4().hex
    parts = []

    def field(name, val):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                     .encode() + str(val).encode("utf-8") + b"\r\n")

    def file(name, path):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                     f'filename="{path.name}"\r\nContent-Type: image/png\r\n\r\n'.encode()
                     + path.read_bytes() + b"\r\n")

    field("mode", mode)
    if mode == "custom":
        field("features", json.dumps(DEFAULT_FEATURES, ensure_ascii=False))
    file("file_a", A)
    file("file_b", B)
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request("http://127.0.0.1:7733/api/analyze", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read().decode("utf-8"))
    (ROOT / "data" / out_name).write_text(json.dumps(res, ensure_ascii=False), "utf-8")
    o = res["overall"]
    print(f"\n=== {mode} -> {res['id']}  ({out_name}) ===")
    print(f"总相似度 {o.get('similarity', 0):.4f} | 部件加权 {o.get('score', 0):.4f} | 覆盖 "
          f"{o.get('coverage', 0):.3f} | {o.get('verdict')} | 耗时 {res['meta'].get('elapsed_ms')}ms")
    for f in res.get("features", []):
        m = f.get("metrics") or {}
        if f.get("composite") is None or f.get("status") == "missing":
            da = (f.get("a") or {}).get("detected")
            db = (f.get("b") or {}).get("detected")
            ar_a = (f.get("a") or {}).get("area_ratio")
            ar_b = (f.get("b") or {}).get("area_ratio")
            print(f"  {f['name']:<16} {f['status']:<8} A检出={da}({ar_a}) B检出={db}({ar_b}) "
                  f"reject={f.get('reject')}")
            continue
        print(f"  {f['name']:<16} comp={f['composite']:.3f} status={f['status']:<7} "
              f"A框={f['a'].get('area_ratio')} B框={f['b'].get('area_ratio')} "
              f"cos={m.get('cos')} 剪影={m.get('shape_cos')} patch={m.get('patch')} "
              f"配色={m.get('color')} 形状={m.get('shape')} hash={m.get('hash')}")
    vm = res.get("meta", {}).get("vlm")
    if vm:
        print("  vlm:", vm)
    for c in (res.get("clist") or {}).get("items", []):
        print(f"    - {c['name']} [{c.get('in')}] hits={c.get('hits')} {c.get('prompt')}")
    return res


if __name__ == "__main__":
    modes = sys.argv[1:] or ["scan", "custom", "suggest"]
    for md in modes:
        post(md, f"run_{md}_v2.json")
