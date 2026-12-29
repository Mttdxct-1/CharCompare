"""按指定的一对框重算，验证 /api/recompute 与"自己挑两块"的链路。

用法：.venv\\Scripts\\python.exe tools\\probe_recompute.py <rid> x0 y0 x1 y1 X0 Y0 X1 Y1
坐标是 0–1 归一化。
"""
import json
import sys
import urllib.request

rid = sys.argv[1]
nums = [float(v) for v in sys.argv[2:10]]
box_a, box_b = nums[:4], nums[4:]

body = json.dumps({"rid": rid, "boxes": {"a": [box_a], "b": [box_b]}}).encode()
req = urllib.request.Request("http://127.0.0.1:7733/api/recompute", data=body,
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=240) as r:
    out = json.loads(r.read().decode())

print("new rid:", out["id"], "mode:", out["meta"]["mode"], "features:", len(out["features"]))
for f in out["features"]:
    m = f.get("metrics") or {}
    print(f'  {f["name"]:<26} comp={f.get("composite")} cos={m.get("cos")} '
          f'color={m.get("color")} shape={m.get("shape")} '
          f'a={f["a"].get("area_ratio")} b={f["b"].get("area_ratio")}')
print("总分:", out["overall"]["similarity"], "覆盖:", out["overall"]["coverage"])
