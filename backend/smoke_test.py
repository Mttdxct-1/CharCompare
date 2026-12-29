"""冒烟测试：不需要启动服务，直接跑流水线。
用法：
  python smoke_test.py <图A> <图B>            自定义 4 项清单
  python smoke_test.py <图A> <图B> scan       无词扫描（默认模式）
  python smoke_test.py <图A> <图B> auto       通用词库自动识别
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import Analyzer, Feature, load_image  # noqa: E402

if len(sys.argv) < 3:
    print("用法: python smoke_test.py <图A> <图B> [scan|auto]")
    raise SystemExit(1)

mode = (sys.argv[3] if len(sys.argv) > 3 else "custom").lower()
a, b = load_image(sys.argv[1]), load_image(sys.argv[2])
feats = [
    Feature("鲸鱼耳鳍", "whale fin ear", 3.0, True),
    Feature("围裙鲸鱼印花", "whale pattern on apron", 3.2, True),
    Feature("幻蓝领结", "blue gem bow tie", 2.2, True),
    Feature("蓝色长卷发", "long blue curly hair", 0.8, False),
]
t0 = time.time()
struct = (sys.argv[4].lower() in ("1", "true", "on", "struct")) if len(sys.argv) > 4 else False
res = Analyzer(Path("data/crops_test")).analyze(
    a, b, feats, auto=(mode == "auto"), scan=(mode == "scan"), struct=struct)
print("耗时", round(time.time() - t0, 1), "s  mode=", res["meta"]["mode"],
      " segmenter=", res["meta"].get("segmenter"),
      " struct=", res["meta"].get("struct_metric"))
print("总分", res["overall"])
print("分组", res["groups"])
for f in res["features"]:
    m = f["metrics"] or {}
    col = f.get("color") or {}
    ca = (col.get("a") or {}).get("hex")
    cb = (col.get("b") or {}).get("hex")
    print(f'{f["name"]:<22} status={f["status"]:<9} comp={f["composite"]} '
          f'cos={m.get("cos")} patch={m.get("patch")} color={m.get("color")} '
          f'sigma={(m.get("stability") or {}).get("std")} 色号={ca}/{cb} ΔE={col.get("delta_e")}')
