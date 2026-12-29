import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
print("rid", d["id"], "sim", round(d["overall"]["similarity"], 3), "score", round(d["overall"]["score"], 3))
print("matched", d["overall"].get("matched"), "one_side", d["overall"].get("one_side"),
      "missing", d["overall"].get("missing"), "cov", d["overall"].get("coverage"))
for f in d["features"]:
    m = f.get("metrics") or {}
    print("%-9s comp=%-6s st=%-8s w=%-5s area=%.3f/%.3f shape=%s cos=%s patch=%s color=%s rej=%s"
          % (f["name"], f["composite"], f["status"], f.get("weight_eff"),
             f["a"].get("area_ratio") or 0, f["b"].get("area_ratio") or 0,
             m.get("shape"), m.get("cos"), m.get("patch"), m.get("color"), f["reject"][:40]))
