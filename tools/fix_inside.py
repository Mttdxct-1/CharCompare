import re, pathlib
p = pathlib.Path(r"F:\CharCompare\backend\pipeline.py")
s = p.read_text(encoding="utf-8")
pat = re.compile(r"[ \t]*inside = np\.logical_and\(\n[ \t]*a,\n[ \t]*np\.zeros_like\(a, dtype=bool\)\n[ \t]*\)\n")
n = len(pat.findall(s))
p.write_text(pat.sub("", s), encoding="utf-8")
print("removed", n)
