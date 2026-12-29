/* CharCompare — 角色部件相似度比对工具
 * Copyright (C) 2026 CharCompare authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

const state = {
  fileA: null, fileB: null,
  features: [],
  enabled: new Set(),
  mode: "scan",
  last: null,
  loading: false,
  struct: false,
};

/* ---------------- 外观（主题 / 配色，默认跟随系统） ---------------- */
const APPEAR = {
  theme: localStorage.getItem("cc.theme") || "auto",
  accent: localStorage.getItem("cc.accent") || "violet",
};

function applyAppearance() {
  const root = document.documentElement;
  const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const resolved = APPEAR.theme === "auto" ? (dark ? "dark" : "light") : APPEAR.theme;
  root.dataset.theme = resolved;
  root.dataset.accent = APPEAR.accent;
  $$("#themeSeg button").forEach(b => b.classList.toggle("on", b.dataset.theme === APPEAR.theme));
  $$("#accents button").forEach(b => b.classList.toggle("on", b.dataset.accent === APPEAR.accent));
  if (state.result && state.result.features) {
    const ov = state.result.overall || {};
    try { drawRadar(state.result.features, ov.design ?? ov.similarity ?? ov.score); } catch (_) {}
  }
}

$("#themeSeg").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  APPEAR.theme = b.dataset.theme;
  localStorage.setItem("cc.theme", APPEAR.theme);
  applyAppearance();
});

$("#accents").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  APPEAR.accent = b.dataset.accent;
  localStorage.setItem("cc.accent", APPEAR.accent);
  applyAppearance();
});

$("#btnAppearance").onclick = e => {
  e.stopPropagation();
  $("#appearancePop").classList.toggle("open");
};
document.addEventListener("click", e => {
  if (!e.target.closest(".appearance")) $("#appearancePop").classList.remove("open");
});
window.matchMedia("(prefers-color-scheme: dark)")
  .addEventListener("change", () => APPEAR.theme === "auto" && applyAppearance());
applyAppearance();

const toast = (msg) => {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 2600);
};

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.status + "";
    try { const j = await res.json(); msg = j.detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

/* ---------------- tabs ---------------- */
function goTab(name) {
  $$("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  $$("main.view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
  if (name === "history") loadHistory();
  if (name === "calib") { loadSettings(); loadCalib(); }
  if (name === "library") renderEditor();
}
$$("#tabs button").forEach(btn => btn.onclick = () => goTab(btn.dataset.view));

/* ---------------- 指标偏好（结构开关） ---------------- */
async function loadSettings() {
  try {
    const s = await api("/api/settings");
    state.struct = !!s.struct_metric;
    state.tight = s.tight_parts === true;
    const chk = $("#chkStruct");
    if (chk) chk.checked = state.struct;
    const lab = $("#structState");
    if (lab) lab.textContent = state.struct
      ? "当前：已启用（只建议用于姿态基本一致的图）"
      : "当前：已关闭（推荐二次元立绘）";
    const ct = $("#chkTight");
    if (ct) ct.checked = state.tight;
    const lt = $("#tightState");
    if (lt) lt.textContent = state.tight
      ? "当前：已开启（框占比 >12% 才收窄）"
      : "当前：已关闭（框偏松时会拉低形状/配色分）";
  } catch (_) {}
}

function bindTightSwitch() {
  const chk = $("#chkTight");
  if (!chk) return;
  chk.onchange = async () => {
    state.tight = chk.checked;
    const lab = $("#tightState");
    if (lab) lab.textContent = chk.checked
      ? "当前：已开启（框占比 >12% 才收窄）"
      : "当前：已关闭（框偏松时会拉低形状/配色分）";
    try {
      await api("/api/settings", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({tight_parts: chk.checked}),
      });
      toast(chk.checked ? "已启用框内精细收窄，下次比对生效" : "已关闭框内收窄，下次比对更快");
    } catch (e) {
      chk.checked = state.tight = !chk.checked;
      toast("保存失败：" + e.message);
    }
  };
}
bindTightSwitch();

function bindStructSwitch() {
  const chk = $("#chkStruct");
  if (!chk) return;
  chk.onchange = async () => {
    state.struct = chk.checked;
    const lab = $("#structState");
    if (lab) lab.textContent = chk.checked
      ? "当前：已启用（只建议用于姿态基本一致的图）"
      : "当前：已关闭（推荐二次元立绘）";
    try {
      await api("/api/settings", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({struct_metric: chk.checked}),
      });
      toast(chk.checked ? "已启用结构指标，下次比对生效" : "已关闭结构指标，下次比对生效");
    } catch (e) {
      chk.checked = state.struct = !chk.checked;
      toast("保存失败：" + e.message);
    }
  };
}
bindStructSwitch();

/* ---------------- 比对模式 ---------------- */
function applyMode() {
  const scan = state.mode === "scan";
  const auto = state.mode === "auto";
  $$("#modeSeg button").forEach(x => x.classList.toggle("on", x.dataset.mode === state.mode));
  $("#chips").style.display = scan || auto ? "none" : "";
  $("#scanHint").style.display = scan ? "" : "none";
  $("#autoHint").style.display = auto ? "" : "none";
  $("#chipSummary").style.display = scan || auto ? "none" : "";
  $("#btnToLibrary").style.display = scan ? "none" : "";
  if (state.mode === "custom") renderChips();
}
$("#modeSeg").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  state.mode = b.dataset.mode;
  applyMode();
});
$("#btnToLibrary").onclick = () => goTab("library");

/* ---------------- 状态 ---------------- */
async function loadStatus() {
  try {
    const s = await api("/api/status");
    const el = $("#status");
    el.innerHTML = `<span class="dot"></span><span>${s.device === "cuda" ? (s.gpu || "GPU") + " · " + s.vram_gb + "G" : "CPU 模式"}</span>`;
    state.features = s.features || [];
    state.enabled = new Set(state.features.map((_, i) => i));
    renderChips();
    renderEditor();
  } catch (e) {
    $("#status").innerHTML = `<span class="dot off"></span><span>服务未就绪</span>`;
    toast("后端未启动：" + e.message);
  }
}

/* ---------------- 上传 ---------------- */
function bindDrop(el) {
  const input = $("input", el);
  el.onclick = (e) => { if (e.target.classList.contains("clear")) return; input.click(); };
  input.onchange = () => input.files[0] && setFile(el.dataset.side, input.files[0]);
  el.addEventListener("dragover", e => { e.preventDefault(); el.classList.add("drag"); });
  el.addEventListener("dragleave", () => el.classList.remove("drag"));
  el.addEventListener("drop", e => {
    e.preventDefault(); el.classList.remove("drag");
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith("image/")) setFile(el.dataset.side, f);
  });
  $(".clear", el).onclick = (e) => { e.stopPropagation(); setFile(el.dataset.side, null); };
}

function setFile(side, file) {
  state["file" + side.toUpperCase()] = file || null;
  const el = side === "a" ? $("#dropA") : $("#dropB");
  const img = $("img", el);
  if (file) {
    if (img) img.remove();
    const preview = document.createElement("img");
    preview.src = URL.createObjectURL(file);
    preview.onload = () => {
      $(".dim", el).textContent = preview.naturalWidth + " × " + preview.naturalHeight;
      URL.revokeObjectURL(preview.src);
    };
    el.appendChild(preview);
    el.classList.add("has-image");
    $(".empty", el).style.display = "none";
    $$(".tag, .clear, .meta", el).forEach(n => n.style.display = "");
    $(".fname", el).textContent = file.name.slice(0, 26);
  } else {
    if (img) img.remove();
    el.classList.remove("has-image");
    $(".empty", el).style.display = "";
    $$(".tag, .clear, .meta", el).forEach(n => n.style.display = "none");
  }
  $("#btnAnalyze").disabled = !(state.fileA && state.fileB) || state.loading;
  $("#hint").textContent = state.fileA && state.fileB ? "就绪，点击开始本地推理" : "需要两张图才能开始";
}

document.addEventListener("paste", e => {
  const items = [...(e.clipboardData?.items || [])].filter(i => i.type.startsWith("image/"));
  if (!items.length) return;
  const f = items[0].getAsFile();
  if (!state.fileA) setFile("a", f);
  else if (!state.fileB) setFile("b", f);
  else toast("两张图已就位，先清除一张再粘贴");
});

["dropA", "dropB"].forEach(id => bindDrop($("#" + id)));
$("#btnSwap").onclick = () => {
  const a = state.fileA, b = state.fileB;
  setFile("a", b); setFile("b", a);
};

/* ---------------- 部件 chips ---------------- */
function renderChips() {
  const wrap = $("#chips");
  wrap.innerHTML = "";
  state.features.forEach((f, i) => {
    const on = state.enabled.has(i);
    const el = document.createElement("div");
    el.className = "chip " + (on ? "on" : "off");
    el.innerHTML = `<span class="${f.unique ? "u" : "c"}"></span>${f.name}
      <span class="w">×${(+f.weight).toFixed(1)}</span>`;
    el.onclick = () => {
      on ? state.enabled.delete(i) : state.enabled.add(i);
      renderChips();
    };
    wrap.appendChild(el);
  });
  $("#chipSummary").textContent = `${state.enabled.size} / ${state.features.length} 项`;
}

/* ---------------- 分析 ---------------- */
const stages = ["加载检测模型…", "定位专属部件…", "提取局部特征…", "计算多指标…", "汇总评分…"];
$("#btnAnalyze").onclick = async () => {
  if (state.loading) return;
  if (!state.fileA || !state.fileB) return;
  const feats = state.features.filter((_, i) => state.enabled.has(i));
  if (state.mode === "custom" && !feats.length) return toast("至少启用一个部件");

  state.loading = true;
  $("#btnAnalyze").disabled = true;
  $("#progress").style.display = "";
  const bar = $("#progressBar");
  bar.style.width = "4%";
  let si = 0;
  const stageList = state.mode === "scan"
    ? ["加载检测模型…", "模型正在看这两张图列元素清单…", "按清单到两张图里找部件…", "提取局部特征…", "计算多指标…"]
    : state.mode === "auto"
      ? ["扫描通用部件…", "筛出共有特征…", "提取局部特征…", "计算多指标…", "汇总评分…"]
      : stages;
  $("#hint").innerHTML = `<span class="spin"></span>${stageList[0]}`;
  const timer = setInterval(() => {
    si = Math.min(si + 1, stageList.length - 1);
    bar.style.width = Math.min(92, 8 + si * 18) + "%";
    $("#hint").innerHTML = `<span class="spin"></span>${stageList[si]}`;
  }, 2600);

  const fd = new FormData();
  fd.append("file_a", state.fileA);
  fd.append("file_b", state.fileB);
  fd.append("features", JSON.stringify(feats));
  fd.append("mode", state.mode);

  const t0 = performance.now();
  try {
    const r = await api("/api/analyze", { method: "POST", body: fd });
    bar.style.width = "100%";
    $("#hint").textContent = `完成 · ${((performance.now() - t0) / 1000).toFixed(1)}s`;
    state.last = r;
    renderResult(r);
    if (r.meta.mode === "auto" && !r.features.length) {
      toast("没有识别到两图共有的通用部件，可切到自定义清单再试");
    }
    if (r.meta.vlm && r.meta.vlm.error) {
      toast("模型列清单没成功：" + r.meta.vlm.error);
    }
  } catch (e) {
    $("#hint").textContent = "失败：" + e.message;
    toast("分析失败：" + e.message);
  } finally {
    clearInterval(timer);
    state.loading = false;
    $("#btnAnalyze").disabled = false;
    setTimeout(() => { $("#progress").style.display = "none"; }, 700);
  }
};

/* ---------------- 结果渲染 ---------------- */
const STATUS = {
  match: { label: "高度重合", cls: "hi" },
  partial: { label: "部分重合", cls: "mid" },
  diff: { label: "差异明显", cls: "lo" },
  missing: { label: "未检出", cls: "mute" },
  unsure: { label: "存疑", cls: "mute" },
  one_side: { label: "仅单侧出现", cls: "info" },
};

/* 分数→配色：越高越热（红→橙），越低越冷（灰蓝）。高分要一眼看到 */
function heat(p) {
  const v = Math.max(0, Math.min(1, p || 0));
  if (v >= 0.75) return ["#f43f5e", "#fb923c"];
  if (v >= 0.6) return ["#f59e0b", "#fcd34d"];
  if (v >= 0.45) return ["#6366f1", "#8b95ad"];
  return ["#64748b", "#94a3b8"];
}

const MODE_LABEL = { scan: "无词扫描", manual: "手动框选", auto: "通用词库", custom: "自定义清单", suggest: "模型自列清单" };

function hex_chip(hex, name) {
  if (!hex) return `<span class="cc empty">—</span>`;
  return `<span class="cc" title="${name || ""}"><i style="background:${hex}"></i>${hex}</span>`;
}

let ringSeq = 0;
function ring(pct, label = "设定相似度") {
  const r = 86, c = 2 * Math.PI * r;
  const [c1, c2] = heat(pct);
  const gid = "ringG" + (++ringSeq);
  return `<div class="ring"><svg viewBox="0 0 200 200">
    <defs><linearGradient id="${gid}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="${c1}"/><stop offset="100%" stop-color="${c2}"/></linearGradient></defs>
    <circle cx="100" cy="100" r="${r}" fill="none" stroke="rgba(127,127,150,.18)" stroke-width="10"/>
    <circle cx="100" cy="100" r="${r}" fill="none" stroke="url(#${gid})" stroke-width="10"
      class="ringArc" data-pct="${Math.max(0, Math.min(1, pct || 0)).toFixed(4)}"
      stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${c}"
      style="transition:stroke-dashoffset 1.1s cubic-bezier(.2,.8,.2,1)"/>
  </svg><div class="val"><b style="background:linear-gradient(135deg,${c1},${c2});
    -webkit-background-clip:text;color:transparent">${(pct * 100).toFixed(0)}</b><span>${label}</span></div></div>`;
}

function ciText(ci) {
  if (!ci || ci.length !== 2) return "";
  return `${Math.round(ci[0] * 100)}–${Math.round(ci[1] * 100)}`;
}

/* 分数从哪来：每项贡献 = 权重占比 × 档位分 × 档位权重；两轨并排拆解 + 部件重采样区间 */
function breakdownHtml(r) {
  const o = r.overall;
  if (!o.design_breakdown && !o.trace_breakdown) return "";
  const col = (kind, title, score, ci) => {
    const b = o[kind + "_breakdown"] || {};
    const parts = b.parts || [];
    const full = b.full || {};
    const dis = b.discount;
    const rows = [];
    parts.slice(0, 4).forEach(p => rows.push({
      n: p.name, v: p.contrib, t: `有效权重 ${p.weight} · 档位分 ${Math.round(p.score * 100)} · 权重占比 ${(p.share * 100).toFixed(0)}%`,
    }));
    if (parts.length > 4) rows.push({
      n: `其他 ${parts.length - 4} 个部件`, v: parts.slice(4).reduce((s, x) => s + x.contrib, 0), t: "其余部件贡献合计",
    });
    if (kind === "design") {
      rows.push({ n: "整图 · 局部 patch", v: full.patch_contrib || 0, t: `整图 patch ${Math.round((full.patch || 0) * 100)} × 0.30` });
      rows.push({ n: "整图 · 配色", v: full.color_contrib || 0, t: `整图配色 ${Math.round((full.color || 0) * 100)} × 0.30` });
    } else {
      rows.push({ n: "整图 · 向量 cos", v: full.contrib || 0, t: `整图 cos ${Math.round((full.cos || 0) * 100)} × 0.55` });
    }
    if (dis && dis.factor < 0.999) {
      // 折减已乘进上面每一项的贡献里，这里只做说明，不再单列成一条"负贡献"
      rows.note = `已含单侧独有折减 ×${dis.factor.toFixed(2)}（${Math.round((dis.one_side_ratio || 0) * 100)}% 的区域只在一张图里出现）`;
    }
    const mx = Math.max(...rows.map(x => Math.abs(x.v)), 1e-6);
    const barCol = heat(score)[0];
    return `<div class="bdCol">
      <div class="bdHead"><b>${title} ${Math.round(score * 100)}</b>
        <span>波动 ${ciText(ci) || "—"}（部件重采样 95%，只反映部件间离散度）</span>
        ${rows.note ? `<span class="bdDis" title="${esc(rows.note)}">${esc(rows.note)}</span>` : ""}</div>
      ${rows.map(x => `<div class="bdRow" title="${esc(x.t)}">
        <span class="bdName">${esc(x.n)}</span>
        <div class="bdTrack"><i style="width:${Math.max(2, Math.abs(x.v) / mx * 100).toFixed(1)}%;background:${x.v >= 0 ? barCol : "#94a3b8"}"></i></div>
        <span class="bdVal">${x.v >= 0 ? "+" : ""}${(x.v * 100).toFixed(1)}</span>
      </div>`).join("")}
    </div>`;
  };
  const ex = (o.design_breakdown && o.design_breakdown.excluded) || [];
  const exTxt = ex.length
    ? `未参与计分 ${ex.length} 项：` + ex.slice(0, 4).map(e => e.name).join("、") + (ex.length > 4 ? " …" : "")
    : "";
  return `<details class="bd" open>
    <summary>分数从哪来（每项贡献 = 权重占比 × 档位分 × 档位权重，加起来就是大数字）</summary>
    <div class="bdGrid">
      ${col("design", "设定相似度", o.design != null ? o.design : (o.similarity || 0), o.design_ci)}
      ${col("trace", "描图相似度", o.trace != null ? o.trace : (o.similarity || 0), o.trace_ci)}
    </div>
    ${exTxt ? `<div class="bdEx" title="${esc(ex.map(e => e.name + "：" + e.reason).join("；"))}">${esc(exTxt)}（悬停看原因）</div>` : ""}
  </details>`;
}

function renderResult(r) {
  const o = r.overall;
  const g = r.groups;
  // 旧版 scan / manual 走 "切块配对" 那套结构（parts_a/candidates/one_side）；新版无词扫描是
  // "模型列清单 → 逐个元素计分" 的结构，跟自定义清单同一套，不再按旧版 scan 渲染
  const scan = r.meta.mode === "manual" || (r.meta.mode === "scan" && o.parts_a != null);
  const listed = r.meta.mode === "scan" && !scan && !!(r.clist && r.clist.items);
  const sim = o.similarity != null ? o.similarity : o.score;
  const design = o.design != null ? o.design : sim;
  const trace = o.trace != null ? o.trace : sim;
  const el = $("#result");
  el.innerHTML = `
    <div class="card" style="margin-top:18px">
      <div class="section-head">
        <div>
          <h2>比对结果</h2>
          <p class="sub">${r.created_at} · 用时 ${r.meta.elapsed_ms}ms · ${r.meta.device.toUpperCase()}
            · ${MODE_LABEL[r.meta.mode] || r.meta.mode}${r.meta.segmenter ? `（分割器 ${r.meta.segmenter === "sam" ? "SAM" : "SLIC 兜底"}）` : ""}${listed && r.meta.vlm ? ` · 清单由 ${r.meta.vlm.model} 列出（看了 ${r.meta.vlm.rounds} 遍）` : ""}</p>
        </div>
        <div class="spacer"></div>
        ${(r.meta.mode === "auto" || (r.clist && r.clist.items && r.clist.items.length)) ? `<button class="btn small" id="btnSaveAsList">存为我的清单</button>` : ""}
        <button class="btn small" data-exp="json">导出 JSON</button>
        <button class="btn small" data-exp="csv">导出 CSV</button>
        <button class="btn small" data-exp="html">导出 HTML</button>
        <button class="btn small" data-exp="png">导出 PNG</button>
        <div style="width:1px;height:22px;background:var(--line)"></div>
        <button class="btn small" data-lab="same">标为正例</button>
        <button class="btn small" data-lab="near">近例</button>
        <button class="btn small" data-lab="diff">负例</button>
      </div>
      <div class="hero">
        <div class="rings">
          ${ring(design, "设定相似度")}
          ${ring(trace, "描图相似度")}
        </div>
        <div>
          <h2 class="verdict">${o.design_verdict || o.verdict}
            <span class="badge ${o.coverage > .8 ? "ok" : o.coverage > .5 ? "warn" : "bad"}">检出覆盖率 ${(o.coverage * 100).toFixed(0)}%</span>
          </h2>
          <div class="legend" style="margin-top:2px">
            <span>设定看"是不是同一个角色设定"（换画风/姿势也稳的外形、纹理、配色）</span>
            <span>描图看"是不是同一张画"（轮廓、感知哈希、整图视觉）</span>
            <span>旧口径综合 ${(sim * 100).toFixed(0)} · ${(o.verdict || "").split("（")[0]}</span>
            ${o.design_ci ? `<span title="对参与加权的部件做有放回重采样 2.5%–97.5% 分位；只反映部件间离散度，不含选框误差">波动：设定 ${ciText(o.design_ci)} · 描图 ${ciText(o.trace_ci)}</span>` : ""}
          </div>
          <div class="legend" style="margin-top:6px">
            ${scan ? `
            <span>配对部件 ${o.matched} 组</span>
            <span>单侧独有 ${o.one_side} 个</span>
            <span>存疑 ${o.unsure} 项</span>
            <span>切块 ${o.parts_a} / ${o.parts_b}</span>`
            : listed ? `
            <span>计分元素 ${o.matched} 个</span>
            <span>未计入 ${o.missing} 项</span>
            <span>存疑 ${o.unsure} 项</span>
            <span>单侧定位 ${o.one_side} 项</span>`
            : `
            <span>专属标识 ${g.unique.score == null ? "-" : (g.unique.score * 100).toFixed(0)}</span>
            <span>通用元素 ${g.common.score == null ? "-" : (g.common.score * 100).toFixed(0)}</span>
            <span>存疑 ${o.unsure} 项</span>
            <span>未检出 ${o.missing} 项</span>`}
          </div>
          <div class="kpis">
            <div class="kpi"><b>${((o.design_parts ?? o.score) * 100).toFixed(0)}</b><span>部件设定分</span></div>
            <div class="kpi"><b>${((o.trace_parts ?? o.score) * 100).toFixed(0)}</b><span>部件描图分</span></div>
            <div class="kpi"><b>${scan ? o.matched : listed ? o.matched : (g.unique.score == null ? 0 : g.unique.score * 100).toFixed(0)}</b><span>${scan ? "配对部件数" : listed ? "计分元素数" : "专属标识重合"}</span></div>
            <div class="kpi"><b>${(r.full.cos * 100).toFixed(0)}</b><span>整图视觉相似</span></div>
            <div class="kpi"><b>${(r.full.color * 100).toFixed(0)}</b><span>整图配色相似</span></div>
          </div>
          ${r.images ? `<div class="palstrip">
            <div><b>图 A 主色</b>${(r.images.a.palette || []).slice(0, 3).map(h => hex_chip(h)).join("")}</div>
            <div><b>图 B 主色</b>${(r.images.b.palette || []).slice(0, 3).map(h => hex_chip(h)).join("")}</div>
          </div>` : ""}
        </div>
        <div><canvas id="radar" width="600" height="460"></canvas></div>
      </div>
      ${breakdownHtml(r)}
      <div class="features" id="featureCards"></div>
      ${(r.overlay && (r.overlay.a || r.overlay.b)) ? `
      <div style="margin-top:22px" id="overlaysHost">
        <div class="section-head" style="margin-bottom:10px">
          <h2>检测框叠加 <button class="btn small" id="btnEditBoxes">手动框选 / 调整</button></h2>
          <p class="sub">框选位置即实际参与相似度计算的局部，颜色对应判定状态；想自己定框就点右边按钮</p>
        </div>
        <div class="overlays">
          ${r.overlay.a ? `<figure><img src="${r.overlay.a}"><figcaption>图 A · 部件定位</figcaption></figure>` : ""}
          ${r.overlay.b ? `<figure><img src="${r.overlay.b}"><figcaption>图 B · 部件定位</figcaption></figure>` : ""}
        </div>
        <div class="legend" style="margin-top:10px">
          <span><i style="background:#f43f5e"></i>高度重合</span>
          <span><i style="background:#f59e0b"></i>部分重合</span>
          <span><i style="background:#94a3b8"></i>差异明显</span>
          <span><i style="background:#64748b"></i>存疑</span>
          <span><i style="background:#818cf8"></i>仅单侧出现</span>
        </div>
      </div>` : ""}
      <p class="note">${r.meta.struct_metric === false
        ? `双轨口径（结构 SSIM 已关闭）：<b>设定相似度</b> = 0.40·部件设定加权 + 0.60·整图设定分（patch 0.5 + 配色 0.5）。部件设定分 = (0.25·向量cos + 0.30·剪影cos + 0.15·局部patch + 0.08·配色) ÷ 0.78——剪影 cos 把部件抠成纯轮廓再比，是"外形是不是同一个"的主力；不含 形状/感知哈希（那两项要求姿势轮廓基本重合）。<b>描图相似度</b> = 0.55·整图向量cos + 0.45·部件描图加权，部件描图分 = (0.10·形状 + 0.12·感知哈希) ÷ 0.22，看的是同姿势同轮廓同构图。档位：设定 ≥0.75 高度相似 / ≥0.60 中度 / ≥0.45 低度；描图 ≥0.80 疑似描图 / ≥0.60 部分重合 / ≥0.45 低度重合。旧口径综合分仍保留在 JSON / 历史 / 导出里。σ 为输入尺度扰动下的分数标准差，越大越该存疑。`
        : `双轨口径（结构 SSIM 已开启）：<b>设定相似度</b> = 0.40·部件设定加权 + 0.60·整图设定分（patch 0.5 + 配色 0.5）；部件设定分 = (0.25·向量cos + 0.30·剪影cos + 0.15·局部patch + 0.08·配色) ÷ 0.78。<b>描图相似度</b> = 0.55·整图向量cos + 0.45·部件描图加权；部件描图分 = (0.10·形状 + 0.12·感知哈希 + 0.15·结构SSIM) ÷ 0.37（形状 = 轮廓归一化后在「原样 / 水平翻转 / ±12°、±24° 旋转」里取最高 IoU 再幂次软化；SSIM 先做主体紧裁对齐再软化）。档位：设定 ≥0.75 高度相似 / ≥0.60 中度 / ≥0.45 低度；描图 ≥0.80 疑似描图 / ≥0.60 部分重合 / ≥0.45 低度重合。旧口径综合分仍保留在 JSON / 历史 / 导出里。`}
        分数只是视觉证据的统计，不能直接用于抄袭或版权判定。</p>
    </div>`;

  requestAnimationFrame(() => {
    const c = 2 * Math.PI * 86;
    $$(".ringArc").forEach(arc => {
      const pct = +arc.dataset.pct || 0;
      arc.style.strokeDashoffset = c * (1 - Math.max(0, Math.min(1, pct)));
    });
  });

  const wrap = $("#featureCards");
  const buildCard = (f) => {
    const gated = !!f.gate;                       // 无词扫描：框到了但没过把关 → 计 0 分，卡片写明原因
    const st = gated ? { label: "未计入", cls: "mute" } : (STATUS[f.status] || STATUS.missing);
    const m = f.metrics || {};
    const missed = f.status === "missing";
    const weff = f.weight_eff != null && !missed ? +f.weight_eff : +f.weight;
    const tag = `${f.unique ? "专属" : "通用"} ×${weff.toFixed(1)}`;
    const bogus = f.auto;
    const col = f.color || {};
    const tigtened = f.a?.mask_ratio != null || f.b?.mask_ratio != null;
    const card = document.createElement("div");
    card.className = "fcard";
    card.innerHTML = `
      <div class="head">
        <span class="name" title="${esc(f.name)}">${f.name}</span>
        <span class="badge ${st.cls}">${st.label}</span>
        ${f.weak ? `<span class="badge info" title="这两块颜色几乎一致，但语义向量偏低（0.33～0.42）——同一类东西换了画风或朝向时常这样。只作线索展示，不计入总分，也不算覆盖率">弱配对·不计分</span>` : ""}
        <div class="spacer" style="flex:1"></div>
        <span class="conf" title="${esc(f.prompt || "")}">${bogus ? (f.one_side ? "单侧独有" : (f.weak ? "颜色近·语义远" : "自动配对")) : tag}</span>
      </div>
      ${(!missed && f.weight_note) ? `<div class="wline">权重依据：${esc(f.weight_note)}</div>` : ""}
      ${f.reject ? (missed ? `<div class="reject">${esc(f.reject)}</div>` : `<div class="wline">定位备注：${esc(f.reject)}</div>`) : ""}
      <div class="pairs ${f.one_side ? "single" : ""}">
        ${f.one_side === "b"
          ? `<div class="pair"><span class="tag">B</span>${f.b?.crop ? `<img src="${f.b.crop}">` : `<div class="no">未检出</div>`}</div>`
          : `<div class="pair"><span class="tag">A</span>${f.a?.crop ? `<img src="${f.a.crop}">` : `<div class="no">未检出</div>`}</div>`}
        ${f.one_side
          ? ""
          : `<div class="pair"><span class="tag">B</span>${f.b?.crop ? `<img src="${f.b.crop}">` : `<div class="no">未检出</div>`}</div>`}
      </div>
      ${(col.a || col.b) ? `<div class="colorline">
        ${col.a ? `<span class="cls">图 A ${hex_chip(col.a.hex, col.a.name)}<em>${col.a.name}</em></span>` : ""}
        ${col.b ? `<span class="cls">图 B ${hex_chip(col.b.hex, col.b.name)}<em>${col.b.name}</em></span>` : ""}
        ${col.delta_e != null ? `<span class="de" title="CIEDE2000 色差，越小越接近">ΔE ${col.delta_e}</span>` : ""}
        ${m.color_hex && (m.color_hex.a || m.color_hex.b) ? `<span class="de" title="配色分按「主体像素」的 Lab 直方图算，不用背景">配方 ${typeof m.color_hex.a === "string" ? m.color_hex.a : (m.color_hex.a?.hex || "—")} / ${typeof m.color_hex.b === "string" ? m.color_hex.b : (m.color_hex.b?.hex || "—")}</span>` : ""}
      </div>` : ""}
      ${m.cos != null ? `
      <div class="bars">
        ${bar("向量 cos", m.cos)}
        ${m.shape_cos != null ? bar("剪影 cos", m.shape_cos) : ""}
        ${bar("局部 patch", m.patch)}
        ${bar("配色", m.color)}
        ${m.shape != null ? bar("形状一致", m.shape) : ""}
        ${m.ssim != null ? bar("结构 SSIM", m.ssim) : ""}
        ${bar("感知哈希", m.hash)}
        ${(!gated && f.design != null) ? bar("设定", f.design) : ""}
        ${gated ? "" : bar("综合", f.composite)}
      </div>
      <div class="foot">
        <span>检出 ${(f.a.score * 100).toFixed(0)}% / ${(f.b.score * 100).toFixed(0)}%</span>
        <span class="area ${(f.a.area_ratio > 0.4 || f.b.area_ratio > 0.4) ? "wide" : ""}"
          title="检测框占整图面积，过大说明框得不够紧">框占比 ${((f.a.area_ratio || 0) * 100).toFixed(0)}% / ${((f.b.area_ratio || 0) * 100).toFixed(0)}%</span>
        ${Math.max(f.a.area_ratio || 0, f.b.area_ratio || 0) > 0.15 && !tigtened
          ? `<span class="struct-off" title="框里混进了旁边的裙摆/水花时，形状、配色、向量都会被旁物拖低；用「手动框选」把框收紧后按框重算，这几个数会明显上去">框偏松</span>` : ""}
        ${tigtened
          ? `<span title="收窄后部件本身（分割掩码）真正占画面的比例；框是斜的、带水花时 bbox 会显得大">净占比 ${f.a.mask_ratio != null ? (f.a.mask_ratio * 100).toFixed(0) : "—"}% / ${f.b.mask_ratio != null ? (f.b.mask_ratio * 100).toFixed(0) : "—"}%</span>` : ""}
        ${f.weak ? `<span class="struct-off" title="扫描模式是两边各自乱切，一件披风会被切成上下两片，所以只能拿'颜色几乎一致'硬凑；尺度差得多时别当同一部件">弱配对：两侧面积相差 ${((Math.max(f.a.area_ratio || 1e-6, f.b.area_ratio || 1e-6) / Math.max(1e-6, Math.min(f.a.area_ratio || 1e-6, f.b.area_ratio || 1e-6)))).toFixed(1)} 倍，不计入总分</span>` : ""}
        ${m.ssim == null ? `<span class="struct-off" title="只关了 SSIM（像素对齐那项）；形状 IoU 一直在算">结构 SSIM：已关闭</span>` : ""}
        ${m.cos != null && m.shape_cos == null ? `<span class="struct-off" title="裁图本身就是一整块（如白裙融进白底、领结特写），抠不出轮廓；这一项的 0.30 权重退回给原样 cos">剪影不可用·退回 cos</span>` : ""}
        <span class="spacer"></span>
        <span>σ ${(m.stability?.std ?? 0).toFixed(3)}</span>
      </div>` : `<div class="foot" style="color:var(--muted2)">
        ${f.one_side ? `只在${f.one_side === "a" ? "图 A" : "图 B"}里切出，另一张没有对应区域 · 框占比 ${(((f.one_side === "a" ? f.a : f.b).area_ratio || 0) * 100).toFixed(0)}%`
          : "两图中至少一侧未检出该部件，无法比对"}</div>`}
    `;
    return card;
  };

  // 配对成功的块正常铺开；"只在单侧出现的块"不进主视图，折叠成一行
  const paired = r.features.filter(f => !f.one_side);
  const singles = r.features.filter(f => f.one_side);
  paired.forEach(f => wrap.appendChild(buildCard(f)));
  if (singles.length) {
    const det = document.createElement("details");
    det.className = "singulars";
    const sum = document.createElement("summary");
    sum.textContent = `另有 ${singles.length} 处只在单侧出现、未参与打分（独有部件，不是配对）· 展开查看`
      + (r.overall?.one_side_hidden ? `　另略去 ${r.overall.one_side_hidden} 处面积不足 3% 的碎块` : "");
    det.appendChild(sum);
    const box2 = document.createElement("div");
    box2.className = "singlesGrid";
    singles.forEach(f => box2.appendChild(buildCard(f)));
    det.appendChild(box2);
    wrap.appendChild(det);
  }

  // 模型自己列的清单：它看着两张整图写出"要盯哪些元素"，下面是这张清单逐项的去向；
  // 名称/检测词可直接改、可取消勾选，改完点「按修订后的清单重跑」不重新问模型，只重跑定位+打分
  if (r.clist && r.clist.items && r.clist.items.length) {
    const items = r.clist.items;
    const det = document.createElement("details");
    det.className = "clist";
    det.open = true;
    const vm = r.meta && r.meta.vlm;
    const rounds = vm ? vm.rounds : 3;
    const sum = document.createElement("summary");
    sum.textContent = `模型看着这两张图列的元素清单（${items.length} 项，可修改后重跑）`
      + (vm ? `　模型 ${vm.model}${rounds ? ` 看了 ${rounds} 遍` : ""}；列过几遍只作参考——能不能计分看检测器能不能在两张图都框出来` : "");
    det.appendChild(sum);
    const body = document.createElement("div");
    body.className = "clistBody";
    items.forEach((c, i) => {
      const f = (r.features || []).find(x => x.name === c.name) || {};
      const row = document.createElement("div");
      row.className = "clistRow";
      const aD = !!(f.a && f.a.detected), bD = !!(f.b && f.b.detected);
      const why = esc(f.reject || "");
      let tag;
      if (f.status !== "missing" && f.composite != null) {
        tag = `<span class="cd">综合 ${Math.round(f.composite * 100)}</span>`;
      } else if (aD && bD) {
        tag = `<span class="cd dim" title="${why}">框到了·没计入</span>`;
      } else if (aD || bD) {
        tag = `<span class="cd dim" title="${why}">只图 ${aD ? "A" : "B"} 定位到·没配对</span>`;
      } else {
        tag = `<span class="cd dim" title="${why}">没定位到</span>`;
      }
      const sideTxt = c.in === "A" ? "模型说只在图 A" : c.in === "B" ? "模型说只在图 B" : "";
      row.innerHTML = `<label class="ck" title="勾选=重跑时保留这一项；取消勾选=不要这项"><input type="checkbox" checked></label>`
        + `<b>${i + 1}.</b>`
        + `<input type="text" class="cin name" value="${esc(c.name)}" title="元素名称（显示用）" aria-label="元素名称">`
        + `<input type="text" class="cin en" value="${esc(c.prompt || "")}" title="英文检测词，多个同义词用 | 隔开" aria-label="英文检测词">`
        + (rounds ? `<span class="cd dim" title="同一问题问 ${rounds} 遍，这 ${c.hits} 遍列到了它">列到 ${c.hits}/${rounds} 遍</span>` : "")
        + (sideTxt ? `<span class="cd dim">${sideTxt}</span>` : "")
        + tag
        + ((f.status !== "missing" && f.composite != null)
          ? `<span class="cd">框占比 ${(((f.a || {}).area_ratio || 0) * 100).toFixed(1)}% / ${(((f.b || {}).area_ratio || 0) * 100).toFixed(1)}%</span>` : "");
      body.appendChild(row);
    });
    const hasImg = r.images && r.images.a && r.images.b;
    const bar = document.createElement("div");
    bar.className = "clistBar";
    bar.innerHTML = `<span class="sub">改名称 / 检测词、取消勾选都可以；重跑不重新问模型，只按这份清单重新定位 + 打分（约 30–60 秒）</span>
      <span class="spacer"></span>
      ${hasImg ? `<button class="btn primary small" id="btnRerunClist">按修订后的清单重跑</button>` : ""}`;
    det.appendChild(body);
    det.appendChild(bar);
    wrap.appendChild(det);
  }

  // 候选零件：扫描切出来的块全列出来，自己从两边各挑一块去比（自动配对错了也能人工纠正）
  if (r.candidates && (r.candidates.a?.length || r.candidates.b?.length)) {
    wrap.appendChild(buildPicker(r));
  }

  drawRadar(r.features.filter(f => f.composite != null && f.composite > 0 && f.status !== "missing" && f.status !== "one_side"), design);
  bindResultActions(r);
}

function buildPicker(r) {
  const det = document.createElement("details");
  det.className = "picker";
  const sum = document.createElement("summary");
  sum.textContent = `自己挑两块比（图 A ${r.candidates.a?.length || 0} 个候选 · 图 B ${r.candidates.b?.length || 0} 个候选）—— 自动配对只是猜，挑错了就自己指定`;
  det.appendChild(sum);
  const body = document.createElement("div");
  body.className = "pickerBody";
  const pick = { a: null, b: null };
  const go = document.createElement("button");
  go.className = "btn primary";
  go.textContent = "比对选中的两块";
  go.disabled = true;

  const buildSide = (side) => {
    const col = document.createElement("div");
    col.className = "pickerCol";
    const h = document.createElement("div");
    h.className = "pickerHead";
    h.textContent = side === "a" ? "图 A 的候选零件" : "图 B 的候选零件";
    col.appendChild(h);
    const grid = document.createElement("div");
    grid.className = "pickerGrid";
    (r.candidates[side] || []).forEach((c, idx) => {
      const tile = document.createElement("button");
      tile.className = "tile";
      tile.type = "button";
      tile.title = c.name || "";
      tile.innerHTML = `<img src="${c.crop}"><span>${(+c.area_ratio * 100).toFixed(0)}%</span>
        <i class="chip" style="background:${c.color?.hex || "#888"}"></i>`;
      tile.addEventListener("click", () => {
        grid.querySelectorAll(".tile").forEach(t => t.classList.remove("on"));
        if (pick[side] === idx) { pick[side] = null; }
        else { tile.classList.add("on"); pick[side] = idx; }
        go.disabled = pick.a == null || pick.b == null;
      });
      grid.appendChild(tile);
    });
    col.appendChild(grid);
    return col;
  };

  body.appendChild(buildSide("a"));
  body.appendChild(buildSide("b"));
  const foot = document.createElement("div");
  foot.className = "pickerFoot";
  const tip = document.createElement("span");
  tip.className = "hint";
  tip.textContent = "两块都选中后点右边：只按这两个框重算，不再自动猜配对";
  foot.appendChild(tip);
  foot.appendChild(go);
  body.appendChild(foot);
  det.appendChild(body);

  go.addEventListener("click", async () => {
    const w = [r.images.a.width, r.images.a.height];
    const bw = [r.images.b.width, r.images.b.height];
    const norm = (b, wh) => [b[0] / wh[0], b[1] / wh[1], (b[0] + b[2]) / wh[0], (b[1] + b[3]) / wh[1]];
    go.disabled = true;
    go.textContent = "重算中…";
    try {
      const out = await api("/api/recompute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rid: r.id,
          boxes: {
            a: [norm(r.candidates.a[pick.a].box, w)],
            b: [norm(r.candidates.b[pick.b].box, bw)],
          },
        }),
      });
      renderResult(out);
      showToast("已按你选的两块重算");
    } catch (e) {
      showToast("重算失败：" + e.message);
      go.disabled = false;
      go.textContent = "比对选中的两块";
    }
  });
  return det;
}

function bar(label, v) {
  const pct = Math.max(0, Math.min(1, v || 0)) * 100;
  const [c1, c2] = heat(v || 0);
  return `<div class="bar"><span class="lbl">${label}</span>
    <div class="track"><i style="width:${pct}%;background:linear-gradient(90deg,${c1},${c2})"></i></div>
    <span class="v">${(v * 100).toFixed(0)}</span></div>`;
}

function bindResultActions(r) {
  const save = $("#btnSaveAsList");
  if (save) save.onclick = async () => {
    const listed = r.clist && r.clist.items && r.clist.items.length && r.meta.mode === "scan";
    const src = listed ? r.features.filter(f => f.status !== "missing") : r.features;
    const items = src.map(f => ({
      name: f.name, prompt: f.prompt, weight: f.weight,
      unique: f.unique, note: listed ? "模型自列" : "自动识别", threshold: 0.28,
    }));
    try {
      const res = await api("/api/features", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
      });
      state.features = res.items;
      state.enabled = new Set(state.features.map((_, i) => i));
      renderChips(); renderEditor();
      toast("已存为你的部件清单");
    } catch (e) { toast("保存失败：" + e.message); }
  };
  $$("[data-exp]", $("#result")).forEach(b => b.onclick = () => {
    const fmt = b.dataset.exp;
    const url = fmt === "html" ? `/api/export_html/${r.id}`
      : fmt === "png" ? `/api/export_png/${r.id}?force=true`
      : `/api/export/${r.id}?fmt=${fmt}`;
    window.open(url, "_blank");
  });
  $$("[data-lab]", $("#result")).forEach(b => b.onclick = async () => {
    try {
      await api("/api/label", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: r.id, label: b.dataset.lab }),
      });
      toast("已记入校准集");
    } catch (e) { toast("标注失败：" + e.message); }
  });
  const rerun = $("#btnRerunClist");
  if (rerun) rerun.onclick = async () => {
    const rows = $$(".clistRow", $("#result"));
    const items = [];
    rows.forEach(row => {
      const ck = row.querySelector("input[type=checkbox]");
      if (ck && !ck.checked) return;
      const name = (row.querySelector(".cin.name")?.value || "").trim();
      const prompt = (row.querySelector(".cin.en")?.value || "").trim();
      if (name && prompt) items.push({ name, prompt });
    });
    if (!items.length) return toast("至少保留一项（名称和检测词都要填）");
    rerun.disabled = true;
    const old = rerun.textContent;
    rerun.textContent = "按修订清单重跑中…";
    try {
      const res = await api("/api/rerun_clist", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rid: r.id, items }),
      });
      state.last = res;
      renderResult(res);
      toast(`已按修订后的清单重跑（${items.length} 项）`);
    } catch (e) {
      rerun.disabled = false; rerun.textContent = old;
      toast("重跑失败：" + e.message);
    }
  };
  const eb = $("#btnEditBoxes");
  if (eb) eb.onclick = () => openBoxEditor(r);
}

/* ---------------- 手动框选 ---------------- */
/* 归一化坐标 {x0,y0,x1,y1}（0-1，相对原图），off=true 表示屏蔽（保留但不参与重算） */
function boxesFromResult(r) {
  const pick = side => {
    const img = (r.images || {})[side];
    const out = [];
    if (!img) return out;
    (r.features || []).forEach(f => {
      const b = (f[side] || {}).box;
      if (!b) return;
      out.push({
        x0: b[0] / img.width, y0: b[1] / img.height,
        x1: (b[0] + b[2]) / img.width, y1: (b[1] + b[3]) / img.height,
        off: false,
      });
    });
    return out;
  };
  return { a: pick("a"), b: pick("b") };
}

const BOX_COLORS = ["#6366f1", "#0ea5e9", "#14b8a6", "#f59e0b", "#ec4899", "#8b5cf6"];

function openBoxEditor(r) {
  const host = $("#overlaysHost");
  if (!host || !r.images) return;
  const E = {
    rid: r.id, base: r, boxes: boxesFromResult(r),
    sel: null, drag: null, undo: [],
  };
  const snap = () => JSON.stringify(E.boxes);
  E.push = () => { E.undo.push(snap()); if (E.undo.length > 40) E.undo.shift(); };

  host.innerHTML = `
    <div class="section-head" style="margin-bottom:10px">
      <h2>手动框选</h2>
      <p class="sub">空白处拖拽新建 · 拖框内移动 · 拖角/边缩放 · 双击屏蔽 · Delete 删除 · 屏蔽的框不参与重算</p>
    </div>
    <div class="editbar">
      <button class="btn small" data-e="undo">撤销</button>
      <button class="btn small" data-e="clear">清空当前侧</button>
      <button class="btn small" data-e="mask">屏蔽 / 解除选中</button>
      <span class="spacer"></span>
      <button class="btn small" data-e="cancel">退出编辑</button>
      <button class="btn primary small" data-e="apply">按这些框重算</button>
    </div>
    <div class="editors">
      ${["a", "b"].map(side => `
        <figure class="editor" data-side="${side}">
          <div class="wrap"><img src="${r.images[side].url}"><canvas></canvas></div>
          <figcaption>图 ${side.toUpperCase()} · <span class="cnt"></span></figcaption>
        </figure>`).join("")}
    </div>`;

  const canvases = {};
  const paint = side => {
    const fig = host.querySelector(`.editor[data-side="${side}"]`);
    const cv = fig.querySelector("canvas");
    const img = fig.querySelector("img");
    const w = img.clientWidth || 1, h = img.clientHeight || 1;
    const dpr = window.devicePixelRatio || 1;
    cv.width = w * dpr; cv.height = h * dpr;
    cv.style.width = w + "px"; cv.style.height = h + "px";
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const list = E.boxes[side];
    list.forEach((b, i) => {
      const x = b.x0 * w, y = b.y0 * h, bw = (b.x1 - b.x0) * w, bh = (b.y1 - b.y0) * h;
      const color = BOX_COLORS[i % BOX_COLORS.length];
      const active = E.sel && E.sel.side === side && E.sel.idx === i;
      ctx.save();
      ctx.lineWidth = active ? 2.5 : 1.6;
      ctx.strokeStyle = b.off ? "rgba(148,163,184,.85)" : color;
      ctx.setLineDash(b.off ? [6, 5] : []);
      ctx.strokeRect(x + .5, y + .5, Math.max(1, bw), Math.max(1, bh));
      if (!b.off) { ctx.fillStyle = color + "22"; ctx.fillRect(x, y, bw, bh); }
      ctx.setLineDash([]);
      ctx.fillStyle = b.off ? "#94a3b8" : color;
      ctx.font = "600 11px system-ui, -apple-system, sans-serif";
      ctx.fillText(b.off ? `屏蔽${i + 1}` : `${i + 1}`, x + 4, y + 13);
      if (active) {
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = color;
        HAN.forEach(hd => {
          const [hx, hy] = handlePos(b, hd, w, h);
          ctx.beginPath(); ctx.rect(hx - 4, hy - 4, 8, 8); ctx.fill(); ctx.stroke();
        });
      }
      ctx.restore();
    });
  };
  const counts = () => {
    ["a", "b"].forEach(side => {
      const fig = host.querySelector(`.editor[data-side="${side}"]`);
      const on = E.boxes[side].filter(b => !b.off).length;
      const off = E.boxes[side].length - on;
      fig.querySelector(".cnt").textContent = `${on} 个有效${off ? ` · ${off} 个屏蔽` : ""}`;
    });
  };
  const repaint = () => {
    ["a", "b"].forEach(side => {
      const fig = host.querySelector(`.editor[data-side="${side}"]`);
      if (!fig) return;
      const img = fig.querySelector("img");
      if (img.complete && img.naturalWidth) paint(side);
      else img.addEventListener("load", repaint, { once: true });
    });
    counts();
  };

  ["a", "b"].forEach(side => {
    const fig = host.querySelector(`.editor[data-side="${side}"]`);
    const cv = fig.querySelector("canvas");
    canvases[side] = cv;
    const toNorm = ev => {
      const rect = cv.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width)),
        y: Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height)),
        px: ev.clientX - rect.left, py: ev.clientY - rect.top,
        w: rect.width, h: rect.height,
      };
    };
    cv.onpointerdown = ev => {
      ev.preventDefault();
      cv.setPointerCapture(ev.pointerId);
      const p = toNorm(ev);
      const hit = hitTest(E.boxes[side], p, BOX_COLORS.length);
      E.push();
      if (!hit) {
        const b = { x0: p.x, y0: p.y, x1: p.x, y1: p.y, off: false };
        E.boxes[side].push(b);
        E.sel = { side, idx: E.boxes[side].length - 1 };
        E.drag = { side, idx: E.sel.idx, mode: "new", ax: p.x, ay: p.y };
      } else if (hit.handle) {
        E.sel = { side, idx: hit.idx };
        E.drag = { side, idx: hit.idx, mode: "resize", handle: hit.handle,
                   orig: { ...E.boxes[side][hit.idx] } };
      } else {
        E.sel = { side, idx: hit.idx };
        const b = E.boxes[side][hit.idx];
        E.drag = { side, idx: hit.idx, mode: "move", ax: p.x, ay: p.y,
                   orig: { ...b } };
      }
      repaint();
    };
    cv.onpointermove = ev => {
      const p = toNorm(ev);
      if (!E.drag) {
        const hit = hitTest(E.boxes[side], p, BOX_COLORS.length);
        cv.style.cursor = !hit ? "crosshair"
          : hit.handle ? (hit.handle.length === 2 ? "nwse-resize" : "ns-resize")
          : "move";
        return;
      }
      if (E.drag.side !== side) return;
      const b = E.boxes[side][E.drag.idx];
      if (!b) return;
      if (E.drag.mode === "new") {
        b.x1 = p.x; b.y1 = p.y;
      } else if (E.drag.mode === "move") {
        const dx = p.x - E.drag.ax, dy = p.y - E.drag.ay;
        const o = E.drag.orig;
        const w = o.x1 - o.x0, h = o.y1 - o.y0;
        b.x0 = Math.max(0, Math.min(1 - w, o.x0 + dx));
        b.y0 = Math.max(0, Math.min(1 - h, o.y0 + dy));
        b.x1 = b.x0 + w; b.y1 = b.y0 + h;
      } else {
        const o = E.drag.orig, hd = E.drag.handle;
        if (hd.includes("w")) b.x0 = Math.min(p.x, o.x1 - 0.01);
        if (hd.includes("e")) b.x1 = Math.max(p.x, o.x0 + 0.01);
        if (hd.includes("n")) b.y0 = Math.min(p.y, o.y1 - 0.01);
        if (hd.includes("s")) b.y1 = Math.max(p.y, o.y0 + 0.01);
      }
      repaint();
    };
    cv.onpointerup = ev => {
      if (E.drag && E.drag.mode === "new") {
        const b = E.boxes[side][E.drag.idx];
        if (b) {
          const x0 = Math.min(b.x0, b.x1), x1 = Math.max(b.x0, b.x1);
          const y0 = Math.min(b.y0, b.y1), y1 = Math.max(b.y0, b.y1);
          if (x1 - x0 < 0.012 || y1 - y0 < 0.012) E.boxes[side].splice(E.drag.idx, 1);
          else Object.assign(b, { x0, y0, x1, y1 });
        }
      }
      E.drag = null;
      repaint();
    };
    cv.ondblclick = () => {
      if (!E.sel || E.sel.side !== side) return;
      const b = E.boxes[side][E.sel.idx];
      if (b) { E.push(); b.off = !b.off; repaint(); }
    };
  });

  const onKey = ev => {
    if (!E.sel) return;
    if (ev.key === "Delete" || ev.key === "Backspace") {
      ev.preventDefault();
      E.push();
      E.boxes[E.sel.side].splice(E.sel.idx, 1);
      E.sel = null;
      repaint();
    }
    if (ev.key === "Escape") E.sel = null, repaint();
  };
  document.addEventListener("keydown", onKey);

  host.querySelector(".editbar").onclick = async ev => {
    const btn = ev.target.closest("[data-e]");
    if (!btn) return;
    const act = btn.dataset.e;
    if (act === "undo") {
      const prev = E.undo.pop();
      if (prev) { E.boxes = JSON.parse(prev); E.sel = null; repaint(); }
      return;
    }
    if (act === "clear") {
      const side = (E.sel && E.sel.side) || "a";
      E.push(); E.boxes[side] = []; E.sel = null; repaint();
      toast(`已清空图 ${side.toUpperCase()} 的框`);
      return;
    }
    if (act === "mask") {
      if (!E.sel) return toast("先点一个框");
      E.push();
      const b = E.boxes[E.sel.side][E.sel.idx];
      b.off = !b.off;
      repaint();
      return;
    }
    if (act === "cancel") {
      document.removeEventListener("keydown", onKey);
      renderResult(E.base);
      return;
    }
    if (act === "apply") {
      const clean = side => E.boxes[side].filter(b => !b.off)
        .map(b => [Math.min(b.x0, b.x1), Math.min(b.y0, b.y1),
                   Math.max(b.x0, b.x1), Math.max(b.y0, b.y1)])
        .filter(b => b[2] - b[0] > 0.008 && b[3] - b[1] > 0.008);
      const a = clean("a"), b = clean("b");
      if (!a.length || !b.length) return toast("两侧各至少要留一个有效框");
      btn.disabled = true;
      btn.textContent = "重算中…";
      try {
        const res = await api("/api/recompute", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rid: E.rid, boxes: { a, b } }),
        });
        document.removeEventListener("keydown", onKey);
        state.last = res;
        renderResult(res);
        toast(`重算完成：${a.length} / ${b.length} 个框`);
      } catch (e) {
        btn.disabled = false;
        btn.textContent = "按这些框重算";
        toast("重算失败：" + e.message);
      }
    }
  };

  repaint();
  requestAnimationFrame(repaint);
  window.addEventListener("resize", repaint);
  toast("已进入手动框选：拖拽新建，双击屏蔽");
}

const HAN = ["nw", "ne", "sw", "se", "n", "s", "w", "e"];

function handlePos(b, hd, w, h) {
  const x = hd.includes("w") ? b.x0 * w : b.x1 * w;
  const y = hd.includes("n") ? b.y0 * h : b.y1 * h;
  if (hd === "n" || hd === "s") return [(b.x0 + b.x1) / 2 * w, y];
  if (hd === "w" || hd === "e") return [x, (b.y0 + b.y1) / 2 * h];
  return [x, y];
}

function hitTest(list, p, n) {
  for (let i = list.length - 1; i >= 0; i--) {
    const b = list[i];
    const w = p.w, h = p.h;
    for (const hd of HAN) {
      const [hx, hy] = handlePos(b, hd, w, h);
      if (Math.abs(p.px - hx) <= 7 && Math.abs(p.py - hy) <= 7) return { idx: i, handle: hd };
    }
    if (p.px >= b.x0 * w - 3 && p.px <= b.x1 * w + 3
        && p.py >= b.y0 * h - 3 && p.py <= b.y1 * h + 3) return { idx: i, handle: null };
  }
  return null;
}

/* ---------------- 雷达图 ---------------- */
function hex2rgba(h, a) {
  h = (h || "").trim();
  if (h.startsWith("rgba") || h.startsWith("rgb")) return h;
  const m = /^#?([0-9a-f]{6})$/i.exec(h);
  if (!m) return `rgba(140,150,255,${a})`;
  const v = parseInt(m[1], 16);
  return `rgba(${(v >> 16) & 255},${(v >> 8) & 255},${v & 255},${a})`;
}

function themeColors() {
  const css = getComputedStyle(document.documentElement);
  const g = k => css.getPropertyValue(k).trim();
  return {
    accent: g("--accent") || "#7c5cff",
    accent2: g("--accent2") || "#22d3ee",
    muted: g("--muted") || "#8a93a7",
    line: g("--line") || "rgba(255,255,255,.08)",
  };
}

function drawRadar(feats, score) {
  const cv = $("#radar");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const C = themeColors();
  const [h1, h2] = heat(score == null ? 0.5 : score);
  const W = cv.width, H = cv.height;
  const cx = W / 2, cy = H / 2 + 6, R = Math.min(W, H) * 0.33;
  ctx.clearRect(0, 0, W, H);
  const n = Math.max(feats.length, 3);
  const ang = i => -Math.PI / 2 + (i * 2 * Math.PI) / n;

  [0.25, 0.5, 0.75, 1].forEach(t => {
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = cx + Math.cos(ang(i)) * R * t, y = cy + Math.sin(ang(i)) * R * t;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath();
    ctx.strokeStyle = C.line;
    ctx.lineWidth = 1.4;
    ctx.stroke();
  });

  for (let i = 0; i < n; i++) {
    const x = cx + Math.cos(ang(i)) * R, y = cy + Math.sin(ang(i)) * R;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y);
    ctx.strokeStyle = C.line; ctx.stroke();
  }

  const grad = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
  grad.addColorStop(0, hex2rgba(h1, .42));
  grad.addColorStop(1, hex2rgba(h2, .30));
  ctx.beginPath();
  feats.forEach((f, i) => {
    const v = Math.max(0.05, Math.min(1, f.composite));
    const x = cx + Math.cos(ang(i)) * R * v, y = cy + Math.sin(ang(i)) * R * v;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.closePath(); ctx.fillStyle = grad; ctx.fill();
  ctx.strokeStyle = hex2rgba(h1, .95); ctx.lineWidth = 2; ctx.stroke();

  feats.forEach((f, i) => {
    const x = cx + Math.cos(ang(i)) * R * Math.max(0.05, Math.min(1, f.composite));
    const y = cy + Math.sin(ang(i)) * R * Math.max(0.05, Math.min(1, f.composite));
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = h1; ctx.fill();

    const lx = cx + Math.cos(ang(i)) * (R + 34), ly = cy + Math.sin(ang(i)) * (R + 30);
    ctx.font = "20px 'Segoe UI','Microsoft YaHei'";
    ctx.fillStyle = C.muted;
    ctx.textAlign = Math.abs(Math.cos(ang(i))) < 0.3 ? "center" : (Math.cos(ang(i)) > 0 ? "left" : "right");
    ctx.textBaseline = "middle";
    const name = f.name.length > 7 ? f.name.slice(0, 7) + "…" : f.name;
    ctx.fillText(name, lx, ly);
  });
}

/* ---------------- 部件库编辑 ---------------- */
function renderEditor() {
  const wrap = $("#featureRows");
  wrap.innerHTML = "";
  state.features.forEach((f, i) => {
    const row = document.createElement("div");
    row.className = "frow";
    row.innerHTML = `
      <input type="text" value="${esc(f.name)}" data-k="name">
      <input type="text" value="${esc(f.prompt)}" data-k="prompt">
      <input type="number" step="0.1" min="0" value="${f.weight}" data-k="weight">
      <label class="toggle"><input type="checkbox" ${f.unique ? "checked" : ""} data-k="unique">专属标识</label>
      <input type="number" step="0.01" min="0.05" max="0.9" value="${f.threshold ?? 0.28}" data-k="threshold">
      <button class="btn ghost small" title="删除">×</button>`;
    $$("input", row).forEach(inp => inp.onchange = () => {
      const k = inp.dataset.k;
      f[k] = k === "unique" ? inp.checked : (k === "weight" || k === "threshold" ? +inp.value : inp.value);
      renderChips();
    });
    $("button", row).onclick = () => {
      state.features.splice(i, 1);
      state.enabled = new Set(state.features.map((_, j) => j));
      renderEditor(); renderChips();
    };
    wrap.appendChild(row);
  });
}

$("#btnAddFeature").onclick = () => {
  state.features.push({ name: "新部件", prompt: "new feature", weight: 2, unique: true, threshold: 0.28, note: "" });
  state.enabled = new Set(state.features.map((_, i) => i));
  renderEditor(); renderChips();
};

$("#btnSaveFeatures").onclick = async () => {
  try {
    const r = await api("/api/features", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: state.features }),
    });
    state.features = r.items;
    state.enabled = new Set(state.features.map((_, i) => i));
    renderChips(); renderEditor();
    toast("已保存");
  } catch (e) { toast("保存失败：" + e.message); }
};

/* ---------------- 校准 ---------------- */
async function loadCalib() {
  try {
    const c = await api("/api/calibration");
    const kp = $("#calibKpis");
    kp.innerHTML = `
      <div class="kpi"><b>${c.count}</b><span>已标注结果</span></div>
      <div class="kpi"><b>${c.labels.same || 0}</b><span>正例（同款）</span></div>
      <div class="kpi"><b>${c.labels.near || 0}</b><span>近例（神似不同）</span></div>
      <div class="kpi"><b>${c.labels.diff || 0}</b><span>负例（无关）</span></div>`;

    const body = $("#calibBody");
    if (!c.count) {
      body.innerHTML = `<div class="empty-state"><div class="ico">📐</div>还没有标注数据。先跑几次比对，在结果页点「标为正例 / 近例 / 负例」。</div>`;
      return;
    }
    let html = `<table><thead><tr><th>指标</th><th>同款 均值±σ</th><th>近例</th><th>无关</th></tr></thead><tbody>`;
    const names = { composite: "部件综合分", cos: "向量 cos", shape_cos: "剪影 cos", patch: "局部 patch", color: "颜色" };
    for (const [k, v] of Object.entries(c.metrics)) {
      const cell = x => x ? `${(x.mean * 100).toFixed(0)} ± ${(x.std * 100).toFixed(0)} <span style="color:var(--muted2)">n=${x.n}</span>` : "—";
      html += `<tr><td>${names[k] || k}</td><td class="num">${cell(v.same)}</td><td class="num">${cell(v.near)}</td><td class="num">${cell(v.diff)}</td></tr>`;
    }
    html += `</tbody></table>`;

    if (Object.keys(c.thresholds).length) {
      html += `<div style="margin-top:18px"><div class="section-head"><h2>建议阈值</h2></div><table><thead><tr>
        <th>指标</th><th>阈值</th><th>TPR</th><th>FPR</th><th>Youden J</th></tr></thead><tbody>`;
      for (const [k, t] of Object.entries(c.thresholds)) {
        html += `<tr><td>${names[k] || k}</td><td class="num">${t.value}</td><td class="num">${(t.tpr * 100).toFixed(0)}%</td>
          <td class="num">${(t.fpr * 100).toFixed(0)}%</td><td class="num">${t.youden_j}</td></tr>`;
      }
      html += `</tbody></table></div>`;
    } else {
      html += `<p class="note">样本还不够给阈值建议：至少需要 5 个同款样本和 5 个非同样本。</p>`;
    }
    body.innerHTML = html;
  } catch (e) { toast("加载校准数据失败：" + e.message); }
}
$("#btnRefreshCalib").onclick = loadCalib;

/* ---------------- 历史 ---------------- */
async function loadHistory() {
  try {
    const r = await api("/api/results");
    const grid = $("#historyGrid");
    if (!r.items.length) {
      grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1"><div class="ico">🗂</div>还没有历史记录</div>`;
      return;
    }
    grid.innerHTML = "";
    r.items.forEach(it => {
      const d = document.createElement("div");
      d.className = "hitem";
      const s = it.design != null ? it.design : (it.similarity != null ? it.similarity : it.score);
      const tr = it.trace != null ? ` · 描图 ${(it.trace * 100).toFixed(0)}` : "";
      d.innerHTML = `<div class="thumbs">
          ${it.thumb_a ? `<img src="${it.thumb_a}">` : ""}${it.thumb_b ? `<img src="${it.thumb_b}">` : ""}
        </div>
        <div class="info"><b>${(s * 100).toFixed(0)}</b><span>设定 · ${it.design_verdict || it.verdict || ""}${tr}</span>
        <span class="pill">${MODE_LABEL[it.mode] || "清单"}</span>
        <div style="flex:1"></div><span>${(it.created_at || "").slice(5, 16)}</span></div>`;
      d.onclick = async () => {
        const full = await api("/api/results/" + it.id);
        state.last = full;
        $$("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.view === "compare"));
        $$("main.view").forEach(v => v.classList.toggle("active", v.id === "view-compare"));
        renderResult(full);
        window.scrollTo({ top: 0, behavior: "smooth" });
      };
      grid.appendChild(d);
    });
  } catch (e) { toast("加载历史失败：" + e.message); }
}
$("#btnRefreshHistory").onclick = loadHistory;

function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

applyMode();
loadStatus();
// 后台预加载模型，首次比对不用等太久
fetch("/api/warmup", { method: "POST" }).catch(() => {});
