// Shared helpers: WebSocket with reconnect, CSS tokens, DPR-aware canvas, small line chart with hover.
"use strict";

const HR = {};

HR.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

HR.connect = function (view, onMsg, onState) {
  let ws, timer;
  const open = () => {
    ws = new WebSocket(`ws://${location.host}/ws?view=${view}`);
    ws.onopen = () => { onState && onState(true); timer = setInterval(() => ws.readyState === 1 && ws.send("ping"), 5000); };
    ws.onmessage = (ev) => { try { onMsg(JSON.parse(ev.data)); } catch (e) { console.error(e); } };
    ws.onclose = () => { onState && onState(false); clearInterval(timer); setTimeout(open, 1000); };
  };
  open();
};

HR.post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) }).then(r => r.json());

HR.canvas = function (cv, heightCss) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth;
  cv.style.height = heightCss + "px";
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(heightCss * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(heightCss * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, heightCss);
  return { ctx, w, h: heightCss };
};

HR.fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);

// Line chart: series = [{name, color, x:[], y:[], dash?}], refs = [{y, label}] (horizontal reference lines).
// One y-axis only. Hover: vertical crosshair + tooltip with all series at the nearest x.
HR.lineChart = function (host, opts) {
  const cv = document.createElement("canvas");
  const tip = document.createElement("div");
  tip.className = "tooltip";
  host.classList.add("chart");
  host.appendChild(cv); host.appendChild(tip);
  const st = { series: [], refs: [], hoverX: null };
  const pad = { l: 40, r: 64, t: 8, b: 22 };
  function draw() {
    const { ctx, w, h } = HR.canvas(cv, opts.height || 160);
    const xs = st.series.flatMap(s => s.x), ys = st.series.flatMap(s => s.y).filter(v => v !== null && isFinite(v));
    if (!xs.length) { ctx.fillStyle = HR.css("--text-secondary"); ctx.font = "12px system-ui"; ctx.fillText("waiting for data…", pad.l, h / 2); return; }
    const x0 = opts.xmin !== undefined ? opts.xmin(xs) : Math.min(...xs), x1 = Math.max(...xs);
    const y0 = opts.ymin !== undefined ? opts.ymin : Math.min(...ys), y1 = opts.ymax !== undefined ? opts.ymax : Math.max(...ys);
    const X = v => pad.l + (v - x0) / Math.max(x1 - x0, 1e-9) * (w - pad.l - pad.r);
    const Y = v => pad.t + (1 - (v - y0) / Math.max(y1 - y0, 1e-9)) * (h - pad.t - pad.b);
    ctx.font = "11px system-ui";
    // grid + y ticks (recessive)
    ctx.strokeStyle = HR.css("--grid"); ctx.fillStyle = HR.css("--text-secondary"); ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const v = y0 + (y1 - y0) * i / 4, y = Y(v);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillText((opts.yfmt || (v => v.toFixed(1)))(v), 4, y + 4);
    }
    ctx.fillText((opts.xfmt || (v => v.toFixed(0)))(x0), pad.l, h - 6);
    const xl = (opts.xfmt || (v => v.toFixed(0)))(x1); ctx.fillText(xl, w - pad.r - ctx.measureText(xl).width, h - 6);
    if (opts.xlabel) ctx.fillText(opts.xlabel, (w - ctx.measureText(opts.xlabel).width) / 2, h - 6);
    // reference lines, labelled at the right end
    for (const r of st.refs) {
      ctx.setLineDash([4, 4]); ctx.strokeStyle = HR.css("--text-secondary");
      ctx.beginPath(); ctx.moveTo(pad.l, Y(r.y)); ctx.lineTo(w - pad.r, Y(r.y)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillText(r.label, w - pad.r + 4, Y(r.y) + 4);
    }
    // series, 2px lines, direct label at the end
    for (const s of st.series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.setLineDash(s.dash || []);
      ctx.beginPath(); let pen = false;
      for (let i = 0; i < s.x.length; i++) {
        const v = s.y[i];
        if (v === null || !isFinite(v)) { pen = false; continue; }
        const px = X(s.x[i]), py = Y(Math.min(Math.max(v, y0), y1));
        pen ? ctx.lineTo(px, py) : ctx.moveTo(px, py); pen = true;
      }
      ctx.stroke(); ctx.setLineDash([]);
      if (st.series.length > 1 && s.y.length && opts.directLabels !== false) {
        const lastV = s.y[s.y.length - 1];
        if (lastV !== null && isFinite(lastV)) { ctx.fillStyle = HR.css("--text-primary"); ctx.fillText(s.name, w - pad.r + 4, Y(lastV) + 4); }
      }
    }
    // hover crosshair
    if (st.hoverX !== null) {
      const xv = x0 + (st.hoverX - pad.l) / (w - pad.l - pad.r) * (x1 - x0);
      ctx.strokeStyle = HR.css("--text-secondary"); ctx.beginPath(); ctx.moveTo(st.hoverX, pad.t); ctx.lineTo(st.hoverX, h - pad.b); ctx.stroke();
      const rows = st.series.map(s => {
        let bi = 0, bd = Infinity;
        for (let i = 0; i < s.x.length; i++) { const d = Math.abs(s.x[i] - xv); if (d < bd) { bd = d; bi = i; } }
        return { name: s.name, color: s.color, v: s.y[bi], x: s.x[bi] };
      });
      tip.innerHTML = `<div class="muted">${(opts.xfmt || (v => v.toFixed(1)))(rows[0].x)}${opts.xunit || ""}</div>` +
        rows.map(r => `<div><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${r.color};margin-right:6px"></span>${r.name}: <b>${(opts.yfmt || (v => HR.fmt(v)))(r.v)}</b></div>`).join("");
      tip.style.display = "block";
      tip.style.left = Math.min(st.hoverX + 12, w - 160) + "px"; tip.style.top = "8px";
    } else tip.style.display = "none";
  }
  cv.addEventListener("mousemove", e => { const r = cv.getBoundingClientRect(); st.hoverX = Math.max(pad.l, Math.min(e.clientX - r.left, r.width - pad.r)); draw(); });
  cv.addEventListener("mouseleave", () => { st.hoverX = null; draw(); });
  window.addEventListener("resize", draw);
  return { set(series, refs) { st.series = series; st.refs = refs || []; draw(); }, draw };
};

// Theme toggle (dark default)
HR.initTheme = function (btn) {
  const saved = localStorage.getItem("hr-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  btn && btn.addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = t; localStorage.setItem("hr-theme", t);
    window.dispatchEvent(new Event("resize"));
  });
};

HR.STATUS = {  // status class + icon for every driver state (never color alone)
  ALERT: ["s-good", "✓", "Alert"], MILD: ["s-warning", "!", "Mildly drowsy"], DROWSY: ["s-serious", "⚠", "Drowsy"],
  MICROSLEEP: ["s-critical", "⛔", "Microsleep"], NO_CONTACT: ["s-none", "○", "Head off headrest"],
  UNCERTAIN: ["s-none", "?", "Uncertain"], BASELINE: ["s-none", "…", "Learning baseline"],
};
HR.LEVEL_CLASS = ["s-good", "s-warning", "s-serious", "s-critical"];
