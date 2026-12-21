"use strict";
// Engineer view: traces, spectrum, accelerometer, contact map/table, decision, sync, events, CAN, sim controls.

HR.initTheme(document.getElementById("theme"));
const $ = (id) => document.getElementById(id);
let snap = null, uvPerRow = 40, recording = false, xAuto = true;
const STATE_COLOR = { good: "--good", fair: "--warning", poor: "--serious", off: null };
const STATE_GLYPH = { good: "", fair: "", poor: "", off: "" };

// ---------- controls ----------
$("road").addEventListener("change", e => HR.post("/api/sim", { action: "road", value: e.target.value }));
$("xs").addEventListener("input", e => { xAuto = false; $("xv").textContent = e.target.value; HR.post("/api/sim", { action: "drowsiness", value: Number(e.target.value) }); });
$("xauto").addEventListener("click", () => { xAuto = true; $("xv").textContent = "auto"; HR.post("/api/sim", { action: "drowsiness", value: null }); });
document.querySelectorAll("button[data-a]").forEach(b => b.addEventListener("click", () => HR.post("/api/sim", { action: b.dataset.a })));
$("boff").addEventListener("click", () => HR.post("/api/sim", { action: "board_contact", board: Number($("bsel").value), on: false }));
$("bon").addEventListener("click", () => HR.post("/api/sim", { action: "board_contact", board: Number($("bsel").value), on: true }));
$("speed").addEventListener("change", e => HR.post("/api/sim", { action: "speed", value: Number(e.target.value) }));
$("rec").addEventListener("click", async () => {
  if (!recording) { const r = await HR.post("/api/record/start", {}); recording = true; $("rec").textContent = "■ Stop"; log(`recording → ${r.path}`); }
  else { const r = await HR.post("/api/record/stop", {}); recording = false; $("rec").textContent = "● Record"; log(`saved ${r.path}`); }
});
$("mark").addEventListener("click", () => { HR.post("/api/marker", { text: $("marker").value }); $("marker").value = ""; });
$("zoomin").addEventListener("click", () => { uvPerRow = Math.max(5, uvPerRow / 2); drawTraces(); });
$("zoomout").addEventListener("click", () => { uvPerRow = Math.min(640, uvPerRow * 2); drawTraces(); });
$("onlysel").addEventListener("change", () => drawTraces());
$("tmap").addEventListener("click", () => { $("mapwrap").hidden = false; $("tabwrap").hidden = true; $("tmap").classList.add("active"); $("ttab").classList.remove("active"); });
$("ttab").addEventListener("click", () => { $("mapwrap").hidden = true; $("tabwrap").hidden = false; $("ttab").classList.add("active"); $("tmap").classList.remove("active"); });

function log(s) { const el = $("log"); el.innerHTML += `<div>${s}</div>`; el.scrollTop = el.scrollHeight; }

// ---------- traces ----------
function drawTraces() {
  if (!snap || !snap.clean) return;
  const rows = snap.clean.map((y, i) => ({ y, i })).filter(r => !$("onlysel").checked || (snap.selected && snap.selected[r.i]));
  const rowH = 14, H = Math.max(60, rows.length * rowH + 10);
  const { ctx, w } = HR.canvas($("traces"), H);
  const L = 40, n = rows.length ? rows[0].y.length : 0;
  ctx.font = "10px system-ui";
  rows.forEach((r, k) => {
    const yc = 8 + k * rowH + rowH / 2;
    const st = snap.state ? snap.state[r.i] : "good";
    ctx.fillStyle = HR.css("--text-secondary"); ctx.fillText(snap.labels[r.i], 2, yc + 3);
    ctx.strokeStyle = snap.selected && snap.selected[r.i] ? HR.css("--text-primary") : HR.css("--text-secondary");
    ctx.lineWidth = 1; ctx.beginPath(); let pen = false;
    for (let j = 0; j < n; j++) {
      const v = r.y[j]; if (v === null) { pen = false; continue; }
      const x = L + j / (n - 1) * (w - L - 4), y = yc - Math.max(-1, Math.min(1, v / uvPerRow)) * rowH / 2;
      pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true;
    }
    ctx.stroke();
    if (st === "off") { ctx.fillStyle = HR.css("--text-secondary"); ctx.fillText("off", w - 22, yc + 3); }
  });
  $("scale").textContent = `· row = ±${uvPerRow / 2} µV · ${rows.length} pins`;
}

// ---------- spectrum / accelerometer ----------
const spec = HR.lineChart($("spec"), { height: 170, xunit: " Hz", xlabel: "frequency (Hz)", xfmt: v => v.toFixed(1), yfmt: v => HR.fmt(v, 2), xmin: () => 0 });
const acc = HR.lineChart($("acc"), { height: 120, xunit: " s", xlabel: "time (s)", xfmt: v => v.toFixed(2), yfmt: v => HR.fmt(v, 2), directLabels: false });

// ---------- contact map ----------
function drawMap() {
  if (!snap || !snap.pos) return;
  const svg = $("map");
  let html = "";
  snap.pos.forEach((p, i) => {
    const st = snap.state ? snap.state[i] : "off";
    const c = STATE_COLOR[st] ? `var(${STATE_COLOR[st]})` : "none";
    const sel = snap.selected && snap.selected[i];
    html += `<circle data-i="${i}" cx="${p[0]}" cy="${-p[1]}" r="2.6" fill="${c}" stroke="${sel ? "var(--text-primary)" : "var(--text-secondary)"}" stroke-width="${sel ? 0.9 : 0.5}"/>`;
  });
  svg.innerHTML = html + `<text x="-45" y="24" font-size="5" fill="var(--text-secondary)" text-anchor="middle">left</text>
    <text x="0" y="8" font-size="5" fill="var(--text-secondary)" text-anchor="middle">centre</text>
    <text x="45" y="24" font-size="5" fill="var(--text-secondary)" text-anchor="middle">right</text>`;
  // table view (same data, accessible)
  let t = `<tr><th>pin</th><th>state</th><th class="num">contact</th><th class="num">usab.</th><th class="num">RMS µV</th><th class="num">50 Hz µV</th><th class="num">EMG µV</th><th class="num">motion µV</th><th>sel</th></tr>`;
  snap.labels.forEach((lab, i) => {
    t += `<tr><td>${lab}</td><td>${STATE_GLYPH[snap.state[i]]} ${snap.state[i]}</td><td class="num">${HR.fmt(snap.contact[i])}</td><td class="num">${HR.fmt(snap.usability[i])}</td>
      <td class="num">${HR.fmt(snap.rms[i], 1)}</td><td class="num">${HR.fmt(snap.line[i], 1)}</td><td class="num">${HR.fmt(snap.emg[i], 1)}</td>
      <td class="num">${HR.fmt(snap.motion_rms[i], 2)}</td><td>${snap.selected[i] ? "✓" : ""}</td></tr>`;
  });
  $("qtab").innerHTML = t;
}
$("map").addEventListener("mousemove", e => {
  const i = e.target.dataset && e.target.dataset.i;
  const tip = $("maptip");
  if (i === undefined || !snap) { tip.style.display = "none"; return; }
  tip.innerHTML = `<b>${snap.labels[i]}</b> ${STATE_GLYPH[snap.state[i]]} ${snap.state[i]}${snap.selected[i] ? " · selected" : ""}<br>
    contact ${HR.fmt(snap.contact[i])} · usability ${HR.fmt(snap.usability[i])}<br>
    RMS ${HR.fmt(snap.rms[i], 1)} µV · 50 Hz ${HR.fmt(snap.line[i], 1)} µV · EMG ${HR.fmt(snap.emg[i], 1)} µV`;
  const r = $("map").getBoundingClientRect(), host = $("map").parentElement.parentElement.getBoundingClientRect();
  tip.style.display = "block"; tip.style.left = (e.clientX - host.left + 12) + "px"; tip.style.top = (e.clientY - host.top + 12) + "px";
});
$("map").addEventListener("mouseleave", () => { $("maptip").style.display = "none"; });

// ---------- decision / sync ----------
function showDecision(m) {
  const kv = [["mode / phase", `${m.mode} / ${m.phase}`], ["state", m.state], ["level", `${m.level} (${m.level_name}) ${m.alert_reason || ""}`],
    ["drowsiness p (EEG)", HR.fmt(m.drowsiness)], ["fused p / conf", `${HR.fmt(m.fused_p)} / ${HR.fmt(m.fused_conf)}`],
    ["(θ+α)/β vs baseline", HR.fmt(m.di_ratio)], ["attention", HR.fmt(m.attention)], ["fatigue (slope/10 min)", `${HR.fmt(m.fatigue)} (${HR.fmt(m.fatigue_slope)})`],
    ["microsleep", `${m.microsleep ? "ACTIVE" : "no"} · count ${m.microsleep_count}`], ["head / pins", `${m.head_present} / ${m.n_selected}`],
    ["ADAS flags", m.adas_flags], ["fit-to-drive", `${m.fit_to_drive} ${(m.fit_reasons || []).join("; ")}`],
    ["processing", `${HR.fmt(m.proc_ms, 1)} ms / hop`], ["stream t", `${HR.fmt(m.t, 1)} s`]];
  $("dec").innerHTML = kv.map(([k, v]) => `<span class="k">${k}</span><span>${v}</span>`).join("");
  $("summary").textContent = `${m.state} · level ${m.level} · conf ${HR.fmt(m.fused_conf)} · ${HR.fmt(m.proc_ms, 1)} ms`;
  $("source").textContent = { sim: "SIMULATION", replay: "REPLAY", live: "LIVE" }[m.source] || m.source;
  $("source").className = "badge " + (m.source === "live" ? "live" : "sim");
  $("simctl").style.display = m.source === "sim" ? "" : "none";
  if (m.sync) {
    $("sync").innerHTML = `<tr><th>board</th><th>pos.</th><th class="num">rx</th><th class="num">lost %</th><th class="num">drift ppm</th><th class="num">bad B</th></tr>` +
      m.sync.map(s => `<tr><td>${s.board}</td><td>${s.position}</td><td class="num">${s.received}</td><td class="num">${HR.fmt(s.loss_pct, 2)}</td>
        <td class="num">${HR.fmt(s.drift_ppm, 1)}</td><td class="num">${s.bad_bytes}</td></tr>`).join("");
  }
}

function onEngineer(m) {
  snap = m;
  drawTraces(); drawMap();
  if (m.spectrum) spec.set([{ name: "now", color: HR.css("--series-1"), x: m.spectrum.f, y: m.spectrum.logp }], []);
  if (m.acc && m.acc[0]) {
    const n = m.acc[0].length, x = Array.from({ length: n }, (_, i) => i / m.fs);
    acc.set(["x", "y", "z"].map((a, k) => ({ name: a, color: HR.css(`--series-${k + 1}`), x, y: m.acc[k] })));
  }
  if (m.can_log) $("can").innerHTML = m.can_log.map(l => `<div>${l}</div>`).join("");
}

fetch("/api/events").then(r => r.json()).then(evs => evs.forEach(m =>
  log(`${HR.fmt(m.t, 1)} s  ${m.kind} ${JSON.stringify(Object.fromEntries(Object.entries(m).filter(([k]) => !["type", "t", "kind", "wall"].includes(k))))}`)));

HR.connect("engineer", (m) => {
  if (m.type === "decision") showDecision(m);
  if (m.type === "engineer") onEngineer(m);
  if (m.type === "event") log(`${HR.fmt(m.t, 1)} s  ${m.kind} ${JSON.stringify(Object.fromEntries(Object.entries(m).filter(([k]) => !["type", "t", "kind", "wall"].includes(k))))}`);
  if (m.type === "hello" && m.recording) { recording = true; $("rec").textContent = "■ Stop"; }
});
window.addEventListener("resize", () => { drawTraces(); });
