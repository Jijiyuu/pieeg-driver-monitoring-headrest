"use strict";
// Driver dashboard: fit-to-drive flow, live state, alert level with sound, fatigue trend.

HR.initTheme(document.getElementById("theme"));
const $ = (id) => document.getElementById(id);
const PHASES = ["SELF_TEST", "CONTACT", "BASELINE", "LIVENESS", "DONE"];
const PHASE_LABEL = { SELF_TEST: "Self-test", CONTACT: "Contact", BASELINE: "Baseline", LIVENESS: "Are you awake?", DONE: "Decision" };
const hist = { t: [], p: [] };
let lastT = 0, speed = 1, lastLevel = 0, overlayDismissedAt = -1e9, baselineStart = null;

// ---------- sound (WebAudio; needs one click) ----------
let audio = null;
$("sound").addEventListener("click", () => {
  audio = audio || new (window.AudioContext || window.webkitAudioContext)();
  audio.resume(); $("sound").textContent = "🔊 Sound on"; beep(880, 0.15);
});
function beep(f, dur, when = 0, vol = 0.2) {
  if (!audio) return;
  const o = audio.createOscillator(), g = audio.createGain();
  o.frequency.value = f; o.connect(g); g.connect(audio.destination);
  const t0 = audio.currentTime + when;
  g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(vol, t0 + 0.01);
  g.gain.exponentialRampToValueAtTime(0.001, t0 + dur); o.start(t0); o.stop(t0 + dur + 0.05);
}
function alertSound(level) {
  if (level === 1) { beep(660, 0.25); beep(880, 0.35, 0.25); }
  if (level === 2) { for (let i = 0; i < 3; i++) { beep(880, 0.18, i * 0.3, 0.3); } }
  if (level === 3) { for (let i = 0; i < 4; i++) { beep(520, 0.4, i * 0.5, 0.35); beep(780, 0.3, i * 0.5 + 0.2, 0.35); } }
}

// ---------- chart ----------
const trend = HR.lineChart($("trend"), { height: 150, ymin: 0, ymax: 1, xmin: () => -10, xlabel: "minutes",
  xfmt: v => Math.abs(v) < 0.05 ? "now" : `${v.toFixed(1)} min`, yfmt: v => HR.fmt(v, 2) });
function drawTrend() {
  trend.set([{ name: "drowsiness", color: HR.css("--series-1"), x: hist.t.map(t => (t - lastT) / 60), y: hist.p }],
    [{ y: 0.52, label: "chime" }, { y: 0.70, label: "vibration" }, { y: 0.85, label: "break" }]);
}

// ---------- updates ----------
function setStatus(el, cls, label) {
  el.className = "status " + cls;
  el.innerHTML = `<span class="dot"></span><span>${label}</span>`;
}
function meter(fill, val, v) {
  const x = (v === null || v === undefined) ? 0 : Math.max(0, Math.min(1, v));
  fill.style.width = (x * 100) + "%"; val.textContent = (v === null || v === undefined) ? "–" : x.toFixed(2);
}
// threshold ticks on the drowsiness track
for (const v of [0.52, 0.70, 0.85]) { const d = document.createElement("div"); d.className = "tick"; d.style.left = (v * 100) + "%"; $("ptrack").appendChild(d); }

function onDecision(m) {
  lastT = m.t;
  $("source").textContent = { sim: "SIMULATION", replay: "REPLAY", live: "LIVE" }[m.source] || m.source;
  $("source").className = "badge " + (m.source === "live" ? "live" : "sim");
  setStatus($("contact"), m.head_present ? "s-good" : "s-none", m.head_present ? `head on headrest · ${m.n_selected} pins` : "head off headrest");
  const src = []; if (m.sources & 1) src.push("EEG"); if (m.sources & 2) src.push("camera pulse"); if (m.sources & 4) src.push("eyelid");
  $("sources").textContent = src.length ? src.join(" + ") : "no source";

  const fit = m.mode === "FIT_CHECK";
  $("fitcard").hidden = !fit; $("statecard").hidden = fit;
  if (fit) {
    const i = PHASES.indexOf(m.phase);
    $("steps").innerHTML = PHASES.map((p, k) => `<span class="step ${k < i ? "done" : k === i ? "now" : ""}">${PHASE_LABEL[p]}</span>`).join("");
    $("prompt").textContent = m.prompt;
    if (m.phase === "BASELINE") { baselineStart = baselineStart ?? m.t; $("progress").style.width = Math.min(100, (m.t - baselineStart) / 30 * 100) + "%"; }
    else $("progress").style.width = (i / (PHASES.length - 1) * 100) + "%";
  } else {
    const [cls, icon, label] = HR.STATUS[m.state] || ["s-none", "?", m.state];
    $("state").textContent = m.mode === "BASELINE" ? "Learning baseline" : label;
    $("stateicon").textContent = icon;
    $("statecard").querySelector(".hero").className = "hero " + cls;
    $("statesub").textContent = m.mode === "BASELINE" ? m.prompt
      : m.state === "NO_CONTACT" ? "Lean back on the headrest to resume EEG monitoring" + ((m.sources & 2) ? " (camera pulse still active)" : "")
      : m.state === "UNCERTAIN" ? "Signal quality too low for a reliable estimate" : `Alert level: ${m.level_name}`;
    document.querySelectorAll("#levels .level").forEach((el, k) => el.classList.toggle("on", k === m.level));
    meter($("pfill"), $("pv"), m.fused_p);
    meter($("afill"), $("av"), m.attention);
    meter($("cfill"), $("cv"), m.fused_conf);
    hist.t.push(m.t); hist.p.push(m.fused_p);
    while (hist.t.length && m.t - hist.t[0] > 600) { hist.t.shift(); hist.p.shift(); }
    drawTrend();
    const sl = m.fatigue_slope;
    $("slope").textContent = sl === null ? "–" : (sl > 0.02 ? "rising" : sl < -0.02 ? "falling" : "steady") + ` (${HR.fmt(sl, 2)} per 10 min)`;
    $("mtt").textContent = m.minutes_to_threshold === null ? "not approaching" : `${m.minutes_to_threshold.toFixed(0)} min`;
    $("mscount").textContent = m.microsleep_count;
    if (m.level !== lastLevel) {
      if (m.level > lastLevel) alertSound(m.level);
      if (m.level === 3 && m.t - overlayDismissedAt > 120) $("overlay").classList.add("show");
      if (m.level < 3) $("overlay").classList.remove("show");
      lastLevel = m.level;
    }
  }
  if (m.fit_to_drive && m.fit_to_drive !== "RUNNING" && m.fit_to_drive !== "UNKNOWN") {
    const cls = { "GO": "s-good", "CAUTION": "s-warning", "NO-GO": "s-critical" }[m.fit_to_drive];
    const icon = { "GO": "✓", "CAUTION": "!", "NO-GO": "✕" }[m.fit_to_drive];
    $("verdict").innerHTML = `<span class="status ${cls}"><span class="dot"></span><span>${icon} ${m.fit_to_drive}</span></span>`;
    $("reasons").innerHTML = (m.fit_reasons || []).map(r => `<li>${r}</li>`).join("") || "<li>all checks passed</li>";
    $("identity").textContent = m.identity;
    if (m.liveness) $("liveness").textContent = m.liveness;
  }
}

function onEvent(e) {
  if (e.kind === "challenge") {
    // the cue is scheduled in stream time; convert with the current stream clock
    const delay = Math.max(0, (e.t_cue - lastT) / speed) * 1000;
    setTimeout(() => {
      beep(1000, 0.25, 0, 0.3);
      if (e.challenge === "eyes_closed") setTimeout(() => beep(700, 0.3, 0, 0.3), 3000);  // "open them at the tone"
    }, delay);
  }
  if (e.kind === "fit_to_drive") $("liveness").textContent = e.liveness;
  if (e.kind === "sim_control" && e.action === "speed") speed = Number(e.value);
}

$("dismiss").addEventListener("click", () => { $("overlay").classList.remove("show"); overlayDismissedAt = lastT; });

HR.connect("driver", (m) => {
  if (m.type === "hello") { speed = m.speed || 1; $("source").textContent = m.mode; }
  if (m.type === "decision") onDecision(m);
  if (m.type === "event") onEvent(m);
}, (ok) => { if (!ok) $("source").textContent = "disconnected"; });
