// ============================================
// CRIMSON CONSOLE — SIH26104
// Full frontend wiring: visual foundation,
// backend integration, risk timeline,
// threat ledger, context sliders, tamper demo
// ============================================

// ---- 1. VISUAL FOUNDATION ----

const root = document.documentElement;

const stops = ["#8A1F1F", "#6F1717", "#420D0D", "#2E0A0A", "#170404"];

function hexToRgb(hex) {
  const c = hex.replace("#", "");
  const f = c.length === 3 ? c.split("").map((x) => x + x).join("") : c;
  const n = parseInt(f, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function mixHex(a, b, t) {
  const ca = hexToRgb(a), cb = hexToRgb(b);
  const c = ca.map((v, i) => Math.round(v + (cb[i] - v) * t));
  return `rgb(${c[0]} ${c[1]} ${c[2]})`;
}

function updateLuminance() {
  const max = document.documentElement.scrollHeight - window.innerHeight;
  const progress = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
  const pos = progress * (stops.length - 1);
  const i = Math.min(Math.floor(pos), stops.length - 2);
  const t = pos - i;
  root.style.setProperty("--bg", mixHex(stops[i], stops[i + 1], t));
}

window.addEventListener("scroll", () => requestAnimationFrame(updateLuminance), { passive: true });
updateLuminance();

// ---- Intersection reveal ----
const revealObserver = new IntersectionObserver(
  (entries) => entries.forEach((e) => { if (e.isIntersecting) e.target.classList.add("is-visible"); }),
  { threshold: 0.18 }
);
document.querySelectorAll("[data-reveal]").forEach((el) => revealObserver.observe(el));

// ---- Magnetic buttons ----
function bindMagnetic() {
  document.querySelectorAll(".magnetic").forEach((btn) => {
    if (btn._magneticBound) return;
    btn._magneticBound = true;
    btn.addEventListener("mousemove", (e) => {
      const r = btn.getBoundingClientRect();
      btn.style.setProperty("--mx", `${(e.clientX - r.left - r.width / 2) * 0.18}px`);
      btn.style.setProperty("--my", `${(e.clientY - r.top - r.height / 2) * 0.18}px`);
    });
    btn.addEventListener("mouseleave", () => {
      btn.style.setProperty("--mx", "0px");
      btn.style.setProperty("--my", "0px");
    });
  });
}
bindMagnetic();

// ---- Mode rail ----
const modeRailButtons = document.querySelectorAll(".mode-btn");
function setMode(mode) {
  modeRailButtons.forEach((b) => b.classList.toggle("is-active", b.dataset.mode === mode));
  const el = document.getElementById("console");
  if (el) el.scrollIntoView({ behavior: "smooth" });
}
document.querySelectorAll("[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

// ---- 2. STATE & BACKEND WIRING ----

const state = {
  sessionId: null,
  profile: "HIGH_VALUE_TRANSFER",
  audioBlob: null,
  cloneBlob: null,
  lastAnalysis: null,
};

const $ = (id) => document.getElementById(id);

const profileSelect = $("profileSelect");
profileSelect.addEventListener("change", (e) => { state.profile = e.target.value; });

// ---- Context slider display ----
const ctxAmount = $("ctxAmount");
const ctxAmountVal = $("ctxAmountVal");
ctxAmount.addEventListener("input", () => {
  const v = parseInt(ctxAmount.value);
  ctxAmountVal.textContent = v >= 100000 ? `\u20B9${(v / 100000).toFixed(1)}L` : `\u20B9${v.toLocaleString("en-IN")}`;
  enableRecompute();
});

$("ctxCaller").addEventListener("change", enableRecompute);
$("ctxGeo").addEventListener("change", enableRecompute);
$("ctxHours").addEventListener("change", enableRecompute);

function enableRecompute() {
  const btn = $("recomputeBtn");
  if (state.sessionId && state.lastAnalysis) {
    btn.disabled = false;
  }
}

function getContextValues() {
  return {
    amount: parseFloat(ctxAmount.value) || 0,
    unknown_caller: $("ctxCaller").checked,
    geo_mismatch: $("ctxGeo").checked,
    off_hours: $("ctxHours").checked,
  };
}

// ---- Session management ----
async function startSession() {
  const formData = new FormData();
  formData.append("profile", state.profile);

  try {
    const res = await fetch("/crimson/session/start", { method: "POST", body: formData });
    const data = await res.json();
    state.sessionId = data.session_id;

    $("sessionId").textContent = data.session_id;
    $("sessionPill").textContent = `SESSION ${data.session_id.slice(0, 6).toUpperCase()}`;
    $("sessionPill").style.borderColor = "var(--paper)";
    $("sessionPill").style.color = "var(--paper)";

    return data.session_id;
  } catch (err) {
    console.error("Failed to start session", err);
  }
}

// ---- Analysis ----
async function analyzeAudio(audioBlob) {
  if (!state.sessionId) await startSession();

  const ctx = getContextValues();
  const formData = new FormData();
  formData.append("session_id", state.sessionId);
  formData.append("audio", audioBlob, "audio.wav");
  formData.append("amount", ctx.amount);
  formData.append("unknown_caller", ctx.unknown_caller);
  formData.append("geo_mismatch", ctx.geo_mismatch);
  formData.append("off_hours", ctx.off_hours);

  $("stateValue").textContent = "ANALYZING";
  $("stateValue").style.color = "var(--paper)";
  $("riskValue").textContent = "...";

  // Show spinner in waveform
  const visual = $("waveformVisual");
  visual.innerHTML = '<span class="loading-spinner"></span><span style="font-size:14px;color:var(--paper-dim);">Processing audio through ML pipeline...</span>';
  visual.style.flexDirection = "column";
  visual.style.gap = "16px";

  try {
    const res = await fetch("/crimson/analyze", { method: "POST", body: formData });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({ detail: "Unknown server error" }));
      throw new Error(errData.detail || `Server responded with ${res.status}`);
    }

    const data = await res.json();
    state.lastAnalysis = data;

    // Update instrument
    updateInstrument(data);
    renderTimeline(data.chunk_series);
    updateTheatre(data.chunk_series);
    updateEvidence(data);
    renderActionBadges(data.chunk_series);

    // Enable recompute button
    $("recomputeBtn").disabled = false;
    $("tamperBtn").disabled = false;

    // Reload ledger
    loadLedger();

  } catch (err) {
    console.error("Analysis failed", err);
    $("stateValue").textContent = "ERROR";
    $("stateValue").style.color = "#FF4444";
    $("riskValue").textContent = "";
    visual.innerHTML = `<span style="font-size:14px;color:#FF4444;">${err.message}</span>`;
  }
}

function updateInstrument(data) {
  const instrument = $("instrument");
  instrument.classList.remove("state-red", "state-yellow", "state-green");

  $("stateValue").textContent = data.final_level;
  $("riskValue").textContent = data.risk_final.toFixed(2);
  $("chunkCount").textContent = data.chunk_series.length;

  const stateEl = $("stateValue");
  if (data.final_level === "RED") {
    stateEl.style.color = "#FF4444";
    instrument.classList.add("state-red");
  } else if (data.final_level === "YELLOW") {
    stateEl.style.color = "#FFAA00";
    instrument.classList.add("state-yellow");
  } else {
    stateEl.style.color = "#22c55e";
    instrument.classList.add("state-green");
  }

  // Restore waveform
  const visual = $("waveformVisual");
  visual.style.flexDirection = "";
  visual.style.gap = "";
  visual.innerHTML = "";
  for (let i = 0; i < 10; i++) {
    const s = document.createElement("span");
    visual.appendChild(s);
  }
}

function renderTimeline(chunks) {
  const wrap = $("riskTimelineWrap");
  const timeline = $("riskTimeline");
  wrap.style.display = "block";
  timeline.innerHTML = "";

  chunks.forEach((c, i) => {
    const bar = document.createElement("div");
    bar.className = "risk-bar";
    bar.dataset.level = c.level;
    bar.dataset.risk = c.risk.toFixed(2);
    bar.title = `Chunk ${c.chunk_id}: ${c.risk.toFixed(3)} (${c.level})`;
    // Animate: start at 0, grow to actual height
    bar.style.height = "0%";

    timeline.appendChild(bar);

    // Staggered animation
    setTimeout(() => {
      bar.style.height = `${Math.max(8, c.risk * 100)}%`;
    }, i * 80);
  });
}

function updateTheatre(chunks) {
  if (!chunks.length) return;
  const last = chunks[chunks.length - 1];
  $("sAudio").textContent = last.s_audio.toFixed(3);
  $("sPros").textContent = last.s_pros.toFixed(3);
  $("sId").textContent = last.s_id != null ? last.s_id.toFixed(3) : "\u2014";
  $("ctx").textContent = last.ctx.toFixed(3);
  $("riskTotal").textContent = last.risk.toFixed(3);
}

function updateEvidence(data) {
  $("evidenceId").textContent = data.evidence_id;
  $("chainState").textContent = data.tx_hash && !data.tx_hash.startsWith("0x00") ? "ANCHORED" : "MOCK";
  $("shaValue").textContent = data.sha256;
  $("txValue").textContent = data.tx_hash || "MOCK_TX";
  $("verifyStatus").textContent = "UNVERIFIED";
  $("verifyStatus").style.color = "var(--paper-dim)";
  $("evidenceNote").textContent = "";
}

function renderActionBadges(chunks) {
  const list = $("actionList");
  if (!chunks.length) {
    list.innerHTML = '<span class="action-empty">None</span>';
    return;
  }

  // Collect unique actions from the last chunk
  const last = chunks[chunks.length - 1];
  const actions = last.actions || [];

  if (actions.length === 0) {
    list.innerHTML = '<span class="action-empty">None</span>';
    return;
  }

  list.innerHTML = "";
  actions.forEach((a) => {
    const badge = document.createElement("span");
    badge.className = `action-badge badge-${a}`;
    badge.textContent = a.replace(/_/g, " ");
    list.appendChild(badge);
  });
}

// ---- File upload ----
const audioInput = $("audioInput");
const fileDrop = $("fileDrop");

audioInput.addEventListener("change", async (e) => {
  if (e.target.files.length > 0) {
    state.audioBlob = e.target.files[0];
    fileDrop.querySelector("span").textContent = state.audioBlob.name;
    // New session for each upload
    state.sessionId = null;
    await analyzeAudio(state.audioBlob);
  }
});

// ---- Microphone ----
const micToggle = $("micToggle");
let mediaRecorder;
let audioChunks = [];

micToggle.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    micToggle.textContent = "Enable Microphone";
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
    mediaRecorder.onstop = async () => {
      const blob = new Blob(audioChunks, { type: "audio/wav" });
      state.audioBlob = blob;
      state.sessionId = null;
      await analyzeAudio(blob);
      stream.getTracks().forEach((t) => t.stop());
    };

    mediaRecorder.start();
    micToggle.textContent = "Stop Recording";
  } catch (err) {
    console.error("Mic access denied", err);
    alert("Microphone access denied. Please allow mic access.");
  }
});

// ---- Clone Lab ----
const cloneBtn = $("cloneBtn");
const attackBtn = $("attackBtn");
const cloneReference = $("cloneReference");
const cloneText = $("cloneText");

cloneBtn.addEventListener("click", async () => {
  if (!cloneReference.files.length) {
    alert("Please upload a reference audio first.");
    return;
  }

  const formData = new FormData();
  formData.append("reference_audio", cloneReference.files[0]);
  formData.append("text", cloneText.value);
  cloneBtn.textContent = "Generating...";

  try {
    const res = await fetch("/crimson/clone", { method: "POST", body: formData });
    const blob = await res.blob();
    state.cloneBlob = blob;

    const player = $("clonePlayer");
    player.src = URL.createObjectURL(blob);
    player.style.display = "block";
    attackBtn.disabled = false;
    cloneBtn.textContent = "Generate Clone";
  } catch (err) {
    console.error("Clone failed", err);
    cloneBtn.textContent = "Generate Clone";
  }
});

attackBtn.addEventListener("click", async () => {
  if (!state.cloneBlob) return;
  state.sessionId = null;
  await startSession();
  await analyzeAudio(state.cloneBlob);
});

// ---- Evidence Verify ----
const verifyBtn = $("verifyBtn");
verifyBtn.addEventListener("click", async () => {
  const evidenceId = $("evidenceId").textContent;
  if (!evidenceId || evidenceId === "\u2014") return;

  verifyBtn.textContent = "Verifying...";
  try {
    const res = await fetch(`/v1/evidence/${evidenceId}/verify`);
    const data = await res.json();
    const statusEl = $("verifyStatus");

    if (data.match) {
      statusEl.textContent = "MATCH \u2713";
      statusEl.style.color = "#22c55e";
      $("evidenceNote").textContent = "Integrity verified. Computed hash matches stored hash and on-chain anchor.";
      $("evidenceNote").style.color = "#22c55e";
    } else {
      statusEl.textContent = "MISMATCH \u2717";
      statusEl.style.color = "#FF4444";
      $("evidenceNote").textContent = "TAMPERING DETECTED. Computed hash does not match stored hash.";
      $("evidenceNote").style.color = "#FF4444";
    }
  } catch (err) {
    console.error("Verify failed", err);
  } finally {
    verifyBtn.textContent = "Verify Evidence";
  }
});

// ---- Tamper Evidence ----
const tamperBtn = $("tamperBtn");
tamperBtn.addEventListener("click", async () => {
  if (!state.sessionId) return;

  tamperBtn.textContent = "Tampering...";
  try {
    const res = await fetch(`/crimson/sessions/${state.sessionId}/tamper`, { method: "POST" });
    const data = await res.json();

    $("evidenceNote").textContent = "Evidence bundle tampered (1 byte flipped). Click Verify to detect.";
    $("evidenceNote").style.color = "#FFAA00";
    $("verifyStatus").textContent = "TAMPERED";
    $("verifyStatus").style.color = "#FFAA00";
  } catch (err) {
    console.error("Tamper failed", err);
  } finally {
    tamperBtn.textContent = "Tamper Evidence";
  }
});

// ---- Recompute with Context ----
$("recomputeBtn").addEventListener("click", async () => {
  if (!state.sessionId) return;

  const ctx = getContextValues();
  const formData = new FormData();
  formData.append("session_id", state.sessionId);
  formData.append("amount", ctx.amount);
  formData.append("unknown_caller", ctx.unknown_caller);
  formData.append("geo_mismatch", ctx.geo_mismatch);
  formData.append("off_hours", ctx.off_hours);

  $("recomputeBtn").textContent = "Recomputing...";

  try {
    const res = await fetch("/crimson/recompute", { method: "POST", body: formData });
    const data = await res.json();
    state.lastAnalysis = data;

    updateInstrument(data);
    renderTimeline(data.chunk_series);
    updateTheatre(data.chunk_series);
    updateEvidence(data);
    renderActionBadges(data.chunk_series);
    loadLedger();
  } catch (err) {
    console.error("Recompute failed", err);
  } finally {
    $("recomputeBtn").textContent = "Recompute Risk";
  }
});

// ---- 3. THREAT LEDGER ----

async function loadLedger() {
  try {
    const res = await fetch("/crimson/sessions");
    const sessions = await res.json();

    const tbody = $("ledgerBody");

    if (!sessions.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="empty-state">No sessions yet. Analyze audio to populate the ledger.</td></tr>';
      return;
    }

    tbody.innerHTML = "";
    sessions.forEach((s) => {
      const tr = document.createElement("tr");

      const levelClass = s.final_level ? `level-${s.final_level}` : "";
      const levelText = s.final_level || "PENDING";
      const riskText = s.risk_final != null ? s.risk_final.toFixed(3) : "\u2014";
      const sha = s.sha256 ? s.sha256.slice(0, 16) + "\u2026" : "\u2014";
      const tx = s.tx_hash ? s.tx_hash.slice(0, 16) + "\u2026" : "\u2014";
      const txLabel = s.tx_hash && s.tx_hash.startsWith("0x") && !s.tx_hash.startsWith("0x00") ? "MOCK" : "MOCK";

      tr.innerHTML = `
        <td style="font-family:monospace;font-size:12px;">${s.session_id}</td>
        <td>${s.profile || "\u2014"}</td>
        <td><span class="level-badge ${levelClass}">${levelText}</span></td>
        <td style="font-variant-numeric:tabular-nums;">${riskText}</td>
        <td>${s.chunk_count || 0}</td>
        <td class="hash-cell" title="${s.sha256 || ""}">${sha}</td>
        <td class="hash-cell" title="${s.tx_hash || ""}">${tx}</td>
        <td>
          <div class="ledger-actions">
            ${s.evidence_id ? `<button class="ledger-btn" onclick="ledgerVerify('${s.evidence_id}', this)">Verify</button>` : ""}
            ${s.evidence_id ? `<button class="ledger-btn ledger-tamper" onclick="ledgerTamper('${s.session_id}', '${s.evidence_id}', this)">Tamper</button>` : ""}
          </div>
        </td>
      `;
      tbody.appendChild(tr);
    });

    bindMagnetic();
  } catch (err) {
    console.error("Failed to load ledger", err);
  }
}

// Global functions for ledger button onclick handlers
window.ledgerVerify = async function (evidenceId, btn) {
  const origText = btn.textContent;
  btn.textContent = "...";
  try {
    const res = await fetch(`/v1/evidence/${evidenceId}/verify`);
    const data = await res.json();
    if (data.match) {
      btn.textContent = "MATCH \u2713";
      btn.style.color = "#22c55e";
      btn.style.borderColor = "#22c55e";
    } else {
      btn.textContent = "MISMATCH \u2717";
      btn.style.color = "#FF4444";
      btn.style.borderColor = "#FF4444";
    }
  } catch (err) {
    btn.textContent = "Error";
    console.error(err);
  }
};

window.ledgerTamper = async function (sessionId, evidenceId, btn) {
  btn.textContent = "...";
  try {
    await fetch(`/crimson/sessions/${sessionId}/tamper`, { method: "POST" });
    btn.textContent = "Tampered!";
    btn.style.color = "#FFAA00";
    btn.style.borderColor = "#FFAA00";

    // Find the verify button in same row and auto-click it
    const row = btn.closest("tr");
    const verifyBtnEl = row.querySelector(".ledger-btn:not(.ledger-tamper)");
    if (verifyBtnEl) {
      setTimeout(() => window.ledgerVerify(evidenceId, verifyBtnEl), 500);
    }
  } catch (err) {
    btn.textContent = "Error";
    console.error(err);
  }
};

// Load ledger on page load
loadLedger();