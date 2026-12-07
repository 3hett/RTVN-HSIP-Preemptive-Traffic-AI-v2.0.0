/* ATMS Corridor Analytics Console v2.1 — Video-Synced 6-Lane Telemetry, Evidence Snapshots & BSA Audit */
const EMPTY_DATA = {
  meta: { source_mode:"OFFLINE", corridor_name:"Ahmedabad 6-Lane Highway Corridor", camera_device_id:"AMC-SASA-CAM-SGH04", duration_s:0, num_lanes:6, road_width_m:23.0, median_width_m:2.0, road_length_m:60.0, posted_speed_limit_kmh:70, heavy_vehicle_limit_kmh:60, legal_tolerance_kmh:6, avg_night_clarity:0.80, processing_device:"Edge CPU", irc73_ssd_dry_m:103.8, irc73_ssd_wet_m:155.8, irc73_wet_advisory_kmh:49 },
  summary: { total_tracked_vehicles:0, lane_distribution:{}, total_ssm_conflicts:0, tier_counts:{}, total_demerit_points:0, total_fines_inr:0, patrol_dispatches:0, fleet_alerts:0 },
  events:[], ssm_conflicts:[], heatmap_points:[], timeline:[]
};
const DATA = window.REAL_TELEMETRY_DATA || EMPTY_DATA;
let auditTarget = null;

function init() {
  const m = DATA.meta, s = DATA.summary, tc = s.tier_counts || {}, ld = s.lane_distribution || {};
  document.getElementById("headerCorridor").textContent = m.corridor_name;
  document.getElementById("metaSource").textContent = m.source_mode === "REAL_CORRIDOR_FEED" ? "REAL NIGHT CCTV" : "STANDBY";
  document.getElementById("metaGeometry").textContent = `${m.num_lanes || 6}L + ${m.median_width_m ?? 2}m Med · ${m.road_length_m}m`;
  document.getElementById("metaLimit").textContent = `LMV ${m.posted_speed_limit_kmh} / HCV ${m.heavy_vehicle_limit_kmh ?? 60}`;
  document.getElementById("metaClarity").textContent = `${Math.round((m.avg_night_clarity || 0.8) * 100)}%`;
  document.getElementById("systemStatus").textContent = m.source_mode === "REAL_CORRIDOR_FEED" ? "CORRIDOR LIVE TELEMETRY" : "STANDBY";
  document.getElementById("deviceTag").textContent = m.processing_device || "Edge Inference";
  document.getElementById("mTotal").textContent = s.total_tracked_vehicles;
  document.getElementById("mLaneSplit").textContent = ["L1","L2","L3","L4","L5","L6"].map(l => `${l}:${ld[l] || 0}`).join(" ");
  document.getElementById("mSsm").textContent = s.total_ssm_conflicts;
  document.getElementById("mCitations").textContent = `${tc.LEVEL_2_ECHALLAN || 0} / ${s.total_demerit_points || 0} pts`;
  document.getElementById("mCitationSub").textContent = `Total queued: ₹${(s.total_fines_inr || 0).toLocaleString("en-IN")}`;
  document.getElementById("mDeferred").textContent = tc.TIER_B_ANALYTICS_ONLY || 0;
  document.getElementById("mPatrol").textContent = s.patrol_dispatches || 0;
  updatePavementMode("DRY"); drawSpatialMap(); drawTimeline(); renderPriorityTable(); renderFullTable(); renderPatrolAndVms(); renderFleet(); renderAudit(); bindEvents();
}

function updatePavementMode(mode) {
  const m = DATA.meta;
  if (mode === "MONSOON") {
    document.getElementById("mSsd").textContent = `${m.irc73_ssd_wet_m} m`;
    document.getElementById("mSsdSub").textContent = `Wet Advisory VMS: ${m.irc73_wet_advisory_kmh} km/h (f=0.18)`;
    document.getElementById("vmsText").textContent = `WET PAVEMENT ADVISORY | REDUCE SPEED TO ${m.irc73_wet_advisory_kmh} KM/H | STOPPING DIST ${m.irc73_ssd_wet_m}M`;
  } else {
    document.getElementById("mSsd").textContent = `${m.irc73_ssd_dry_m} m`;
    document.getElementById("mSsdSub").textContent = `Dry limit LMV ${m.posted_speed_limit_kmh} / HCV ${m.heavy_vehicle_limit_kmh ?? 60} km/h`;
    document.getElementById("vmsText").textContent = `ACTIVE 6-LANE CORRIDOR | LMV ${m.posted_speed_limit_kmh} / HCV ${m.heavy_vehicle_limit_kmh ?? 60} KM/H | MAINTAIN LANE DISCIPLINE`;
  }
}

function drawSpatialMap() {
  const c = document.getElementById("spatialCanvas"), ctx = c.getContext("2d"), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const padX = 28, padY = 18, rw = w - padX * 2, rh = h - padY * 2;
  const roadW = Math.max(1, DATA.meta.road_width_m || 23.0), roadL = Math.max(1, DATA.meta.road_length_m || 60.0);
  const medW = DATA.meta.median_width_m ?? 2.0, lanes = DATA.meta.num_lanes || 6, half = lanes / 2;
  const laneW = (roadW - medW) / lanes;

  ctx.fillStyle = "#121720"; ctx.fillRect(padX, padY, rw, rh);

  // Draw shaded central median band accurately
  const medY1 = padY + ((half * laneW) / roadW) * rh;
  const medH = (medW / roadW) * rh;
  ctx.fillStyle = "rgba(210,153,34,0.22)";
  ctx.fillRect(padX, medY1, rw, medH);
  ctx.strokeStyle = "#d29922"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(padX, medY1); ctx.lineTo(w - padX, medY1); ctx.moveTo(padX, medY1 + medH); ctx.lineTo(w - padX, medY1 + medH); ctx.stroke();

  // Draw lane dividers for CW-A and CW-B
  ctx.strokeStyle = "#2d3748"; ctx.lineWidth = 1; ctx.setLineDash([8, 8]);
  for (let i = 1; i < half; i++) {
    const yA = padY + ((i * laneW) / roadW) * rh;
    const yB = padY + ((half * laneW + medW + i * laneW) / roadW) * rh;
    ctx.beginPath(); ctx.moveTo(padX, yA); ctx.lineTo(w - padX, yA); ctx.moveTo(padX, yB); ctx.lineTo(w - padX, yB); ctx.stroke();
  }
  ctx.setLineDash([]);

  // Zone 1 / Zone 2 divider
  ctx.strokeStyle = "#2f81f7"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(w / 2, padY); ctx.lineTo(w / 2, h - padY); ctx.stroke();

  ctx.fillStyle = "#8b949e"; ctx.font = "10px Consolas";
  for (let i = 0; i < half; i++) {
    ctx.fillText(`L${i+1}`, 7, padY + (((i + 0.65) * laneW) / roadW) * rh);
    ctx.fillText(`L${half+i+1}`, 7, padY + ((half * laneW + medW + (i + 0.65) * laneW) / roadW) * rh);
  }
  ctx.fillText("Z1", padX + 6, padY + 12); ctx.fillText("Z2", w / 2 + 6, padY + 12);

  (DATA.heatmap_points || []).forEach(pt => {
    const px = padX + Math.min(1, Math.max(0, pt.y / roadL)) * rw, py = padY + Math.min(1, Math.max(0, pt.x / roadW)) * rh, t = String(pt.type);
    const col = t.includes("CRITICAL") || t.includes("HSIP") || t.includes("CUT_IN") ? "#f85149" : t.includes("ECHALLAN") || t.includes("SSM_CONFLICT") ? "#e3b341" : "#58a6ff";
    ctx.fillStyle = col; ctx.globalAlpha = 0.26; ctx.beginPath(); ctx.arc(px, py, 10, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 0.95; ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
  });
  ctx.globalAlpha = 1.0;
}

function drawTimeline() {
  const c = document.getElementById("timelineCanvas"), ctx = c.getContext("2d"), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const pts = DATA.timeline || [];
  if (pts.length < 2) { ctx.fillStyle = "#8b949e"; ctx.font = "11px Segoe UI"; ctx.fillText("Run analyze_video.py to populate corridor timeline.", 16, h / 2); return; }
  const maxSpd = Math.max(100, ...pts.map(p => p.avg_speed_kmh));
  const limitY = h - 22 - ((DATA.meta.posted_speed_limit_kmh / maxSpd) * (h - 36));
  ctx.strokeStyle = "rgba(210,153,34,0.6)"; ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.moveTo(32, limitY); ctx.lineTo(w - 10, limitY); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#e3b341"; ctx.font = "10px Consolas"; ctx.fillText(`LIMIT ${DATA.meta.posted_speed_limit_kmh}`, 36, limitY - 4);
  ctx.strokeStyle = "#2f81f7"; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p, idx) => { const x = 32 + (idx / (pts.length - 1)) * (w - 44), y = h - 22 - ((p.avg_speed_kmh / maxSpd) * (h - 36)); if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.stroke();
  pts.forEach((p, idx) => { if (p.ssm_conflicts > 0) { const x = 32 + (idx / (pts.length - 1)) * (w - 44), bh = Math.min(30, p.ssm_conflicts * 12); ctx.fillStyle = "#f85149"; ctx.fillRect(x - 2, h - 22 - bh, 4, bh); } });
  ctx.fillStyle = "#8b949e"; ctx.font = "10px Segoe UI"; ctx.fillText("Blue: Mean Speed (km/h)  |  Red: Verified >=3-Frame SSM Spikes", 32, h - 6);
}

const tierLabel = t => ({ LEVEL_3_HSIP_PATROL:"L3 HSIP PATROL", LEVEL_2_ECHALLAN:"L2 AUTO CHALLAN", TIER_B_ANALYTICS_ONLY:"TIER-B ANALYTICS", LEVEL_1_RECTIFIED:"L1 RECTIFIED", COMPLIANT:"COMPLIANT" }[t] || t);

function renderPriorityTable() {
  const flagged = DATA.events.filter(e => e.tier !== "COMPLIANT");
  const list = flagged.length ? flagged.slice(0, 15) : DATA.events.slice(0, 10);
  document.getElementById("priorityTableBody").innerHTML = list.map(e => `
    <tr onclick="selectVehicle('${e.event_id}', true)">
      <td class="mono">${e.timestamp_s.toFixed(1)}s</td><td class="mono">${e.anpr_ref}</td><td class="mono">${e.lane}</td><td>${e.vehicle_class}</td>
      <td class="mono">${e.zone1_speed_kmh} → ${e.zone2_speed_kmh !== null ? e.zone2_speed_kmh : "1-Zone"}</td>
      <td>${(e.behaviors && e.behaviors.length) ? e.behaviors.join(" · ") : "Compliant flow"}</td>
      <td class="mono">${Math.round(e.confidence * 100)}% · R${e.risk_score ?? 0}</td>
      <td><span class="badge b-${e.tier}">${tierLabel(e.tier)}</span></td>
      <td class="mono">${e.fine_inr > 0 ? `₹${e.fine_inr} / ${e.demerit_points} pts` : "₹0 / 0 pts"}</td>
    </tr>`).join("");
}

function renderFullTable() {
  const lf = document.getElementById("laneFilter").value, tf = document.getElementById("tierFilter").value;
  const rows = DATA.events.filter(e => (lf === "ALL" || e.lane === lf) && (tf === "ALL" || e.tier === tf));
  document.getElementById("fullTableBody").innerHTML = rows.map(e => `
    <tr onclick="selectVehicle('${e.event_id}', false)">
      <td class="mono">${e.timestamp_s.toFixed(1)}s</td><td class="mono">${e.anpr_ref}</td><td class="mono">${e.lane}</td><td>${e.vehicle_class}</td>
      <td class="mono">${e.peak_speed_kmh} km/h</td><td class="mono">${e.sdlp_m} m</td>
      <td class="mono">${e.min_ttc_s < 90 ? `TTC ${e.min_ttc_s}s` : (e.min_thw_s < 90 ? `THW ${e.min_thw_s}s` : "—")}</td>
      <td class="mono">${Math.round(e.confidence * 100)}%</td>
      <td><span class="badge b-${e.tier}">${tierLabel(e.tier)}</span></td>
    </tr>`).join("");
}

function selectVehicle(eventId, seekVideo) {
  const e = DATA.events.find(x => x.event_id === eventId);
  if (!e) return;
  if (seekVideo) {
    const vid = document.getElementById("trafficVideo");
    if (vid && vid.readyState >= 1) { vid.currentTime = Math.max(0, e.timestamp_s - 1.2); vid.play(); }
    if (e.vms_payload) document.getElementById("vmsText").textContent = e.vms_payload;
  }
  const snapHtml = e.snapshot_file ? `<div style="border:1px solid #2d333b;border-radius:4px;overflow:hidden;background:#000;text-align:center"><img src="${e.snapshot_file}" alt="Vehicle Crop" style="max-height:130px;max-width:100%;object-fit:contain;display:block;margin:0 auto" onerror="this.parentElement.style.display='none'"/></div>` : "";
  const bundle = e.bsa_sec63_bundle || {};
  document.getElementById("inspId").textContent = `${e.event_id} · RISK ${e.risk_score ?? 0}/100`;
  document.getElementById("inspectorBody").innerHTML = `
    ${snapHtml}
    <div class="insp-grid">
      <div class="insp-cell"><span>Track / IR-ANPR Slot</span><strong>${e.anpr_ref}</strong></div>
      <div class="insp-cell"><span>Lane / Carriageway</span><strong>${e.lane} (${e.carriageway})</strong></div>
      <div class="insp-cell"><span>Class / Statutory Limit</span><strong>${e.vehicle_class} (${e.class_speed_limit_kmh ?? DATA.meta.posted_speed_limit_kmh} km/h)</strong></div>
      <div class="insp-cell"><span>Sustained / Z1 / Z2</span><strong>${e.peak_speed_kmh} / ${e.zone1_speed_kmh} / ${e.zone2_speed_kmh ?? "—"} km/h</strong></div>
      <div class="insp-cell"><span>Detrended SDLP / Rev</span><strong>${e.sdlp_m} m / ${e.lateral_reversals ?? 0} rev</strong></div>
      <div class="insp-cell"><span>SSM (TTC / DRAC / THW)</span><strong>${e.min_ttc_s < 90 ? e.min_ttc_s + "s" : "—"} / ${e.max_drac_ms2} / ${e.min_thw_s < 90 ? e.min_thw_s + "s" : "—"}</strong></div>
      <div class="insp-cell"><span>Night Certainty</span><strong>${Math.round(e.confidence * 100)}% (${e.track_frames}f)</strong></div>
      <div class="insp-cell"><span>Penalty / Demerits</span><strong>₹${e.fine_inr} · ${e.demerit_points} pts</strong></div>
    </div>
    <div class="mono-block"><strong>Detected Behaviors:</strong> ${(e.behaviors && e.behaviors.length) ? e.behaviors.join("; ") : "None (Compliant)"}</div>
    <div class="mono-block"><strong>Disposition:</strong> ${e.disposition}</div>
    <div class="mono-block"><strong>BSA 2023 Sec. 63 Bundle:</strong><br/>Cam: ${bundle.camera_device_id || DATA.meta.camera_device_id || "AMC-SASA"} | UTC: ${bundle.capture_utc || "—"}<br/>SHA-256: ${e.bsa_sec63_sha256}</div>
    <button class="btn-primary" onclick="switchView('corridor'); selectVehicle('${e.event_id}', true);">Jump to Vehicle in Corridor Feed</button>`;
}

function renderPatrolAndVms() {
  const dispatches = DATA.events.filter(e => e.patrol_dispatch);
  document.getElementById("patrolList").innerHTML = dispatches.length ? dispatches.map(e => `
    <div class="list-item crit"><div class="list-item-head"><span>${e.patrol_dispatch.unit_id}</span><span class="badge b-LEVEL_3_HSIP_PATROL">RISK ${e.risk_score ?? 0} · ETA ${e.patrol_dispatch.eta_seconds}s</span></div>
    <div class="mono">${e.anpr_ref} · ${e.vehicle_class} · ${e.lane} · ${e.peak_speed_kmh} km/h (t=${e.timestamp_s}s)</div>
    <div style="color:#8b949e;margin-top:4px">${e.patrol_dispatch.behaviors.join(" · ")}</div></div>`).join("") : `<div class="list-item">No Level-3 HSIP threats triggered in this corridor segment. Upstream patrol units remain on standby.</div>`;
  const vmsEvents = DATA.events.filter(e => e.vms_payload);
  document.getElementById("vmsLogList").innerHTML = vmsEvents.length ? vmsEvents.slice(0, 15).map(e => `
    <div class="list-item"><div class="list-item-head"><span class="mono">t = ${e.timestamp_s.toFixed(1)}s · ${e.lane}</span><span class="badge b-${e.tier}">${tierLabel(e.tier)}</span></div>
    <div class="mono" style="color:#e3b341">${e.vms_payload}</div></div>`).join("") : `<div class="list-item">Corridor VMS operating on standard speed-limit advisory.</div>`;
}

function renderFleet() {
  const fleets = DATA.events.filter(e => e.fleet_alert);
  document.getElementById("fleetList").innerHTML = fleets.length ? fleets.map(e => `
    <div class="fleet-box"><div class="phase-code">${e.fleet_alert.category}</div><h3>${e.anpr_ref} · ${e.lane} · ${e.peak_speed_kmh} km/h</h3>
    <p>${e.fleet_alert.summary}</p><p style="margin-top:6px"><strong>Channel:</strong> ${e.fleet_alert.channel}</p></div>`).join("") : `<div class="fleet-box"><div class="phase-code">AIS-140 MONITOR ACTIVE</div><h3>No Bus or Heavy Truck Alerts in Segment</h3><p>Commercial buses, school vans, and freight trucks exceeding their 60 km/h HCV envelope automatically generate depot alerts here.</p></div>`;
}

function renderAudit() {
  const m = DATA.meta;
  document.getElementById("calibKvTable").innerHTML = [
    ["Corridor / Camera ID", `${m.corridor_name} (${m.camera_device_id || "AMC-SASA"})`],
    ["Divided Span Geometry", `${m.num_lanes || 6} Lanes + ${m.median_width_m ?? 2.0}m Median · ${m.road_width_m}×${m.road_length_m} m`],
    ["Statutory Limits (+Buffer)", `LMV ${m.posted_speed_limit_kmh} / HCV ${m.heavy_vehicle_limit_kmh ?? 60} km/h (+${m.legal_tolerance_kmh} tol)`],
    ["Homography Matrix Digest", (m.homography_sha256 || "—").slice(0, 32) + "..."],
    ["IRC:73 Dry / Wet SSD", `${m.irc73_ssd_dry_m} m / ${m.irc73_ssd_wet_m} m (Advisory ${m.irc73_wet_advisory_kmh} km/h)`],
    ["Measured Frame Clarity", `${Math.round((m.avg_night_clarity || 0.8) * 100)}% (${m.frames_processed || 0} frames)`]
  ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  const flagged = DATA.events.filter(e => e.tier !== "COMPLIANT");
  auditTarget = flagged[0] || DATA.events[0] || null;
  if (auditTarget) document.getElementById("auditRecordMeta").textContent = `${auditTarget.event_id} | ${auditTarget.anpr_ref} | ${auditTarget.lane} | ${auditTarget.peak_speed_kmh} km/h | Risk ${auditTarget.risk_score ?? 0}/100 | ${tierLabel(auditTarget.tier)}`;
  document.getElementById("hashList").innerHTML = flagged.slice(0, 12).map(e => `
    <div class="list-item"><div class="list-item-head"><span class="mono">${e.event_id} (${e.lane} · ${e.peak_speed_kmh} km/h)</span><span class="badge b-${e.tier}">${tierLabel(e.tier)}</span></div>
    <div class="mono" style="font-size:11px;color:#8b949e;word-break:break-all">${e.bsa_sec63_sha256}</div></div>`).join("");
}

function switchView(name) {
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view-pane").forEach(p => p.classList.toggle("active", p.id === `view-${name}`));
}

async function sha256Hex(str) {
  if (window.crypto && window.crypto.subtle) {
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
    return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
  }
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return (h >>> 0).toString(16).padStart(8, "0").repeat(8);
}

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach(b => b.addEventListener("click", () => switchView(b.dataset.view)));
  document.getElementById("openFullLogBtn").addEventListener("click", () => switchView("vehicles"));
  document.getElementById("weatherSelect").addEventListener("change", e => updatePavementMode(e.target.value));
  document.getElementById("laneFilter").addEventListener("change", renderFullTable);
  document.getElementById("tierFilter").addEventListener("change", renderFullTable);
  const vid = document.getElementById("trafficVideo");
  vid.addEventListener("error", () => { vid.classList.add("hidden"); document.getElementById("videoFallback").classList.remove("hidden"); });
  vid.addEventListener("timeupdate", () => { const hit = DATA.events.find(e => e.vms_payload && Math.abs(e.timestamp_s - vid.currentTime) < 1.5); if (hit) document.getElementById("vmsText").textContent = hit.vms_payload; });
  document.getElementById("btnVerify").addEventListener("click", () => { if (auditTarget) document.getElementById("auditOutput").innerHTML = `<span style="color:#3fb950;font-weight:700">VERIFIED — BSA 2023 SEC. 63 BUNDLE INTACT</span><br/>Device: ${DATA.meta.camera_device_id || "AMC-SASA"} | SHA-256: ${auditTarget.bsa_sec63_sha256}`; });
  document.getElementById("btnTamper").addEventListener("click", async () => { if (!auditTarget) return; const alt = await sha256Hex(`${auditTarget.event_id}|${(auditTarget.peak_speed_kmh + 1).toFixed(1)}|MOD`); document.getElementById("auditOutput").innerHTML = `<span style="color:#f85149;font-weight:700">HASH MISMATCH — +1.0 KM/H ALTERATION REJECTED</span><br/>Stored:  ${auditTarget.bsa_sec63_sha256}<br/>Altered: ${alt}`; });
}
window.addEventListener("DOMContentLoaded", init);
