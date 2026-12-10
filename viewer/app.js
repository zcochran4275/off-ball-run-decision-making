// Run viewer: step through runs and compare Model A/B/C outputs for every run type.
// Data: data/index.json (one row per run) and data/m_<match>.json (full detail), from scripts/export_viewer_data.py.
"use strict";

const COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#8c8c8c"];
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pretty = (s) => s.replace(/_/g, " ");

const state = { meta: null, runs: [], filtered: [], pos: 0, ex: null, shown: new Set(), cache: new Map() };

// ---------- data ----------
async function loadMatch(m) {
  if (!state.cache.has(m)) {
    const r = await fetch(`data/m_${m}.json`);
    state.cache.set(m, await r.json());
  }
  return state.cache.get(m);
}

// ---------- filters ----------
function fillSelect(sel, opts, value) {
  sel.innerHTML = opts.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
  if (value !== undefined) sel.value = value;
}

function setupFilters() {
  const T = state.meta.types;
  fillSelect($("f-type"), [["all", "all types"], ...T.map((t, i) => [String(i), pretty(t)])]);
  updateMatchSelect();
  for (const id of ["f-split", "f-match", "f-type", "f-outcome", "f-sort"]) {
    $(id).addEventListener("change", () => { if (id === "f-split") updateMatchSelect(); applyFilters(); });
  }
}

function updateMatchSelect() {
  const sp = $("f-split").value;
  const ms = state.meta.matches.filter((m) => sp === "all" || m.split === sp);
  fillSelect($("f-match"), [["all", "all matches"], ...ms.map((m) => [m.id, `${m.id} (${m.split})`])]);
}

function applyFilters() {
  const sp = $("f-split").value, mt = $("f-match").value, ty = $("f-type").value;
  const oc = $("f-outcome").value, so = $("f-sort").value;
  let r = state.runs.filter((x) =>
    (sp === "all" || x.split === sp) && (mt === "all" || x.match === mt) && (ty === "all" || x.type === +ty) &&
    (oc === "all" || (oc === "hit" && x.hit) || (oc === "miss" && !x.hit) ||
      (oc === "gain" && x.gain !== null && x.gain > 0) || (oc === "shot" && x.shot_goal > 0)));
  const key = { ptrue: (x) => x.p_true, xthreat: (x) => -x.xthreat, gain: (x) => -(x.gain ?? -1), ade: (x) => -x.ade }[so];
  if (key) r = r.slice().sort((a, b) => key(a) - key(b));
  state.filtered = r;
  state.pos = 0;
  renderStats();
  renderList();
  select(0);
}

// ---------- stats + list ----------
function renderStats() {
  const f = state.filtered, T = state.meta.types;
  if (!f.length) { $("stats-body").innerHTML = "<p class='muted'>no runs</p>"; return; }
  const hits = f.filter((x) => x.hit).length;
  const adeNew = f.reduce((s, x) => s + x.ade, 0) / f.length, adeOld = f.reduce((s, x) => s + x.ade_base, 0) / f.length;
  let rows = "";
  T.forEach((t, i) => {
    const g = f.filter((x) => x.type === i);
    if (g.length) rows += `<tr><td><span class="sw" style="background:${COLORS[i]}"></span>${esc(pretty(t))}</td><td>${g.length}</td><td>${(100 * g.filter((x) => x.hit).length / g.length).toFixed(0)}%</td></tr>`;
  });
  $("stats-body").innerHTML = `<div>${f.length} runs &middot; Model B top-1 <b>${(100 * hits / f.length).toFixed(1)}%</b></div>
    <div>mean ADE (true type): final <b>${adeNew.toFixed(2)}</b> m, baseline ${adeOld.toFixed(2)} m</div>
    <table><tr class="muted"><td>true type</td><td>n</td><td>B hit</td></tr>${rows}</table>`;
}

function renderList() {
  const T = state.meta.types;
  $("list").innerHTML = state.filtered.slice(0, 1500).map((x, i) =>
    `<div class="row" data-i="${i}"><span class="dot" style="background:${COLORS[x.type]}"></span>
     <span class="name">${esc(x.player || "?")} &middot; ${esc(pretty(T[x.type]))}</span>
     <span class="${x.hit ? "ok" : "no"}">${x.hit ? "&#10003;" : "&#10007;"}</span></div>`).join("");
  $("list").onclick = (e) => { const r = e.target.closest(".row"); if (r) select(+r.dataset.i); };
}

// ---------- selection ----------
async function select(i) {
  const n = state.filtered.length;
  if (!n) { $("title").innerHTML = "<p class='muted'>No runs match the filters.</p>"; $("pos").textContent = "0 / 0"; $("table").innerHTML = ""; $("summary").innerHTML = ""; $("pitch").innerHTML = ""; return; }
  state.pos = (i + n) % n;
  const row = state.filtered[state.pos];
  const data = await loadMatch(row.match);
  state.ex = data[row.k];
  state.shown = new Set([state.ex.type, state.ex.recommended, state.ex.top3[0]]);
  $("pos").textContent = `${state.pos + 1} / ${n}`;
  document.querySelectorAll("#list .row.sel").forEach((e) => e.classList.remove("sel"));
  const el = document.querySelector(`#list .row[data-i="${state.pos}"]`);
  if (el) { el.classList.add("sel"); el.scrollIntoView({ block: "nearest" }); }
  render();
}

// ---------- pitch ----------
function pitchLines() {
  const L = "stroke:var(--pitch-line);stroke-width:.25;fill:none";
  const box = (x0, x1, y) => `<rect x="${x0}" y="${-y}" width="${x1 - x0}" height="${2 * y}" style="${L}"/>`;
  return `<rect x="-52.5" y="-34" width="105" height="68" style="${L}"/>
    <line x1="0" y1="-34" x2="0" y2="34" style="${L}"/><circle cx="0" cy="0" r="9.15" style="${L}"/>
    ${box(-52.5, -36, 20.16)}${box(36, 52.5, 20.16)}${box(-52.5, -47, 9.16)}${box(47, 52.5, 9.16)}
    <rect x="-54" y="-3.66" width="1.5" height="7.32" style="${L}"/><rect x="52.5" y="-3.66" width="1.5" height="7.32" style="${L}"/>`;
}

const P = (p) => `${p[0]},${-p[1]}`;
const poly = (pts) => pts.map(P).join(" ");
const pathLen = (pts) => pts.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]), 0);

function drawPitch() {
  const ex = state.ex, T = state.meta.types, model = document.querySelector("input[name=model]:checked").value;
  const run = ex.nodes[ex.runner].slice(1, 3);
  let s = pitchLines();
  if ($("c-trails").checked && ex.trail && ex.trail.length > 1) {
    ex.nodes.forEach((nd, i) => {
      const pts = ex.trail.map((f) => f[i]);
      const col = i === ex.runner ? "var(--runner)" : nd[0] === "ball" ? "#fff" : nd[0] === "mate" ? "var(--mate)" : "var(--opp)";
      s += `<polyline points="${poly(pts)}" fill="none" stroke="${col}" stroke-width="${i === ex.runner ? .45 : .2}" opacity="${i === ex.runner ? .9 : .4}"/>`;
    });
  }
  if ($("c-vel").checked) {
    ex.nodes.forEach((nd) => { s += `<line x1="${nd[1]}" y1="${-nd[2]}" x2="${nd[1] + nd[3] * .6}" y2="${-(nd[2] + nd[4] * .6)}" stroke="var(--ink)" stroke-width=".18" opacity=".5"/>`; });
  }
  const nObs = ex.observed.length;
  if ($("c-cv").checked) {
    const cv = Array.from({ length: nObs + 1 }, (_, i) => [run[0] + ex.vel[0] * i / 10, run[1] + ex.vel[1] * i / 10]);
    s += `<polyline points="${poly(cv)}" fill="none" stroke="var(--muted)" stroke-width=".35" stroke-dasharray=".4 .8"/>`;
  }
  const paths = (src) => [...state.shown].forEach((t) => {
    const pts = [run, ...src[t]];
    const faint = src === ex.paths_base && model === "both";
    s += `<polyline points="${poly(pts)}" fill="none" stroke="${COLORS[t]}" stroke-width="${faint ? .3 : .6}" ${faint ? 'stroke-dasharray=".6 .6"' : ""} stroke-linecap="round" opacity="${faint ? .8 : .95}"/>`;
    const e = pts[pts.length - 1];
    s += `<circle cx="${e[0]}" cy="${-e[1]}" r="${faint ? .5 : .8}" fill="${COLORS[t]}" stroke="var(--panel)" stroke-width=".2"/>`;
    if (!faint) s += `<text x="${e[0] + 1.1}" y="${-e[1] + .5}" font-size="1.8" fill="var(--ink)" paint-order="stroke" stroke="var(--panel)" stroke-width=".5">${esc(pretty(T[t]))}</text>`;
  });
  if (model === "base" || model === "both") paths(ex.paths_base);
  if (model === "final" || model === "both") paths(ex.paths);
  s += `<polyline points="${poly([run, ...ex.observed])}" fill="none" stroke="var(--ink)" stroke-width=".5" stroke-dasharray="1.4 .9"/>`;
  const oe = ex.observed[ex.observed.length - 1];
  s += `<rect x="${oe[0] - .7}" y="${-oe[1] - .7}" width="1.4" height="1.4" fill="var(--ink)"/>`;
  ex.nodes.forEach((nd, i) => {
    if (i === ex.runner) return;
    if (nd[0] === "ball") s += `<circle cx="${nd[1]}" cy="${-nd[2]}" r=".8" fill="#fff" stroke="#222" stroke-width=".25"/>`;
    else s += `<circle cx="${nd[1]}" cy="${-nd[2]}" r="1.05" fill="${nd[0] === "mate" ? "var(--mate)" : "var(--opp)"}" stroke="var(--panel)" stroke-width=".25"/>`;
  });
  s += `<circle cx="${run[0]}" cy="${-run[1]}" r="1.7" fill="var(--runner)" stroke="#222" stroke-width=".3"/>`;
  s += `<text x="-55.5" y="-35" font-size="2.4" fill="var(--muted)">attacking &rarr;</text>`;
  $("pitch").innerHTML = s;
}

// ---------- panels ----------
const fmt = (v, d = 2) => (v === null || v === undefined ? "n/a" : (+v).toFixed(d));
const bar = (frac, text) => `<div class="bar"><i style="width:${Math.max(0, Math.min(1, frac)) * 100}%"></i><b>${text}</b></div>`;

function renderTitle() {
  const ex = state.ex, T = state.meta.types, m = ex.meta;
  const sec = String(m.second_start ?? 0).padStart(2, "0");
  $("title").innerHTML = `<h2>${esc(m.player_name || "?")} <span class="muted">${esc(m.player_position || "")}</span>
    <span class="chip" style="background:${COLORS[ex.type]}">${esc(pretty(T[ex.type]))}</span></h2>
    <div class="sub">${esc(m.team_shortname || "")} &middot; match ${esc(ex.match)} (${esc(ex.split)}) &middot; period ${m.period}, ${m.minute_start}'${sec}
    &middot; ${esc(m.game_state || "")} ${m.team_score}&ndash;${m.opponent_team_score} &middot; possession: ${esc(pretty(m.team_in_possession_phase_type || "?"))}
    &middot; ${fmt(m.distance_to_player_in_possession_start, 0)} m from the ball carrier &middot; ${fmt(m.delta_to_last_defensive_line_start, 0)} m from the last defender</div>`;
}

function renderSummary() {
  const ex = state.ex, T = state.meta.types, L = ex.labels;
  const order = ex.p_type.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const rank = order.findIndex((o) => o[1] === ex.type) + 1;
  const best = ex.value[ex.recommended], chosen = ex.value[ex.type];
  const nObs = ex.observed.length;
  const nPlaus = ex.plausible.reduce((s, v) => s + v, 0);
  const thr = (100 * state.meta.min_prob).toFixed(0);
  $("summary").innerHTML = `
    <div><b>Observed</b>${esc(pretty(T[ex.type]))} &middot; ${(L.duration / 10).toFixed(1)} s &middot; ${pathLen([ex.nodes[ex.runner].slice(1, 3), ...ex.observed]).toFixed(1)} m<br>
      pass completion ${fmt(L.xpass)} &middot; xthreat ${fmt(L.xthreat, 4)} &middot; ${L.shot_goal ? "led to a shot/goal" : "no shot/goal"}</div>
    <div><b>Model B: run type</b>top-1 ${esc(pretty(T[order[0][1]]))} (${fmt(order[0][0])}) ${ex.hit ? "<span class='ok'>&#10003;</span>" : "<span class='no'>&#10007;</span>"}<br>
      true type has p ${fmt(ex.p_type[ex.type])}, rank ${rank} of 10 &middot; ${nPlaus} plausible type${nPlaus === 1 ? "" : "s"} (p &ge; ${thr}%)</div>
    <div><b>Model A: path of the true type (${nObs} frames)</b>final ADE ${fmt(ex.err.ade)} m &middot; FDE ${fmt(ex.err.fde)} m<br>
      baseline ADE ${fmt(ex.err.ade_base)} m &middot; FDE ${fmt(ex.err.fde_base)} m</div>
    <div><b>Combined scorer (value = retention &times; xthreat)</b>recommends ${esc(pretty(T[ex.recommended]))} (${fmt(best, 4)}) ${ex.recommended === ex.type ? "= what was made" : `vs made ${esc(pretty(T[ex.type]))} (${fmt(chosen, 4)})`}<br>
      ${ex.gain === null ? `made type below the ${thr}% plausibility threshold` : "gain from best plausible type: " + fmt(ex.gain, 4)}</div>`;
}

function renderTable() {
  const ex = state.ex, T = state.meta.types;
  const mx = (a) => Math.max(...a, 1e-9);
  const mxXt = mx(ex.xthreat), mxV = mx(ex.value);
  const order = [...Array(10).keys()];
  const sortBy = $("table").dataset.sort || "type";
  if (sortBy === "p") order.sort((a, b) => ex.p_type[b] - ex.p_type[a]);
  if (sortBy === "value") order.sort((a, b) => ex.value[b] - ex.value[a]);
  const ends = (pts, run) => { const e = pts[pts.length - 1]; return `end: ${fmt(e[0] - run[0], 1)} m forward, ${fmt(e[1] - run[1], 1)} m lateral`; };
  const run = ex.nodes[ex.runner].slice(1, 3);
  let h = `<tr><th>run type</th><th class="s" data-s="p">B: p(type)</th><th>C: retention</th><th>C: xthreat</th><th class="s" data-s="value">value</th>
    <th title="Model A final: predicted length (m) and duration (s)">A final m / s</th><th title="Model A baseline">A base m / s</th></tr>`;
  for (const t of order) {
    const info = (pts, dur) => `<span title="${ends(pts, run)}">${pathLen([run, ...pts]).toFixed(1)} / ${(dur / 10).toFixed(1)}</span>`;
    h += `<tr class="type-row${t === ex.type ? " true" : ""}${state.shown.has(t) ? "" : " off"}" data-t="${t}">
      <td><span class="sw" style="background:${COLORS[t]}"></span>${esc(pretty(T[t]))}${t === ex.type ? '<span class="badge t">made</span>' : ""}${t === ex.recommended ? '<span class="badge r" title="highest retention x xthreat among the plausible types">best</span>' : ""}${ex.plausible[t] ? '<span class="badge" title="Model B probability at or above the plausibility threshold">plausible</span>' : ""}</td>
      <td>${bar(ex.p_type[t], fmt(ex.p_type[t]))}</td><td>${bar(ex.retention[t], fmt(ex.retention[t]))}</td>
      <td>${bar(ex.xthreat[t] / mxXt, fmt(ex.xthreat[t], 3))}</td><td>${bar(ex.value[t] / mxV, fmt(ex.value[t], 4))}</td>
      <td>${info(ex.paths[t], ex.dur[t])}</td><td>${info(ex.paths_base[t], ex.dur_base[t])}</td></tr>`;
  }
  $("table").innerHTML = h;
}

function renderLegend() {
  $("legend").innerHTML = `<span><i style="background:var(--runner)"></i>runner</span><span><i style="background:var(--mate)"></i>runner's team</span>
    <span><i style="background:var(--opp)"></i>opponents</span><span><i style="background:#fff;border:1px solid #222"></i>ball</span>
    <span>black dashed = what happened</span><span>solid = Model A final, dotted = baseline</span>
    <span>trails = the 2 s before the run &middot; ticks show velocity</span>`;
}

function render() {
  renderTitle(); renderSummary(); renderTable(); renderLegend(); drawPitch();
}

// ---------- events ----------
function bind() {
  $("prev").onclick = () => select(state.pos - 1);
  $("next").onclick = () => select(state.pos + 1);
  $("rand").onclick = () => select(Math.floor(Math.random() * state.filtered.length));
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT") return;
    if (e.key === "ArrowLeft") select(state.pos - 1);
    else if (e.key === "ArrowRight") select(state.pos + 1);
    else if (e.key === "r") $("rand").click();
    else if (e.key === "c") { $("c-cv").checked = !$("c-cv").checked; drawPitch(); }
  });
  document.querySelectorAll("input[name=model]").forEach((r) => r.addEventListener("change", drawPitch));
  for (const id of ["c-cv", "c-trails", "c-vel"]) $(id).addEventListener("change", drawPitch);
  $("b-all").onclick = () => { state.shown = new Set([...Array(10).keys()]); renderTable(); drawPitch(); };
  $("b-none").onclick = () => { state.shown = new Set(); renderTable(); drawPitch(); };
  $("b-def").onclick = () => { const ex = state.ex; state.shown = new Set([ex.type, ex.recommended, ex.top3[0]]); renderTable(); drawPitch(); };
  $("table").addEventListener("click", (e) => {
    const th = e.target.closest("th.s");
    if (th) { $("table").dataset.sort = $("table").dataset.sort === th.dataset.s ? "type" : th.dataset.s; renderTable(); return; }
    const r = e.target.closest("tr.type-row");
    if (!r) return;
    const t = +r.dataset.t;
    state.shown.has(t) ? state.shown.delete(t) : state.shown.add(t);
    renderTable(); drawPitch();
  });
}

async function init() {
  const r = await fetch("data/index.json");
  if (!r.ok) { document.body.insertAdjacentHTML("beforeend", "<p style='padding:20px'>data/index.json not found: run scripts/export_viewer_data.py first.</p>"); return; }
  const d = await r.json();
  state.meta = d.meta;
  state.runs = d.runs;
  $("models").textContent = `Model A final: ${d.meta.traj} · baseline: ${d.meta.base} · plausible = p(type) ≥ ${(100 * d.meta.min_prob).toFixed(0)}% · ${d.meta.n} runs`;
  setupFilters();
  bind();
  applyFilters();
}

init();
