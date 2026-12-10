// Common-moments viewer: for a run type and a player, step through the moments that are common for that type,
// see what the player did, and compare Model A's routes and Model C's values for every plausible run type.
// Data: moments_data/index.json and moments_data/m_<match>.json, from scripts/export_moment_viewer.py.
"use strict";

const COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#8c8c8c"];
const OUTCOME = ["made this type", "made another type", "no run"];
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pretty = (s) => s.replace(/_/g, " ");
const f3 = (v) => v.toFixed(3), f4 = (v) => v.toFixed(4);

// index row fields: k, match, frame, period, player, team, possession, common, made_type, optimal_type, optimal_value, value_gap
const R = { k: 0, match: 1, frame: 2, period: 3, player: 4, team: 5, poss: 6, common: 7, made: 8, opt: 9, optv: 10, gap: 11 };
const state = { meta: null, list: [], pos: 0, cur: null, shown: new Set(), cache: new Map() };

// ---------- data ----------
async function loadMatch(m) {
  if (!state.cache.has(m)) state.cache.set(m, await (await fetch(`moments_data/m_${m}.json`)).json());
  return state.cache.get(m);
}
const commonFor = (row, t) => row[R.common].find((c) => c[0] === t);     // [type, p_X, outcome] or undefined

// ---------- filters ----------
function fillSelect(sel, opts, value) {
  sel.innerHTML = opts.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
  if (value !== undefined && opts.some(([v]) => String(v) === String(value))) sel.value = value;
}

function setupFilters() {
  const T = state.meta.types;
  fillSelect($("f-type"), T.map((t, i) => [i, pretty(t)]), T.indexOf("run_ahead_of_the_ball"));
  fillSelect($("f-match"), [["all", "all matches"], ...state.meta.matches.map((m) => [m.id, `${m.label} (${m.date})`])]);
  updatePlayers();
  $("f-type").addEventListener("change", () => { updatePlayers(); applyFilters(); });
  for (const id of ["f-player", "f-outcome", "f-match", "f-sort"]) $(id).addEventListener("change", applyFilters);
}

function updatePlayers() {
  const t = +$("f-type").value, n = new Map();
  for (const r of state.meta.rows) if (commonFor(r, t)) n.set(r[R.player], (n.get(r[R.player]) || 0) + 1);
  const P = state.meta.players, keep = $("f-player").value;
  const opts = [...n].sort((a, b) => b[1] - a[1]).map(([p, c]) => [p, `${P[p].name} (${P[p].position}) · ${c}`]);
  fillSelect($("f-player"), [["all", "all players"], ...opts], keep || (opts[0] && opts[0][0]));
}

function applyFilters() {
  const t = +$("f-type").value, pl = $("f-player").value, out = $("f-outcome").value, m = $("f-match").value;
  let L = state.meta.rows.filter((r) => {
    const c = commonFor(r, t);
    return c && (pl === "all" || String(r[R.player]) === pl) && (out === "all" || c[2] === +out) && (m === "all" || r[R.match] === m);
  });
  const s = $("f-sort").value;
  if (s === "px") L = L.slice().sort((a, b) => commonFor(b, t)[1] - commonFor(a, t)[1]);
  if (s === "gap") L = L.slice().sort((a, b) => b[R.gap] - a[R.gap]);
  state.list = L;
  renderCard(L, t, pl);
  renderList(t);
  go(0);
}

// ---------- side panel ----------
function renderCard(L, t, pl) {
  const T = state.meta.types, P = state.meta.players;
  const all = state.meta.rows.filter((r) => commonFor(r, t) && (pl === "all" || String(r[R.player]) === pl));
  const n = [0, 0, 0];
  let exp = 0, gap = 0;
  const poss = new Set();
  for (const r of all) { const c = commonFor(r, t); n[c[2]]++; exp += c[1]; gap += r[R.gap]; poss.add(`${r[R.match]}|${r[R.poss]}|${r[R.player]}`); }
  const who = pl === "all" ? "All players" : `${P[pl].name} · ${P[pl].position}`;
  $("player-card").innerHTML = `<h3>${esc(who)}</h3><div class="muted">common <b>${esc(pretty(T[t]))}</b> moments, ${esc(state.meta.scope)} matches</div>
    <table>
      <tr><td>common moments (possessions)</td><td>${all.length} (${poss.size})</td></tr>
      <tr><td><span class="sw out-0"></span>made this type</td><td>${n[0]}</td></tr>
      <tr><td>expected (sum of P)</td><td>${exp.toFixed(1)}</td></tr>
      <tr><td><span class="sw out-1"></span>made another type</td><td>${n[1]}</td></tr>
      <tr><td><span class="sw out-2"></span>no run</td><td>${n[2]}</td></tr>
      <tr><td>mean value gap</td><td>${all.length ? f4(gap / all.length) : "–"}</td></tr>
      <tr><td>shown after filters</td><td>${L.length}</td></tr>
    </table>`;
}

function renderList(t) {
  const P = state.meta.players, M = Object.fromEntries(state.meta.matches.map((m) => [m.id, m]));
  $("list").innerHTML = state.list.slice(0, 1500).map((r, i) => {
    const c = commonFor(r, t);
    return `<div class="row" data-i="${i}"><span class="dot out-${c[2]}"></span>
      <span class="name">${esc(P[r[R.player]].name)} · ${esc(M[r[R.match]].label)} · P${r[R.period]} f${r[R.frame]}</span>
      <span class="px">${f3(c[1])}</span></div>`;
  }).join("") + (state.list.length > 1500 ? `<div class="row muted">first 1,500 of ${state.list.length}; use the arrows for the rest</div>` : "");
  $("list").querySelectorAll(".row[data-i]").forEach((el) => el.addEventListener("click", () => go(+el.dataset.i)));
}

// ---------- navigation ----------
async function go(i) {
  const pos = $("pos");
  if (!state.list.length) { pos.textContent = "no moments"; $("pitch").innerHTML = pitchLines(); $("title").innerHTML = ""; $("summary").innerHTML = ""; $("table").innerHTML = ""; return; }
  state.pos = (i + state.list.length) % state.list.length;
  const row = state.list[state.pos];
  const data = await loadMatch(row[R.match]);
  const mo = data.moments[row[R.k]];
  state.cur = { row, mo, scene: data.scenes[mo.scene] };
  setDefaultShown();
  pos.textContent = `${state.pos + 1} / ${state.list.length}`;
  document.querySelectorAll("#list .row").forEach((el) => el.classList.toggle("sel", +el.dataset.i === state.pos));
  const el = document.querySelector(`#list .row[data-i="${state.pos}"]`);
  if (el) el.scrollIntoView({ block: "nearest" });
  render();
}

function setDefaultShown() {
  const mo = state.cur.mo, T = state.meta.types;
  state.shown = new Set(T.map((_, i) => i).filter((i) => mo.types[i][5]));          // plausible types
  state.shown.add(+$("f-type").value);
  if (state.cur.row[R.made] >= 0) state.shown.add(state.cur.row[R.made]);
  for (const t of [...state.shown]) if (!mo.routes[T[t]]) state.shown.delete(t);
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

function drawPitch() {
  const { row, mo, scene } = state.cur, T = state.meta.types;
  const runner = scene.players.find((p) => p[0] === row[R.player]);
  const start = [runner[1], runner[2]];
  let s = pitchLines();
  if ($("c-trails").checked) {
    for (const p of scene.players) {
      if (p[5].length < 2) continue;
      const me = p[0] === row[R.player];
      s += `<polyline points="${poly([...p[5], [p[1], p[2]]])}" fill="none" stroke="${me ? "var(--runner)" : p[3] ? "var(--mate)" : "var(--opp)"}" stroke-width="${me ? .45 : .22}" opacity="${me ? .9 : .45}"/>`;
    }
  }
  for (const t of state.shown) {
    const pts = [start, ...(mo.routes[T[t]] || [])];
    if (pts.length < 2) continue;
    const plaus = mo.types[t][5], opt = t === row[R.opt];
    s += `<polyline points="${poly(pts)}" fill="none" stroke="${COLORS[t]}" stroke-width="${opt ? .8 : .55}" ${plaus ? "" : 'stroke-dasharray=".8 .7"'} stroke-linecap="round" opacity=".95"/>`;
    const e = pts[pts.length - 1];
    s += `<circle cx="${e[0]}" cy="${-e[1]}" r=".8" fill="${COLORS[t]}" stroke="var(--panel)" stroke-width=".2"/>`;
    s += `<text x="${e[0] + 1.1}" y="${-e[1] + .5}" font-size="1.8" fill="var(--ink)" paint-order="stroke" stroke="var(--panel)" stroke-width=".5">${esc(pretty(T[t]))}${opt ? " ★" : ""}</text>`;
  }
  if ($("c-actual").checked && mo.actual && mo.actual.length > 1) {
    s += `<polyline points="${poly(mo.actual)}" fill="none" stroke="var(--ink)" stroke-width=".5" stroke-dasharray="1.2 .6" opacity=".9"/>`;
    const e = mo.actual[mo.actual.length - 1];
    s += `<text x="${e[0] + 1.1}" y="${-e[1] - 1}" font-size="1.8" fill="var(--ink)" font-weight="700" paint-order="stroke" stroke="var(--panel)" stroke-width=".5">actual</text>`;
  }
  for (const p of scene.players) {
    const me = p[0] === row[R.player];
    s += `<circle cx="${p[1]}" cy="${-p[2]}" r="${me ? 1.35 : 1}" fill="${me ? "var(--runner)" : p[3] ? "var(--mate)" : "var(--opp)"}" stroke="${p[4] ? "var(--ink)" : "var(--panel)"}" stroke-width="${p[4] ? .45 : .2}"/>`;
  }
  if (scene.ball[0] !== null) s += `<circle cx="${scene.ball[0]}" cy="${-scene.ball[1]}" r=".6" fill="#fff" stroke="#000" stroke-width=".2"/>`;
  $("pitch").innerHTML = s;
  $("legend").innerHTML = `<span><i style="background:var(--runner)"></i>${esc(state.meta.players[row[R.player]].name)}</span>
    <span><i style="background:var(--mate)"></i>attacking team</span><span><i style="background:var(--opp)"></i>defending team</span>
    <span><i style="background:var(--mate);box-shadow:0 0 0 2px var(--ink)"></i>carrier</span><span><i style="background:#fff;border:1px solid #000"></i>ball</span>
    <span>solid route: plausible type · dashed: not plausible · ★ optimal · black dashes: actual run</span>`;
}

// ---------- right panel ----------
function bar(v, max) {
  const w = Math.max(0, Math.min(1, v / max)) * 100;
  return `<div class="bar"><i style="width:${w}%"></i><b>${f3(v)}</b></div>`;
}

function renderPanel() {
  const { row, mo } = state.cur, T = state.meta.types, t = +$("f-type").value, c = commonFor(row, t);
  const P = state.meta.players[row[R.player]], M = state.meta.matches.find((m) => m.id === row[R.match]);
  $("title").innerHTML = `<h2>${esc(P.name)} <span class="muted">· ${esc(P.position)} · ${esc(M.teams[row[R.team]] || "")}</span></h2>
    <div class="sub">${esc(M.label)} (${esc(M.date)}) · period ${row[R.period]} · frame ${row[R.frame]} · possession ${esc(row[R.poss])}</div>
    <span class="chip out-${c[2]}">${esc(OUTCOME[c[2]])}${c[2] === 1 ? ": " + esc(pretty(T[row[R.made]])) : ""}</span>`;
  const others = row[R.common].filter((x) => x[0] !== t).map((x) => `${pretty(T[x[0]])} (${f3(x[1])})`);
  $("summary").innerHTML = `<div><b>P(${esc(pretty(T[t]))} in next 1 s)</b>${f3(c[1])}</div>
    <div><b>Optimal run</b>${esc(pretty(T[row[R.opt]]))} · value ${f4(row[R.optv])}</div>
    <div><b>What was done</b>${row[R.made] >= 0 ? esc(pretty(T[row[R.made]])) : "no run within 1 s"}</div>
    <div><b>Value gap (optimal − done)</b>${f4(row[R.gap])}</div>
    <div style="grid-column: span 2"><b>Also common here for</b>${others.length ? esc(others.join(", ")) : "–"}</div>`;
  const maxV = Math.max(...mo.types.map((x) => x[3]), 1e-6), maxX = Math.max(...mo.types.map((x) => x[2]), 1e-6);
  const order = T.map((_, i) => i).sort((a, b) => mo.types[b][0] - mo.types[a][0]);
  $("table").innerHTML = `<tr><th>type</th><th>P(type | run)</th><th>retention</th><th>xThreat</th><th>value</th><th>duration</th><th></th></tr>` +
    order.map((i) => {
      const [p, ret, xt, val, dur, plaus] = mo.types[i];
      const badges = [plaus ? `<span class="badge r">plausible</span>` : "", row[R.common].some((x) => x[0] === i) ? `<span class="badge c">common</span>` : "",
        i === row[R.made] ? `<span class="badge m">made</span>` : "", i === row[R.opt] ? `<span class="badge o">optimal</span>` : ""].join("");
      const has = !!mo.routes[T[i]];
      return `<tr class="type-row${state.shown.has(i) ? "" : " off"}${i === row[R.opt] ? " opt" : ""}" data-t="${i}" title="${has ? "click to show or hide the route" : "route not exported for this type"}">
        <td><span class="sw" style="background:${COLORS[i]}"></span>${esc(pretty(T[i]))}</td><td>${bar(p, 1)}</td><td>${f3(ret)}</td>
        <td>${bar(xt, maxX)}</td><td>${bar(val, maxV)}</td><td>${dur.toFixed(1)} s</td><td>${badges}</td></tr>`;
    }).join("");
  $("table").querySelectorAll("tr.type-row").forEach((el) => el.addEventListener("click", () => {
    const i = +el.dataset.t;
    if (!mo.routes[T[i]]) return;
    state.shown.has(i) ? state.shown.delete(i) : state.shown.add(i);
    render();
  }));
}

function render() { if (state.cur) { drawPitch(); renderPanel(); } }

// ---------- start ----------
async function main() {
  try {
    state.meta = await (await fetch("moments_data/index.json")).json();
  } catch (e) {
    $("title").innerHTML = `<h2>No data</h2><p>Run <code>python scripts/export_moment_viewer.py</code>, then <code>python viewer/serve.py --page moments.html</code>.</p>`;
    return;
  }
  setupFilters();
  $("prev").onclick = () => go(state.pos - 1);
  $("next").onclick = () => go(state.pos + 1);
  $("rand").onclick = () => go(Math.floor(Math.random() * state.list.length));
  for (const id of ["c-trails", "c-actual"]) $(id).addEventListener("change", render);
  const T = () => state.meta.types;
  $("b-plaus").onclick = () => { setDefaultShown(); render(); };
  $("b-all").onclick = () => { state.shown = new Set(T().map((_, i) => i).filter((i) => state.cur.mo.routes[T()[i]])); render(); };
  $("b-none").onclick = () => { state.shown.clear(); render(); };
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT") return;
    if (e.key === "ArrowLeft") go(state.pos - 1);
    if (e.key === "ArrowRight") go(state.pos + 1);
    if (e.key === "r") go(Math.floor(Math.random() * state.list.length));
  });
  applyFilters();
}
main();
