{
const E = window.Engine, F = window.FACTS, M = E.load(window.MODELS.small);
const $ = id => document.getElementById(id);
const OPS = ["+", "−", "×"];
const fmt = n => n.toLocaleString("en-US");
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* ---------- colours (canvas needs resolved values) ---------- */
const probe = document.createElement("span"); probe.style.display = "none"; document.body.appendChild(probe);
let C = {};
function readColors() {
  for (const k of ["red", "blue", "ink", "soft", "off", "line", "bg", "panel"]) { probe.style.color = `var(--${k})`; C[k] = getComputedStyle(probe).color; }
}
const alpha = (c, a) => c.replace(/^rgb\(([^)]+)\)/, `rgba($1,${a})`);

/* ---------- shared state ---------- */
const S = { a: 456, b: 789, op: 0, off: [new Set(), new Set()], sel: { L: 2, j: 114 } };
let R = null, D = null;
const DEAD2 = new Set(F.cards.h2.map((c, j) => (c.dead ? j : -1)).filter(j => j >= 0));
const card = (L, j) => F.cards["h" + L][j];

function maxOf(op) { return op === 2 ? 99 : 999; }
function setProblem(a, b, op) {
  S.op = op ?? S.op;
  const m = maxOf(S.op);
  S.a = Math.max(0, Math.min(m, Math.round(+a || 0)));
  S.b = Math.max(0, Math.min(m, Math.round(+b || 0)));
  update();
}

function update() {
  R = E.forward(M, S.a, S.b, S.op, S.off);
  D = E.decode(R.logits);
  renderAsk(); renderNumbers(); views.forEach(v => v.draw()); renderCard(); renderCase(); scheduleEffect(); lab.refresh();
}

/* ---------- chapter 1: ask ---------- */
function renderAsk() {
  if (document.activeElement !== $("qa")) $("qa").value = S.a;
  if (document.activeElement !== $("qb")) $("qb").value = S.b;
  $("qa").max = $("qb").max = maxOf(S.op);
  document.querySelectorAll(".ops button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.op === S.op));
  const truth = E.compute(S.a, S.b, S.op), ok = D.value === truth;
  $("ans").textContent = D.value;
  $("ans").className = ok ? "" : "bad";
  const offN = S.off[0].size + S.off[1].size;
  $("anote").innerHTML = (ok ? `Correct. ` : `<b class="bad">Wrong: the true answer is ${truth}.</b> `) +
    (offN ? `${offN} neuron${offN > 1 ? "s are" : " is"} switched off. ` : "") +
    `${R.acts[0].filter(x => x > 0).length} of 512 layer-1 neurons and ${R.acts[1].filter(x => x > 0).length} of 512 layer-2 neurons are firing. ` +
    `<span class="soft">Numbers 0–999 for + and −, 0–99 for ×.</span>`;
}
$("qa").addEventListener("input", e => setProblem(e.target.value, S.b));
$("qb").addEventListener("input", e => setProblem(S.a, e.target.value));
$("qa").addEventListener("change", () => renderAsk());
$("qb").addEventListener("change", () => renderAsk());
document.querySelectorAll(".ops button").forEach(b => b.addEventListener("click", () => setProblem(S.a, S.b, +b.dataset.op)));
$("rand").addEventListener("click", () => { const op = Math.floor(Math.random() * 3), m = maxOf(op) + 1; setProblem(Math.floor(Math.random() * m), Math.floor(Math.random() * m), op); });

/* ---------- network view (used in chapters 1 and 3) ---------- */
function NetView(canvas, opts) {
  const ctx = canvas.getContext("2d"), H0 = +canvas.getAttribute("height");
  let geo = null, hover = null;
  function layout(w) {
    const narrow = w < 640;
    if (opts.gridsOnly || narrow) {
      const gw = (w - 24) / 2, cell = Math.min(gw / 16, 15), h = cell * 32 + 30;
      return { h, io: false, grids: [{ x: 0, y: 24, cols: 16, rows: 32, cell }, { x: gw + 24, y: 24, cols: 16, rows: 32, cell }] };
    }
    const H = H0;
    const ioW = Math.min(230, w * 0.2), gap = Math.max(26, w * 0.04);
    const gw = (w - 2 * ioW - 3 * gap) / 2, cell = Math.min(gw / 16, (H - 40) / 32);
    const gx1 = ioW + gap + (gw - cell * 16) / 2, gx2 = ioW + 2 * gap + gw + (gw - cell * 16) / 2;
    return { h: H, io: true, ioW, out: w - ioW, grids: [{ x: gx1, y: 28, cols: 16, rows: 32, cell }, { x: gx2, y: 28, cols: 16, rows: 32, cell }] };
  }
  function cellPos(g, j) { return [g.x + (j % g.cols) * g.cell, g.y + Math.floor(j / g.cols) * g.cell]; }
  function center(g, j) { const [x, y] = cellPos(g, j); return [x + g.cell / 2, y + g.cell / 2]; }
  function ioRows(x, w, H, rows, labels) {
    const top = 40, rh = Math.min(48, (H - top - 10) / rows.length), lw = 52, dx = (w - lw) / 10;
    return rows.map((n, r) => ({ y: top + r * rh + rh / 2, label: labels[r], dots: Array.from({ length: n }, (_, k) => x + lw + dx * k + dx / 2), r: Math.min(dx, rh) * 0.38 }));
  }
  function draw() {
    const w = canvas.clientWidth; if (!w) return;
    geo = layout(w);
    const dpr = devicePixelRatio || 1;
    canvas.style.height = geo.h + "px";
    canvas.width = w * dpr; canvas.height = geo.h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, geo.h);
    ctx.font = "13px Literata, Georgia, serif"; ctx.textBaseline = "middle";
    const A = R.acts, mx = A.map(a => Math.max(1e-6, ...a));
    // links: strongest paths of this problem
    const top1 = [...A[0].keys()].sort((p, q) => A[0][q] - A[0][p]).slice(0, 10);
    const top2 = [...A[1].keys()].sort((p, q) => A[1][q] - A[1][p]).slice(0, 10);
    ctx.lineWidth = 1;
    const link = (x1, y1, x2, y2, a) => { ctx.strokeStyle = alpha(C.blue, a); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.bezierCurveTo((x1 + x2) / 2, y1, (x1 + x2) / 2, y2, x2, y2); ctx.stroke(); };
    const [g1, g2] = geo.grids;
    for (const j of top2) {
      const W = M.layers[1].W, contrib = top1.map(k => [k, W[j * 512 + k] * A[0][k]]).sort((p, q) => q[1] - p[1]).slice(0, 3);
      for (const [k, c] of contrib) if (c > 0) link(...center(g1, k), ...center(g2, j), 0.35);
    }
    let inRows = null, outRows = null;
    if (geo.io) {
      inRows = ioRows(0, geo.ioW, geo.h, [10, 10, 10, 3, 10, 10, 10], ["a 100s", "a 10s", "a 1s", "op", "b 100s", "b 10s", "b 1s"]);
      outRows = ioRows(geo.out, geo.ioW, geo.h, [2, 10, 10, 10, 10], ["sign", "1000s", "100s", "10s", "1s"]);
      const ROW = [0, 1, 2, 6, 3, 4, 5];   // display rows a,a,a,op,b,b,b -> positions in R.idx
      inRows.forEach((row, r) => { const ix = R.idx[ROW[r]], d = r === 3 ? ix - 60 : ix % 10; for (const k of top1.slice(0, 5)) link(row.dots[d], row.y, ...center(g1, k), 0.25); });
      const win = [D.sign, ...D.digits];
      for (const j of top2.slice(0, 6)) win.forEach((d, r) => link(...center(g2, j), outRows[r].dots[d], outRows[r].y, 0.12));
      // input dots
      ctx.fillStyle = C.soft; ctx.textAlign = "left";
      ctx.fillText("Inputs", 0, 14);
      inRows.forEach((row, r) => {
        ctx.fillStyle = C.soft; ctx.textAlign = "left"; ctx.fillText(row.label, 0, row.y);
        const on = r === 3 ? R.idx[ROW[r]] - 60 : R.idx[ROW[r]] % 10;
        row.dots.forEach((x, k) => {
          ctx.beginPath(); ctx.arc(x, row.y, row.r, 0, 7); ctx.fillStyle = k === on ? C.red : C.off; ctx.fill();
          ctx.fillStyle = k === on ? "#fff" : C.soft; ctx.textAlign = "center"; ctx.font = `${Math.max(10, row.r * 1.1)}px Literata, Georgia, serif`;
          ctx.fillText(r === 3 ? OPS[k] : k, x, row.y + 1); ctx.font = "13px Literata, Georgia, serif";
        });
      });
      ctx.fillStyle = C.soft; ctx.textAlign = "left"; ctx.fillText("Answer", geo.out, 14);
      outRows.forEach((row, r) => {
        ctx.fillStyle = C.soft; ctx.textAlign = "left"; ctx.fillText(row.label, geo.out, row.y);
        const pr = r === 0 ? D.signProb : D.probs[r - 1], win = r === 0 ? D.sign : D.digits[r - 1];
        row.dots.forEach((x, k) => {
          ctx.beginPath(); ctx.arc(x, row.y, row.r, 0, 7);
          ctx.fillStyle = k === win ? C.red : alpha(C.red, 0.08 + 0.6 * pr[k]); ctx.fill();
          ctx.fillStyle = k === win ? "#fff" : C.soft; ctx.textAlign = "center"; ctx.font = `${Math.max(10, row.r * 1.1)}px Literata, Georgia, serif`;
          ctx.fillText(r === 0 ? ["+", "−"][k] : k, x, row.y + 1); ctx.font = "13px Literata, Georgia, serif";
        });
      });
    }
    // grids
    geo.grids.forEach((g, li) => {
      ctx.fillStyle = C.ink; ctx.textAlign = "left"; ctx.font = "600 14px Literata, Georgia, serif";
      ctx.fillText(`Layer ${li + 1} · 512 neurons`, g.x, g.y - 13); ctx.font = "13px Literata, Georgia, serif";
      const pad = Math.max(0.5, g.cell * 0.1);
      for (let j = 0; j < 512; j++) {
        const [x, y] = cellPos(g, j), v = A[li][j];
        ctx.fillStyle = S.off[li].has(j) ? C.ink : v > 0 ? alpha(C.red, 0.25 + 0.75 * Math.min(1, v / mx[li])) : C.off;
        ctx.fillRect(x + pad, y + pad, g.cell - 2 * pad, g.cell - 2 * pad);
      }
      const mark = (j, col, lw) => { const [x, y] = cellPos(g, j); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x + 0.5, y + 0.5, g.cell - 1, g.cell - 1); };
      if (S.sel.L === li + 1) mark(S.sel.j, C.blue, 2.5);
      if (hover && hover.L === li + 1) mark(hover.j, C.ink, 1.5);
    });
  }
  function hit(ev) {
    if (!geo) return null;
    const r = canvas.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    for (let li = 0; li < 2; li++) {
      const g = geo.grids[li], c = Math.floor((x - g.x) / g.cell), rr = Math.floor((y - g.y) / g.cell);
      if (c >= 0 && c < g.cols && rr >= 0 && rr < g.rows) return { L: li + 1, j: rr * g.cols + c };
    }
    return null;
  }
  canvas.addEventListener("mousemove", ev => {
    const h = hit(ev), tip = $("tip");
    if (JSON.stringify(h) !== JSON.stringify(hover)) { hover = h; draw(); }
    if (h) {
      const cd = card(h.L, h.j), v = R.acts[h.L - 1][h.j];
      tip.textContent = `Layer ${h.L} · N${h.j}: ${cd.dead ? "never fires (dead)" : cd.roles[0] ? cd.roles[0].what : "no single clear job"} · ${S.off[h.L - 1].has(h.j) ? "switched off" : v > 0 ? "firing " + v.toFixed(2) : "silent"}`;
      tip.style.left = Math.min(innerWidth - 270, ev.clientX + 14) + "px"; tip.style.top = ev.clientY + 14 + "px"; tip.style.opacity = 1;
    } else tip.style.opacity = 0;
  });
  canvas.addEventListener("mouseleave", () => { hover = null; $("tip").style.opacity = 0; draw(); });
  canvas.addEventListener("click", ev => {
    const h = hit(ev); if (!h) return;
    const same = S.sel.L === h.L && S.sel.j === h.j;
    S.sel = h;
    if (opts.toggleOnClick || same) { const s = S.off[h.L - 1]; s.has(h.j) ? s.delete(h.j) : s.add(h.j); }
    update();
  });
  return { draw };
}
const views = [NetView($("net1"), { toggleOnClick: true }), NetView($("net2"), { gridsOnly: true })];

/* ---------- chapter 2: numbers ---------- */
function digitsOf(x) { return [Math.floor(x / 100) % 10, Math.floor(x / 10) % 10, x % 10]; }
function buildWheels() {
  const grp = (name, key) => `<div class="wgroup"><span class="cap">${name}</span>` +
    ["100s", "10s", "1s"].map((p, i) => `<div class="wheel" role="group" aria-label="${name} ${p}">` +
      Array.from({ length: 10 }, (_, d) => `<button data-k="${key}" data-p="${i}" data-d="${d}" aria-label="${name} ${p} digit ${d}">${d}</button>`).join("") + `</div>`).join("") + `</div>`;
  $("wheels").innerHTML = grp("first number", "a") + `<div class="ops" role="group" aria-label="Operation" id="op2">${OPS.map((o, k) => `<button data-op="${k}">${o}</button>`).join("")}</div>` + grp("second number", "b");
  $("wheels").addEventListener("click", e => {
    const t = e.target.closest("button"); if (!t) return;
    if (t.dataset.op) return setProblem(S.a, S.b, +t.dataset.op);
    const k = t.dataset.k, ds = digitsOf(S[k]); ds[+t.dataset.p] = +t.dataset.d;
    const v = ds[0] * 100 + ds[1] * 10 + ds[2];
    k === "a" ? setProblem(v, S.b) : setProblem(S.a, v);
  });
}
function renderNumbers() {
  const da = digitsOf(S.a), db = digitsOf(S.b);
  document.querySelectorAll("#wheels .wheel button").forEach(b => {
    const ds = b.dataset.k === "a" ? da : db;
    b.setAttribute("aria-pressed", ds[+b.dataset.p] === +b.dataset.d);
    b.disabled = S.op === 2 && b.dataset.p === "0" && b.dataset.d !== "0";
  });
  document.querySelectorAll("#op2 button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.op === S.op));
  const groups = [["a: 100s", 10], ["a: 10s", 10], ["a: 1s", 10], ["b: 100s", 10], ["b: 10s", 10], ["b: 1s", 10], ["operation", 3]];
  const on = new Set(R.idx);
  let base = 0;
  $("instrip").innerHTML = groups.map(([n, k]) => {
    const html = `<div class="g"><small>${n}</small><div class="cells">${Array.from({ length: k }, (_, i) => `<i class="${on.has(base + i) ? "on" : ""}" title="${n} = ${k === 3 ? OPS[i] : i}"></i>`).join("")}</div></div>`;
    base += k; return html;
  }).join("") + `<div class="g"><small>switches on</small><b>7 of 63</b></div>`;
  $("outq").textContent = `${S.a} ${OPS[S.op]} ${S.b}`;
  const cols = [["sign", ["+", "−"], D.signProb, D.sign], ...["1000s", "100s", "10s", "1s"].map((n, p) => [n, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], D.probs[p], D.digits[p]])];
  $("outs").innerHTML = cols.map(([n, labels, pr, win]) => `<div class="col"><small>${n}</small>` +
    labels.map((l, k) => `<div class="p ${k === win ? "win" : ""}"><span>${l}</span><div class="bar r"><i style="width:${(100 * pr[k]).toFixed(1)}%"></i></div></div>`).join("") + `</div>`).join("");
}

/* ---------- chapter 3: card, effect, case ---------- */
function weightMap(j) {
  const W = M.layers[0].W, row = Array.from(W.subarray(j * 63, j * 63 + 63)), m = Math.max(...row.map(Math.abs));
  const cell = w => `<i style="background:${w >= 0 ? alpha(C.red, Math.abs(w) / m) : alpha(C.blue, Math.abs(w) / m)}" title="${w.toFixed(2)}"></i>`;
  const names = ["a 100s", "a 10s", "a 1s", "b 100s", "b 10s", "b 1s"];
  return `<div class="wmap"><span></span>${[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(d => `<small style="text-align:center">${d}</small>`).join("")}` +
    names.map((n, g) => `<small>${n}</small>` + row.slice(g * 10, g * 10 + 10).map(cell).join("")).join("") +
    `<small>+ − ×</small>` + row.slice(60, 63).map(cell).join("") + `<span style="grid-column:span 7"></span></div>`;
}
function renderCard() {
  const { L, j } = S.sel, cd = card(L, j), v = R.acts[L - 1][j], off = S.off[L - 1].has(j);
  const status = off ? `<b>switched off</b>` : v > 0 ? `<b class="bad">firing (${v.toFixed(2)})</b>` : `<b>silent</b>`;
  let html = `<h3>Layer ${L} · neuron N${j}</h3><p class="soft" style="margin:0 0 10px">On ${S.a} ${OPS[S.op]} ${S.b}: ${status}</p>`;
  if (cd.dead) html += `<p>This neuron <b>never fires</b> on any of the 2,010,000 problems: a dead neuron. 45 of the 512 in layer 2 are dead. In chapter 6 we recycle them.</p>`;
  else if (cd.roles.length) {
    html += `<b>What it responds to</b><div class="hbars" style="margin:8px 0 14px">` + cd.roles.map(r =>
      `<div style="font-size:15px">${esc(r.what)}<div class="row" style="gap:8px"><div class="bar ${r.r < 0 ? "" : "r"}" style="flex:1"><i style="width:${Math.abs(r.r) * 100}%"></i></div><small class="soft">${r.r > 0 ? "fires more" : "goes quiet"} · r ${r.r.toFixed(2)}</small></div></div>`).join("") + `</div>`;
  } else html += `<p class="soft">No single clear job: it works as part of a team (its link to every tracked event is weaker than 0.3).</p>`;
  html += `<b>How often it fires</b><div class="hbars" style="margin:8px 0 14px">` + ["+", "-", "*"].map((o, k) =>
    `<div class="h" style="grid-template-columns:2em minmax(0,1fr) 3.5em"><span>${OPS[k]}</span><div class="bar r"><i style="width:${cd.rate[o] * 100}%"></i></div><small>${pct(cd.rate[o], 0)}</small></div>`).join("") + `</div>`;
  if (L === 1) html += `<b>What it looks at</b><p class="soft" style="font-size:15px;margin:4px 0 8px">Its weight on each input switch: red pushes it to fire, blue holds it back. Because exactly one switch per column is on, this table fully explains when it fires.</p>` + weightMap(j);
  else {
    const W = M.layers[1].W, ctr = [...Array(512).keys()].map(k => [k, W[j * 512 + k] * R.acts[0][k]]).filter(x => x[1] !== 0).sort((p, q) => Math.abs(q[1]) - Math.abs(p[1])).slice(0, 5);
    html += `<b>Who it listens to on this sum</b><div class="chips">` + (ctr.length ? ctr.map(([k, c]) => `<button class="chip" data-l="1" data-j="${k}" style="min-height:32px">${c > 0 ? "+" : "−"} L1 N${k}</button>`).join("") : `<span class="soft">nothing: all its inputs are silent</span>`) + `</div>`;
  }
  html += `<div class="row" style="margin-top:14px"><button id="ctog" class="${off ? "primary" : "warn"}">${off ? "Switch it back on" : "Switch it off"}</button></div>`;
  $("card").innerHTML = html;
  $("ctog").onclick = () => { const s = S.off[L - 1]; s.has(j) ? s.delete(j) : s.add(j); update(); };
  $("card").querySelectorAll(".chip[data-j]").forEach(b => (b.onclick = () => { S.sel = { L: +b.dataset.l, j: +b.dataset.j }; update(); }));
}
const SAMPLE = E.problems(1500, 11);
let effTimer = 0, baseAcc = null;
function accuracy(off) {
  const ok = [0, 0, 0], n = [0, 0, 0];
  for (const [a, b, op] of SAMPLE) { n[op]++; if (E.decode(E.forward(M, a, b, op, off).logits).value === E.compute(a, b, op)) ok[op]++; }
  return ok.map((x, k) => x / n[k]);
}
function scheduleEffect() {
  const n = S.off[0].size + S.off[1].size;
  $("offcount").textContent = n ? `${n} switched off` : "none switched off";
  clearTimeout(effTimer);
  effTimer = setTimeout(() => {
    baseAcc = baseAcc || accuracy(null);
    const acc = n ? accuracy(S.off) : baseAcc;
    $("effect").innerHTML = OPS.map((o, k) => `<div class="h"><span>${o} on 500 random sums</span><div class="bar ${acc[k] < baseAcc[k] - 0.001 ? "r" : ""}"><i style="width:${acc[k] * 100}%"></i></div><b>${pct(acc[k])}</b></div>`).join("") +
      (n ? "" : `<p class="soft" style="margin:4px 0 0;font-size:15px">Switch some neurons off to see what breaks.</p>`);
  }, 120);
}
function roleNeurons(what, k) {
  const all = [];
  for (const L of [1, 2]) F.cards["h" + L].forEach((c, j) => c.roles.forEach(r => { if (r.what === what) all.push([L, j, Math.abs(r.r)]); }));
  return all.sort((p, q) => q[2] - p[2]).slice(0, k);
}
$("pCarry").onclick = () => {
  S.off = [new Set(), new Set()];
  const ids = roleNeurons("carry into the thousands (addition)", 40).filter(x => x[0] === 1).slice(0, 10);
  for (const [L, j] of ids) S.off[L - 1].add(j);
  S.sel = { L: 1, j: ids[0][1] };
  setProblem(456, 789, 0);
};
$("pRand").onclick = () => {
  S.off = [new Set(), new Set()];
  while (S.off[0].size + S.off[1].size < 10) { const L = Math.random() < 0.5 ? 0 : 1, j = Math.floor(Math.random() * 512); if (!(L === 1 && DEAD2.has(j))) S.off[L].add(j); }
  update();
};
$("pReset").onclick = () => { S.off = [new Set(), new Set()]; update(); };
$("case").onclick = () => { S.off = [new Set(), new Set()]; S.sel = { L: 2, j: 121 }; setProblem(99, 1, 0); };
$("fix").onclick = () => { if (!(S.a === 99 && S.b === 1 && S.op === 0)) { S.off = [new Set(), new Set()]; S.a = 99; S.b = 1; S.op = 0; } S.off[1].add(121); S.sel = { L: 2, j: 121 }; update(); };
function renderCase() {
  const is = S.a === 99 && S.b === 1 && S.op === 0;
  if (!is) { $("caseans").textContent = "99 + 1 = ?"; $("casenote").textContent = "Load the case to see the network's answer and how sure it is."; return; }
  $("caseans").innerHTML = `99 + 1 = <span class="${D.value === 100 ? "ok" : "bad"}">${D.value}</span>`;
  const p = D.probs[1];
  $("casenote").innerHTML = (S.off[1].has(121) ? `With N121 switched off the hundreds slot picks 1 (${pct(p[1], 0)} sure), and the answer is right. Switching off this one neuron costs almost nothing elsewhere: see the effect panel above.` :
    `Hundreds slot: ${pct(p[0], 0)} for 0, ${pct(p[1], 0)} for 1. Similar sums like 98 + 2 are answered with a wide safety margin (median +11.3); 99 + 1 has −1.7. N121 is firing at ${R.acts[1][121].toFixed(2)}, where on its look-alikes it averages 0.03.`) +
    (S.off[0].size + S.off[1].size > (S.off[1].has(121) ? 1 : 0) ? " (Other neurons are switched off too.)" : "");
}

/* ---------- chapter 6: the expansion lab ---------- */
const lab = (() => {
  let G = null, hist = [], log = [], grownAt = 0, busy = false;
  const fresh = () => ({ m: M, dead: [new Set(), new Set(DEAD2)], signs: false });
  G = fresh();
  const canvas = $("arch"), ctx = canvas.getContext("2d"), AH = +canvas.getAttribute("height");
  function shape(m) { return [m.inDim, ...E.widths(m), 42].join(" → "); }
  function apply(fn, msg) {
    if (busy) return;
    busy = true; setBusy(true, "Working…");
    setTimeout(() => {
      try { hist.push(G); G = fn(G); grownAt = performance.now(); log.unshift(msg); quickCheck(); }
      catch (e) { console.error(e); log.unshift("That step failed: " + e.message); }
      busy = false; setBusy(false); refresh(); animate();
    }, 30);
  }
  function setBusy(b, t) { document.querySelectorAll("#grow .tools button, #gUndo, #gReset, #sGrow, #pCheck").forEach(x => (x.disabled = b)); if (b) $("pRes").textContent = t; }
  function quickCheck() {
    let same = 0, mx = 0; const P = E.problems(60, 99);
    for (const [a, b, op] of P) { const x = E.forward(M, a, b, op).logits, y = E.forward(G.m, a, b, op).logits; for (let k = 0; k < 42; k++) mx = Math.max(mx, Math.abs(x[k] - y[k])); same += E.decode(x).value === E.decode(y).value; }
    log[0] += ` · quick check: ${same}/60 identical answers`;
    $("pRes").textContent = "Press the button above for a full check of 2,000 sums.";
  }
  const ops = {
    recycle: g => { const m = g.dead.reduce((m, d, i) => (d.size ? E.recycle(m, i, d) : m), g.m); return { ...g, m, dead: g.dead.map(() => new Set()) }; },
    widen: g => { let m = g.m; g.m.layers.forEach((L, i) => { if (L.out < 2048) m = E.widen(m, i, Math.min(2048, L.out * 2), 10 + i, g.dead[i]); }); return { ...g, m }; },
    deepen: g => {
      const w = E.widths(g.m); let i = -1;
      for (let k = w.length - 1; k >= 0; k--) if (w[k] <= 1024) { i = k; break; }
      if (i < 0) throw new Error("all layers are wider than 1,024; add layers before widening");
      const m = E.deepen(g.m, i, 20 + w.length), dead = [...g.dead]; dead.splice(i + 1, 0, new Set());
      return { ...g, m, dead };
    },
    inputs: g => ({ ...g, m: E.addInputs(g.m), signs: true }),
  };
  $("gRecycle").onclick = () => G.dead.some(d => d.size) ? apply(ops.recycle, `Recycled ${G.dead.reduce((s, d) => s + d.size, 0)} dead neurons`) : note("No dead neurons left to recycle.");
  $("gWiden").onclick = () => E.widths(G.m).every(w => w >= 2048) ? note("Every layer already has 2,048 neurons (the limit here).") : apply(ops.widen, `Widened to ${E.widths(ops.widen(G).m).join(", ")}`.replace(/.*/, s => s));
  $("gDeepen").onclick = () => E.widths(G.m).length >= 7 ? note("7 layers is the limit here.") : apply(ops.deepen, `Added a layer (now ${E.widths(G.m).length + 1} layers)`);
  $("gInputs").onclick = () => G.signs ? note("The sign inputs are already there.") : apply(ops.inputs, "Added 2 sign inputs (63 → 65)");
  $("gUndo").onclick = () => { if (hist.length) { G = hist.pop(); log.shift(); refresh(); } };
  $("gReset").onclick = () => { G = fresh(); hist = []; log = []; $("pRes").textContent = "Not checked yet."; $("pBar").style.width = 0; refresh(); };
  function note(t) { log.unshift(t); refresh(); }
  // faster widen message without computing twice
  $("gWiden").onclick = () => { if (E.widths(G.m).every(w => w >= 2048)) return note("Every layer already has 2,048 neurons (the limit here)."); apply(ops.widen, `Widened every layer (up to ×2)`); };

  /* build your own */
  $("sDepth").oninput = e => ($("vDepth").textContent = e.target.value);
  $("sWidth").oninput = e => ($("vWidth").textContent = fmt(+e.target.value));
  $("sGrow").onclick = () => {
    const depth = +$("sDepth").value, width = +$("sWidth").value;
    G = fresh(); hist = []; log = [];
    apply(g => {
      g = ops.recycle(g);
      let m = g.m, orig = [0, 1], dead = [new Set(), new Set()];
      for (let k = 0; k < depth - 2; k++) { const t = orig[k % 2]; m = E.deepen(m, t, 40 + k); dead.splice(t + 1, 0, new Set()); if (t < orig[1]) orig[1]++; }
      m.layers.forEach((L, i) => { if (L.out < width) m = E.widen(m, i, width, 60 + i); });
      return { ...g, m, dead };
    }, `Built a ${depth}-layer network with ${fmt(width)} neurons per layer`);
    $("arch").scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  };

  /* full check, with progress and time remaining */
  $("pCheck").onclick = () => {
    if (busy) return;
    busy = true; setBusy(true, "Checking…");
    const P = E.problems(2000, 5), t0 = performance.now(); let i = 0, same = 0, mx = 0, okS = 0, okB = 0;
    const step = () => {
      const end = performance.now() + 40;
      while (i < P.length && performance.now() < end) {
        const [a, b, op] = P[i++], x = E.forward(M, a, b, op).logits, y = E.forward(G.m, a, b, op).logits;
        for (let k = 0; k < 42; k++) mx = Math.max(mx, Math.abs(x[k] - y[k]));
        const dx = E.decode(x).value, dy = E.decode(y).value, t = E.compute(a, b, op);
        same += dx === dy; okS += dx === t; okB += dy === t;
      }
      const el = (performance.now() - t0) / 1000, left = el / i * (P.length - i);
      $("pBar").style.width = (100 * i / P.length) + "%";
      $("pRes").textContent = `${fmt(i)} / ${fmt(P.length)} checked · about ${Math.ceil(left)} s left`;
      if (i < P.length) return setTimeout(step, 0);
      busy = false; setBusy(false);
      $("pRes").innerHTML = `<b class="${same === P.length ? "ok" : "bad"}">${fmt(same)} / ${fmt(P.length)} identical answers</b> · largest score difference ${mx.toExponential(1)} · small network right on ${fmt(okS)}, grown network on ${fmt(okB)} · ${el.toFixed(1)} s`;
    };
    step();
  };

  /* architecture drawing */
  function drawArch(t = 1) {
    const w = canvas.clientWidth; if (!w) return;
    const H = AH, dpr = devicePixelRatio || 1;
    canvas.style.height = H + "px"; canvas.width = w * dpr; canvas.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, H);
    const m = G.m, rows = 32, top = 30, bot = 34;
    const cols = [Math.ceil(m.inDim / rows), ...E.widths(m).map(x => x / rows), 2];
    const gap = Math.max(14, Math.min(40, w * 0.03)), cell = Math.min((w - gap * (cols.length - 1)) / cols.reduce((s, c) => s + c, 0), (H - top - bot) / rows);
    const totalW = cols.reduce((s, c) => s + c * cell, 0) + gap * (cols.length - 1);
    let x = (w - totalW) / 2; const y0 = top + (H - top - bot - rows * cell) / 2;
    const r = E.forward(G.m, S.a, S.b, S.op);
    const boxes = cols.map(c => { const b = { x, w: c * cell }; x += c * cell + gap; return b; });
    // connection bands
    for (let k = 0; k + 1 < boxes.length; k++) {
      const a = boxes[k], b = boxes[k + 1];
      ctx.fillStyle = alpha(C.soft, 0.08); ctx.beginPath(); ctx.moveTo(a.x + a.w, y0); ctx.lineTo(b.x, y0); ctx.lineTo(b.x, y0 + rows * cell); ctx.lineTo(a.x + a.w, y0 + rows * cell); ctx.fill();
    }
    const fadeNew = Math.min(1, t);
    boxes.forEach((bx, k) => {
      const isIn = k === 0, isOut = k === boxes.length - 1, n = isIn ? m.inDim : isOut ? 42 : m.layers[k - 1].out;
      const tag = isIn || isOut ? null : m.layers[k - 1].tag, act = isIn || isOut ? null : r.acts[k - 1], mx = act ? Math.max(1e-6, ...act) : 1;
      const on = isIn ? new Set(r.idx) : null, pad = cell > 3 ? 0.6 : 0;
      for (let j = 0; j < n; j++) {
        const cx = bx.x + Math.floor(j / rows) * cell, cy = y0 + (j % rows) * cell;
        let col;
        if (isIn) col = on.has(j) ? C.red : j >= 63 ? C.blue : alpha(C.soft, 0.35);
        else if (isOut) col = alpha(C.soft, 0.35);
        else if (act[j] > 0) col = alpha(C.red, 0.3 + 0.7 * Math.min(1, act[j] / mx));
        else col = tag[j] ? alpha(C.blue, 0.25 + 0.5 * fadeNew) : alpha(C.soft, 0.35);
        ctx.fillStyle = col; ctx.fillRect(cx + pad, cy + pad, Math.max(0.7, cell - 2 * pad), Math.max(0.7, cell - 2 * pad));
      }
      const room = bx.w + gap;
      const lab = (long, short, y, font, col) => {
        ctx.font = font; ctx.fillStyle = col; ctx.textAlign = "center";
        const t = ctx.measureText(long).width < room ? long : short, tw = ctx.measureText(t).width;
        ctx.fillText(t, Math.max(tw / 2, Math.min(w - tw / 2, bx.x + bx.w / 2)), y);
      };
      lab(isIn ? "inputs" : isOut ? "answer" : `layer ${k}`, isIn ? "in" : isOut ? "out" : `L${k}`, top - 12, "600 13px Literata, Georgia, serif", C.ink);
      lab(fmt(n), n >= 1000 ? (n / 1024).toFixed(n % 1024 ? 1 : 0) + "k" : String(n), y0 + rows * cell + 18, "13px Literata, Georgia, serif", C.soft);
    });
  }
  function animate() {
    if (reduced) return drawArch(1);
    const f = () => { const t = (performance.now() - grownAt) / 700; drawArch(t); if (t < 1) requestAnimationFrame(f); };
    f();
  }
  let lastKey = "";
  function refresh() {
    if (!R) return;
    $("pShape").textContent = shape(G.m);
    $("pParams").innerHTML = `<b>${fmt(E.params(G.m))}</b>` + (G.m === M ? "" : ` <span class="soft">(small: ${fmt(E.params(M))})</span>`);
    const z = E.zeros(G.m); $("pZeros").textContent = `${fmt(z)} (${pct(z / E.params(G.m), 2)})`;
    const a = E.forward(M, S.a, S.b, S.op).logits, b = E.forward(G.m, S.a, S.b, S.op).logits;
    let mx = 0; for (let k = 0; k < 42; k++) mx = Math.max(mx, Math.abs(a[k] - b[k]));
    const q = `${S.a} ${OPS[S.op]} ${S.b} = `;
    $("pSmall").textContent = q + E.decode(a).value; $("pBig").textContent = q + E.decode(b).value;
    $("pDiff").textContent = mx === 0 ? "0 (identical)" : mx.toExponential(1);
    $("pLog").innerHTML = log.slice(0, 4).map((l, i) => `<span class="${i ? "soft" : ""}">${esc(l)}</span>`).join("<br>");
    $("gUndo").disabled = busy || !hist.length;
    drawArch(2);
  }
  new ResizeObserver(() => drawArch(2)).observe(canvas);
  return { refresh };
})();

/* ---------- race chart, seed bars, timeline ---------- */
function drawRace() {
  const svg = $("race"), w = svg.clientWidth, h = 320, L = 44, Rm = 12, T = 12, B = 34;
  const X = e => L + (w - L - Rm) * e / 130, Y = v => T + (h - T - B) * (1 - v);
  const path = (arr, k) => arr.map((p, i) => `${i ? "L" : "M"}${X(p.epoch).toFixed(1)},${Y(p[k]).toFixed(1)}`).join("");
  let g = "";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) g += `<line x1="${L}" x2="${w - Rm}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="13" fill="var(--soft)">${v * 100}%</text>`;
  for (const e of [0, 25, 50, 75, 100, 125]) g += `<text x="${X(e)}" y="${h - 12}" text-anchor="middle" font-size="13" fill="var(--soft)">${e}</text>`;
  g += `<text x="${w - Rm}" y="${h - 12}" text-anchor="end" font-size="13" fill="var(--soft)">epochs</text>`;
  g += `<line x1="${L}" x2="${w - Rm}" y1="${Y(0.99)}" y2="${Y(0.99)}" stroke="var(--soft)" stroke-dasharray="2 4"/>`;
  g += `<path d="${path(F.race_scratch, "old")}" fill="none" stroke="var(--red)" stroke-width="2" stroke-dasharray="6 5"/>`;
  g += `<path d="${path(F.race_warm, "old")}" fill="none" stroke="var(--blue)" stroke-width="2" stroke-dasharray="6 5"/>`;
  g += `<path d="${path(F.race_scratch, "new")}" fill="none" stroke="var(--red)" stroke-width="2.5"/>`;
  g += `<path d="${path(F.race_warm, "new")}" fill="none" stroke="var(--blue)" stroke-width="2.5"/>`;
  for (const [e, c] of [[35, "var(--blue)"], [58, "var(--red)"]]) g += `<circle cx="${X(e)}" cy="${Y(0.99)}" r="5" fill="${c}"/>`;
  svg.innerHTML = g;
}
function renderSeeds() {
  const S2 = F.finetune_seeds, mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  const rows = [["small network, kept training", "small_continued", ""], ["grown wider", "wider_warm", ""], ["grown wider and deeper", "deep_wide_warm", ""], ["same size, from scratch", "deep_wide_scratch", "r"]];
  $("seeds").innerHTML = rows.map(([n, k, c]) => { const v = mean(S2[k].new_heldout); return `<div class="h"><span>${n}</span><div class="bar ${c}"><i style="width:${Math.max(0, (v - 0.8) / 0.2) * 100}%"></i></div><b>${pct(v)}</b></div>`; }).join("") +
    `<small class="soft">New skill, unseen problems. Bars start at 80%.</small>`;
}
function renderTimeline() {
  const ex = F.expansion.deep_wide, d4 = F.d4.ops, d4n = Object.values(d4).reduce((s, o) => s + o.n, 0), d4w = Object.values(d4).reduce((s, o) => s + o.n_wrong, 0);
  const steps = [
    ["Train the small calculator", "2 layers of 512 neurons, 316,970 learned numbers.", [["2,009,999 / 2,010,000 right", ""]]],
    ["Grow it wider and deeper", `Recycle, add 2 layers, widen to 4 × 1,024: ${fmt(ex.weights.parameters)} numbers, none of them zero.`, [[`identical answers on all ${fmt(ex.verification.problems)} problems`, ""]]],
    ["Add sign inputs for negative numbers", "Two new inputs, silent on the old problems, then fine-tuning.", [["identical on all 2,010,000 old problems", ""], ["8,031,603 / 8,031,603 right", ""], ["100% after 13 epochs; 41 from scratch", "r"]]],
    ["Add a fourth digit", "New digit columns cancel out on old problems; trained on under 0.5% of the new ones.", [["identical on all 8,031,603 old problems", ""], [`${fmt(d4n - d4w)} / ${fmt(d4n)} right`, ""]]],
  ];
  $("timeline").innerHTML = steps.map(([t, d, b], i) => `<div class="st"><span class="dot">${i + 1}</span><div><b>${t}</b><div class="soft" style="font-size:15px">${d}</div><div>${b.map(([x, c]) => `<span class="badge ${c}">${x}</span>`).join("")}</div></div></div>`).join("");
}

/* ---------- boot ---------- */
readColors();
window.APP = { E, F, M, $, fmt, pct, esc, alpha, C, OPS, reduced, readColors };
buildWheels(); renderSeeds(); renderTimeline();
update(); drawRace();
const ro = new ResizeObserver(() => { views.forEach(v => v.draw()); drawRace(); });
ro.observe(document.body);
const themeObs = new MutationObserver(() => { readColors(); update(); });
themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); update(); });
}
