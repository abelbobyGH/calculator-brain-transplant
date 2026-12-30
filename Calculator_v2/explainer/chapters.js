{
const { E, F, M, $, fmt, pct, esc, alpha, C, OPS, reduced } = window.APP;
const SG = E.load(window.MODELS.signed), D4 = E.load(window.MODELS.d4);
const ans = (m, a, b, op) => E.decode(E.forward(m, a, b, op).logits).value;
const num = v => (v < 0 ? "−" + Math.abs(v) : String(v)), expr = (a, b, op) => `${num(a)} ${OPS[op]} ${b < 0 ? "(" + num(b) + ")" : b}`;
const cvs = (el, h) => { const w = el.clientWidth, d = devicePixelRatio || 1; el.style.height = h + "px"; el.width = w * d; el.height = h * d; const c = el.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); return [c, w]; };
const opButtons = (id, get, set) => {
  const g = $(id);
  g.addEventListener("click", e => { const b = e.target.closest("button"); if (b) set(+b.dataset.op); });
  return () => g.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.op === get()));
};
function lineChart(svg, series, xMax, opt = {}) {
  const w = svg.clientWidth, h = +svg.getAttribute("height"), L = 44, R = 10, T = 10, B = 30;
  if (!w) return;
  const X = x => L + (w - L - R) * x / Math.max(1, xMax), Y = v => T + (h - T - B) * (1 - v);
  let g = "";
  for (const v of [0, 0.5, 1]) g += `<line x1="${L}" x2="${w - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="13" fill="var(--soft)">${v * 100}%</text>`;
  g += `<text x="${w - R}" y="${h - 8}" text-anchor="end" font-size="13" fill="var(--soft)">${opt.xLabel || ""}</text><text x="${L}" y="${h - 8}" font-size="13" fill="var(--soft)">0</text>`;
  for (const s of series) if (s.pts.length) g += `<path d="${s.pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("")}" fill="none" stroke="${s.color}" stroke-width="2.5" ${s.faint ? 'stroke-opacity=".45"' : ""} ${s.dash ? 'stroke-dasharray="6 5"' : ""}/>`;
  svg.innerHTML = g;
}

/* ===== chapter 4: train a tiny calculator live ===== */
const T = { net: null, run: false, step: 0, hist: [], all: [], seen: null, ok: null, evalPtr: 0, train: [], r: null, partial: null };
function tSetup() {
  T.r = E.rng(42); T.all = [];
  for (const op of [0, 2]) for (let a = 0; a < 100; a++) for (let b = 0; b < 100; b++) T.all.push([a, b, op]);
  const share = +$("tShare").value / 100;
  T.seen = new Uint8Array(T.all.length).map(() => (T.r() < share ? 1 : 0));
  T.train = T.all.filter((_, i) => T.seen[i]);
  T.ok = new Uint8Array(T.all.length);
  T.net = E.TinyNet(+$("tSize").value, 7);
  T.step = 0; T.hist = [[0, 0, 0, 0, 0]]; T.evalPtr = 0; T.partial = null;
  tDraw();
}
function tAcc() {
  const s = [0, 0, 0, 0], n = [0, 0, 0, 0];
  T.all.forEach((p, i) => { const k = (p[2] === 2 ? 2 : 0) + (T.seen[i] ? 0 : 1); n[k]++; s[k] += T.ok[i]; });
  return s.map((x, k) => x / Math.max(1, n[k]));
}
function tDraw() {
  const h = T.hist, xMax = Math.max(2000, h[h.length - 1][0]);
  lineChart($("tChart"), [
    { pts: h.map(p => [p[0], p[2]]), color: "var(--blue)", faint: true }, { pts: h.map(p => [p[0], p[1]]), color: "var(--blue)" },
    { pts: h.map(p => [p[0], p[4]]), color: "var(--red)", faint: true }, { pts: h.map(p => [p[0], p[3]]), color: "var(--red)" }], xMax, { xLabel: "training steps" });
  for (const [id, off] of [["tGridA", 0], ["tGridM", 10000]]) grid($(id), i => (T.ok[off + i] ? (T.seen[off + i] ? C.blue : C.red) : C.off));
  const last = h[h.length - 1];
  $("tStat").textContent = T.step ? `step ${fmt(T.step)} · never-seen sums ${pct(last[2], 0)} right, never-seen products ${pct(last[4], 0)}` : "";
}
function grid(el, colorOf) {
  const [c, w] = cvs(el, Math.min(el.clientWidth, 260)), s = Math.min(w, 260) / 100;
  c.clearRect(0, 0, w, 260);
  for (let i = 0; i < 10000; i++) { c.fillStyle = colorOf(i); c.fillRect(Math.floor(i / 100) * s, (i % 100) * s, Math.ceil(s), Math.ceil(s)); }
}
function tLoop() {
  if (!T.run) return;
  const t0 = performance.now();
  while (performance.now() - t0 < 26) {
    const batch = []; for (let k = 0; k < 32; k++) batch.push(T.train[Math.floor(T.r() * T.train.length)]);
    T.net.step(batch, T.step < 12000 ? 0.003 : 0.0015); T.step++;
  }
  const t1 = performance.now();
  while (performance.now() - t1 < 14) {
    const p = T.all[T.evalPtr]; T.ok[T.evalPtr] = T.net.predictOK(...p) ? 1 : 0;
    if (++T.evalPtr === T.all.length) { T.evalPtr = 0; T.hist.push([T.step, ...tAcc()]); tDraw(); break; }
  }
  if (T.step >= 60000) { T.run = false; $("tGo").textContent = "Finished"; $("tGo").disabled = true; return; }
  requestAnimationFrame(tLoop);
}
$("tGo").onclick = () => { T.run = !T.run; $("tGo").textContent = T.run ? "Pause" : "Continue training"; if (T.run) tLoop(); };
$("tReset").onclick = () => { T.run = false; $("tGo").textContent = "Start training"; $("tGo").disabled = false; tSetup(); };
$("tShare").oninput = e => { $("vShare").textContent = e.target.value + "%"; $("tReset").onclick(); };
$("tSize").onchange = () => $("tReset").onclick();
function holdoutGrids() {
  const H = F.holdout;
  for (const [id, k] of [["hGridA", "+"], ["hGridM", "*"]]) grid($(id), i => (H[k].ok[i] === "1" ? (H[k].seen[i] === "1" ? C.blue : C.red) : C.off));
  $("hUnseen").textContent = pct(H["*"].unseen_acc, 0);
}

/* ===== chapter 5: confidence map ===== */
const W = { op: 0, ha: 4, hb: 3, marg: null, job: 0 };
const wOps = opButtons("wOps", () => W.op, op => { W.op = op; wCompute(); });
function wCompute() {
  wOps();
  $("vHa").textContent = W.ha * 100; $("vHb").textContent = W.hb * 100;
  const job = ++W.job, marg = new Float32Array(10000); let i = 0;
  const step = () => {
    if (job !== W.job) return;
    const end = performance.now() + 30;
    while (i < 10000 && performance.now() < end) {
      const a = W.ha * 100 + Math.floor(i / 100), b = W.hb * 100 + (i % 100), d = E.decode(E.forward(M, a, b, W.op).logits);
      marg[i] = d.value === E.compute(a, b, W.op) ? d.margin : -1; i++;
    }
    $("wBar").style.width = i / 100 + "%";
    if (i < 10000) return requestAnimationFrame(step);
    W.marg = marg; wDraw();
  };
  step();
}
function wDraw() {
  if (!W.marg) return;
  const el = $("wMap"), [c, w] = cvs(el, Math.min(el.clientWidth, 520)), s = Math.min(w, 520) / 100;
  c.fillStyle = C.bg; c.fillRect(0, 0, w, 520);
  const order = Array.from(W.marg.keys()).sort((p, q) => W.marg[p] - W.marg[q]), rank = new Float32Array(10000);
  order.forEach((i, k) => (rank[i] = k / 9999));
  for (let i = 0; i < 10000; i++) {
    const m = W.marg[i];
    c.fillStyle = m < 0 ? C.ink : alpha(C.red, Math.max(0.05, (1 - rank[i]) ** 4));
    c.fillRect(Math.floor(i / 100) * s, (i % 100) * s, Math.ceil(s), Math.ceil(s));
  }
}
$("wMap").addEventListener("mousemove", ev => {
  if (!W.marg) return;
  const r = $("wMap").getBoundingClientRect(), s = Math.min(r.width, 520) / 100, x = Math.floor((ev.clientX - r.left) / s), y = Math.floor((ev.clientY - r.top) / s);
  if (x < 0 || y < 0 || x > 99 || y > 99) return;
  const a = W.ha * 100 + x, b = W.hb * 100 + y, m = W.marg[x * 100 + y], o = W.op;
  const nine = [0, 1].some(k => { const da = Math.floor(a / 10 ** k) % 10, db = Math.floor(b / 10 ** k) % 10; return o === 0 ? da + db === 9 : da === db; });
  $("wInfo").innerHTML = `${expr(a, b, o)} = ${num(ans(M, a, b, o))} · confidence gap <b>${m < 0 ? "wrong!" : m.toFixed(1)}</b>` +
    (nine ? ` · <span class="bad">${o === 0 ? "a column adds up to 9" : "two digits in a column are equal"}</span>` : "");
});
$("wHa").oninput = e => { W.ha = +e.target.value; wCompute(); };
$("wHb").oninput = e => { W.hb = +e.target.value; wCompute(); };
function wBars() {
  const P = F.p5, rows = [["+ all sums", P["margins_+"].base_rate_propagate, ""], ["+ 200 least sure", P["margins_+"].bottom200_propagate, "r"], ["− all sums", P["margins_-"].base_rate_propagate, ""], ["− 200 least sure", P["margins_-"].bottom200_propagate, "r"]];
  $("wBars").innerHTML = `<small class="soft">Share of sums with a column adding to 9 (or equal digits for −)</small>` +
    rows.map(([n, v, c]) => `<div class="h"><span>${n}</span><div class="bar ${c}"><i style="width:${v * 100}%"></i></div><b>${pct(v, 0)}</b></div>`).join("");
}

/* ===== chapter 7: negative numbers ===== */
const N = { a: -456, b: 789, op: 0 };
const nOps = opButtons("nOps", () => N.op, op => { N.op = op; nSet(N.a, N.b); });
function nSet(a, b) {
  const m = N.op === 2 ? 99 : 999, cl = v => Math.max(-m, Math.min(m, Math.round(+v || 0)));
  N.a = cl(a); N.b = cl(b); nRender();
}
function nRender() {
  nOps();
  if (document.activeElement !== $("nA")) $("nA").value = N.a;
  if (document.activeElement !== $("nB")) $("nB").value = N.b;
  const { a, b, op } = N, v = ans(SG, a, b, op), t = E.compute(a, b, op);
  $("nAns").textContent = v; $("nAns").className = v === t ? "" : "bad";
  const differ = (a < 0) !== (b < 0) && a !== 0 && b !== 0, A = Math.abs(a), B = Math.abs(b);
  let how = "";
  if (op === 0) how = differ ? `The signs differ, so the network really subtracts the sizes: ${Math.max(A, B)} − ${Math.min(A, B)}.` : `The signs agree, so it adds the sizes: ${A} + ${B}.`;
  else if (op === 1) how = differ ? `Subtracting a number of the other sign means adding the sizes: ${A} + ${B}.` : `The signs agree, so it subtracts the sizes.`;
  else how = differ ? "Exactly one number is negative, so the product is negative." : "The signs agree, so the product is positive.";
  $("nNote").innerHTML = (v === t ? "Correct. " : `<b class="bad">Wrong, should be ${t}.</b> `) + how + ` <span class="soft">Range −999 to 999 (× −99 to 99).</span>`;
  const combos = [[A, B], [-A, B], [A, -B], [-A, -B]];
  const rows = combos.map(([x, y]) => {
    const f = E.forward(SG, x, y, op), d = (x < 0) !== (y < 0);
    return `<tr${x === a && y === b ? ' style="background:var(--panel)"' : ""}><td>${expr(x, y, op)}</td><td>${d ? "<b>yes</b>" : "no"}</td><td>${f.acts[0][208] > 0 ? `<b class="bad">${f.acts[0][208].toFixed(2)}</b>` : "silent"}</td><td>${num(E.decode(f.logits).value)}</td></tr>`;
  }).join("");
  $("nXor").innerHTML = `<div class="scroll"><table class="stack" style="width:100%;border-collapse:collapse;font-size:16px"><thead><tr style="text-align:left"><th>Sum</th><th>Signs differ?</th><th>Layer-1 N208</th><th>Answer</th></tr></thead><tbody>${rows}</tbody></table></div>` +
    `<p style="font-size:15px;margin-top:8px">N208 has the same weight (+0.79) on both "negative" inputs: it <b>counts minus signs</b>. It never fires with none, fires on about 40% of problems with one and 69% with two. Counting first and then asking "exactly one?" is the classic two-step recipe for XOR.</p>`;
  const B2 = F.p6.best_neurons, sw = [["+: magnitudes are subtracted", "this + really subtracts the sizes"], ["-: magnitudes are subtracted", "this − really subtracts the sizes"], ["*: result negative", "this product is negative"]];
  const f = E.forward(SG, a, b, op);
  $("nSwitch").innerHTML = sw.map(([k, txt]) => {
    const n = B2[k].h2, v = f.acts[1][n.neuron];
    return `<div style="font-size:15px">N${n.neuron}: ${n.corr > 0 ? "fires when" : "goes quiet when"} ${txt} <span class="soft">(r ${n.corr.toFixed(2)})</span><div class="row" style="gap:8px"><div class="bar r" style="flex:1"><i style="width:${Math.min(100, v * 25)}%"></i></div><small>${v > 0 ? v.toFixed(2) : "silent"}</small></div></div>`;
  }).join("");
}
$("nA").addEventListener("input", e => nSet(e.target.value, N.b));
$("nB").addEventListener("input", e => nSet(N.a, e.target.value));
function nProbe() {
  const LP = F.p6.linear_probes, rows = [["signs differ (XOR)", "Do the signs differ?"], ["+: magnitudes are subtracted", "Is this + really a subtraction?"], ["*: result negative", "Is the product negative?"], ["result negative (+/-)", "Is the + or − answer negative?"]];
  $("nProbe").innerHTML = rows.map(([k, n]) => `<div style="font-size:15px"><b>${n}</b>` + ["input", "layer 1", "layer 2"].map(s =>
    `<div class="h" style="grid-template-columns:4.5em minmax(0,1fr) 3.5em"><small>${s}</small><div class="bar ${LP[k][s] > 0.95 ? "" : "r"}"><i style="width:${LP[k][s] * 100}%"></i></div><small>${pct(LP[k][s], 0)}</small></div>`).join("") + `</div>`).join("");
}

/* ===== chapter 8: bigger numbers ===== */
const B = { a: 4567, b: -1234, op: 0, grown: null };
const bOps = opButtons("bOps", () => B.op, op => { B.op = op; bSet(B.a, B.b); });
function grown() {
  if (!B.grown) { const r = E.rng(5), cal = []; for (let i = 0; i < 3000; i++) { const op = Math.floor(r() * 3), m = op === 2 ? 99 : 999; cal.push([Math.floor(r() * (2 * m + 1)) - m, Math.floor(r() * (2 * m + 1)) - m, op]); } B.grown = E.growDigit(SG, cal); }
  return B.grown;
}
function bSet(a, b) { const m = B.op === 2 ? 99 : 9999, cl = v => Math.max(-m, Math.min(m, Math.round(+v || 0))); B.a = cl(a); B.b = cl(b); bRender(); }
function bRender() {
  bOps();
  if (document.activeElement !== $("bA")) $("bA").value = B.a;
  if (document.activeElement !== $("bB")) $("bB").value = B.b;
  const { a, b, op } = B, t = E.compute(a, b, op), q = expr(a, b, op), fits = Math.abs(a) <= 999 && Math.abs(b) <= 999;
  const show = (title, v, note) => `<div><b>${title}</b><span class="big ${v === null ? "soft" : v === t ? "ok" : "bad"}">${v === null ? "can't read it" : num(v)}</span><div class="soft" style="font-size:15px">${note}</div></div>`;
  const g = ans(grown(), a, b, op), d = ans(D4, a, b, op);
  $("bCards").innerHTML =
    show("3-digit calculator", fits ? ans(SG, a, b, op) : null, fits ? "Both numbers fit in 3 digits." : "It has no input switches for a fourth digit.") +
    show("Just grown, not trained yet", g, g === t ? (fits ? "Same answer as the 3-digit network, as promised." : "Right by luck: the new digit's weights are still random.") : "Old problems still right; the new digit is not learned yet.") +
    show("After 40 epochs of training", d, d === t ? `Right: ${q} = ${num(t)}.` : `Should be ${num(t)}.`);
}
$("bA").addEventListener("input", e => bSet(e.target.value, B.b));
$("bB").addEventListener("input", e => bSet(B.a, e.target.value));
$("bCheck").onclick = () => {
  $("bRes").textContent = "Checking…";
  setTimeout(() => {
    const g = grown(), r = E.rng(77); let same = 0;
    for (let i = 0; i < 2000; i++) { const op = Math.floor(r() * 3), m = op === 2 ? 99 : 999, a = Math.floor(r() * (2 * m + 1)) - m, b = Math.floor(r() * (2 * m + 1)) - m; same += ans(SG, a, b, op) === ans(g, a, b, op); }
    $("bRes").innerHTML = `<b class="ok">${fmt(same)} / 2,000 identical answers</b> (all 8,031,603 were checked in Python).`;
  }, 20);
};
function bStatic() {
  const ops = F.d4.ops, n = Object.values(ops).reduce((s, o) => s + o.n, 0), w = Object.values(ops).reduce((s, o) => s + o.n_wrong, 0);
  $("bN").textContent = fmt(n); $("bW").textContent = fmt(w);
  const by = ops["+"].by_longest_operand_digits;
  $("bLen").innerHTML = Object.entries(by).map(([L, v]) => `<div class="h"><span>${L}-digit numbers</span><div class="bar"><i style="width:${v * 100}%"></i></div><b>${pct(v, 2)}</b></div>`).join("");
  lineChart($("bCurve"), [{ pts: F.d4_hist.map((v, i) => [i, v]), color: "var(--blue)" }], F.d4_hist.length - 1, { xLabel: "epochs" });
}

/* ===== chapter 9: long multiplication ===== */
const LM = { res: null, ev: [], pos: 0, timer: 0 };
function lmStart(play) {
  clearInterval(LM.timer);
  try { LM.res = E.longMultiply(SG, $("mA").value, $("mB").value); }
  catch (e) { $("mNote").innerHTML = `<b class="bad">${esc(e.message)}</b>`; return; }
  LM.ev = [];
  LM.res.steps.forEach((col, ci) => { col.calls.forEach((c, k) => LM.ev.push({ ci, k })); LM.ev.push({ ci, done: true }); });
  LM.ev.push({ sign: true });
  LM.pos = 0;
  $("mNote").textContent = `${fmt(LM.res.calls)} network calls in total.`;
  if (play === "all" || reduced) LM.pos = LM.ev.length;
  lmRender();
  if (play === true && !reduced) LM.timer = setInterval(() => { if (LM.pos >= LM.ev.length) return clearInterval(LM.timer); LM.pos++; lmRender(); }, 260);
}
function lmRender() {
  const R = LM.res; if (!R) return;
  const shown = LM.ev.slice(0, LM.pos), cur = shown[shown.length - 1];
  const doneCols = new Set(shown.filter(e => e.done).map(e => e.ci)), finished = LM.pos >= LM.ev.length;
  const A = R.a.replace("-", ""), Bs = R.b.replace("-", ""), resMag = R.result.replace("-", "");
  const width = Math.max(A.length, Bs.length, resMag.length) + 1;
  const curCall = cur && cur.k !== undefined ? R.steps[cur.ci].calls[cur.k] : null;
  const colOf = s => (s.ci !== undefined ? s.ci : -1), curCol = cur ? colOf(cur) : -1;
  const row = (digits, opt = {}) => {
    const pad = width - digits.length;
    return `<div style="display:grid;grid-template-columns:repeat(${width},1.3em);font-size:clamp(20px,2.6vw,30px);font-weight:600;line-height:1.5">` +
      Array.from({ length: width }, (_, c) => {
        const d = c - pad, place = width - 1 - c, ch = d >= 0 ? digits[d] : (c === pad - 1 && opt.prefix ? opt.prefix : "");
        const hi = opt.hiPlace !== undefined && opt.hiPlace === place, cc = opt.colPlace === place;
        return `<span style="text-align:center;border-radius:6px;${hi ? "background:var(--red);color:#fff;" : cc ? "background:color-mix(in srgb,var(--blue) 18%,transparent);" : ""}">${esc(ch)}</span>`;
      }).join("") + `</div>`;
  };
  const resDigits = [...resMag.padStart(R.steps.length, "0")].reverse();
  const partial = resDigits.map((d, place) => (finished || doneCols.has(place) ? d : " ")).reverse().join("");
  const carryNow = curCol >= 0 ? (cur.done ? R.steps[curCol].carryOut : R.steps[curCol].carryIn) : 0;
  $("mPaper").innerHTML =
    `<div class="soft" style="font-size:14px">carry ${curCol >= 0 ? carryNow : 0}</div>` +
    row(A, { prefix: R.a.startsWith("-") ? "−" : "", hiPlace: curCall && curCall.op === "×" ? curCall.i : undefined, colPlace: curCall ? undefined : undefined }) +
    row(Bs, { prefix: (R.b.startsWith("-") ? "−" : "") || "×", hiPlace: curCall && curCall.op === "×" ? curCall.j : undefined }) +
    `<div style="border-top:2px solid var(--ink);margin:4px 0"></div>` +
    row(partial, { colPlace: curCol, prefix: finished && R.result.startsWith("-") ? "−" : "" }) +
    (finished ? `<p style="margin:10px 0 0">${esc(R.a)} × ${esc(R.b)} = <b>${esc(R.result)}</b> · ${(() => { try { return (BigInt(R.a) * BigInt(R.b)).toString() === R.result ? '<b class="ok">matches exact arithmetic</b>' : '<b class="bad">does not match</b>'; } catch (e) { return ""; } })()}</p>` : "");
  let html = "", lastCol = -1;
  shown.forEach((e, idx) => {
    if (e.ci !== undefined && e.ci !== lastCol) { html += `<div class="soft" style="margin-top:6px">column 10<sup>${e.ci}</sup> · start with carry ${R.steps[e.ci].carryIn}</div>`; lastCol = e.ci; }
    const isCur = idx === shown.length - 1, st = isCur ? ' style="background:var(--panel);font-weight:700"' : "";
    if (e.sign) html += `<div${st}>network: ${R.a.startsWith("-") ? -1 : 1} × ${R.b.startsWith("-") ? -1 : 1} = ${R.sign} → the answer is ${R.sign < 0 ? "negative" : "positive"}</div>`;
    else if (e.done) html += `<div${st} class="ok">→ write ${R.steps[e.ci].digit}, carry ${R.steps[e.ci].carryOut}</div>`;
    else { const c = R.steps[e.ci].calls[e.k]; html += `<div${st}>network: ${c.x} ${c.op} ${c.y} = ${c.r}</div>`; }
  });
  $("mLog").innerHTML = html || `<span class="soft">Press a button to start.</span>`;
  $("mLog").scrollTop = $("mLog").scrollHeight;
}
$("mGo").onclick = () => lmStart(true);
$("mStep").onclick = () => { clearInterval(LM.timer); if (!LM.res) lmStart(false); LM.pos = Math.min(LM.ev.length, LM.pos + 1); lmRender(); };
$("mAll").onclick = () => lmStart("all");
function lmVer() {
  const V = F.longmul, rows = Object.entries(V).filter(([, v]) => v.n);
  $("mVer").innerHTML = rows.map(([k, v]) => `<div class="h"><span>${esc(k.replace("all 3-digit x 3-digit (-999..999)", "every product, −999 to 999").replace(/x/g, "×"))}</span><div class="bar"><i style="width:${(1 - v.wrong / v.n) * 100}%"></i></div><b>${v.wrong} wrong</b></div>`).join("") +
    `<small class="soft">${fmt(rows.reduce((s, [, v]) => s + v.n, 0))} products checked in total.</small>`;
}

/* ===== boot ===== */
function drawAll() { tDraw(); holdoutGrids(); wDraw(); bStatic(); }
tSetup(); holdoutGrids(); wBars(); wCompute(); nRender(); nProbe(); bRender(); bStatic(); lmStart("all"); lmVer();
const ro2 = new ResizeObserver(() => drawAll());
ro2.observe(document.body);
const th2 = new MutationObserver(() => { window.APP.readColors(); drawAll(); });
th2.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { window.APP.readColors(); drawAll(); });
}
