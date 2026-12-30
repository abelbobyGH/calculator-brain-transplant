/* The trained calculator network, running in the browser, plus the
   expansion operations (widen, deepen, recycle, add inputs).
   A model: {layers:[{W,b,out,in,tag}], readout:{W,b,out,in}, inDim}
   W is row-major (out x in). tag[j] marks each neuron: 0 original, 1 new copy, 2 recycled, 3 new layer. */
window.Engine = (() => {
  const OPS = ["+", "-", "*"];

  function f32(b64) {
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return new Float32Array(u.buffer);
  }

  function load(spec) {
    const L = l => ({ W: f32(l.W), b: f32(l.b), out: l.shape[0], in: l.shape[1] });
    const m = { layers: spec.layers.map(L), readout: L(spec.readout), inDim: spec.input_dim, fmt: spec.fmt || { D: 3, nOut: 4, signed: false } };
    m.layers.forEach(l => (l.tag = new Uint8Array(l.out)));
    return m;
  }

  function clone(m) {
    const c = l => ({ W: l.W.slice(), b: l.b.slice(), out: l.out, in: l.in, tag: l.tag ? l.tag.slice() : undefined });
    return { layers: m.layers.map(c), readout: c(m.readout), inDim: m.inDim, fmt: { ...m.fmt } };
  }

  const params = m => [...m.layers, m.readout].reduce((s, l) => s + l.W.length + l.b.length, 0);
  const zeros = m => [...m.layers, m.readout].reduce((s, l) => { let z = 0; for (const w of l.W) if (w === 0) z++; return s + z; }, 0);
  const widths = m => m.layers.map(l => l.out);

  /* --- encoding: which of the 63 (or more) input switches are on --- */
  /* indices of the input switches that are on: D digits of |a|, D digits of |b|, the
     operation, and (for signed models) "a is negative" / "b is negative" */
  function active(a, b, op, fmt = { D: 3, signed: false }) {
    const D = fmt.D, A = Math.abs(a), B = Math.abs(b), idx = [];
    for (let i = 0; i < D; i++) idx.push(i * 10 + Math.floor(A / 10 ** (D - 1 - i)) % 10);
    for (let i = 0; i < D; i++) idx.push(10 * D + i * 10 + Math.floor(B / 10 ** (D - 1 - i)) % 10);
    idx.push(20 * D + op);
    if (fmt.signed) { if (a < 0) idx.push(20 * D + 3); if (b < 0) idx.push(20 * D + 4); }
    return idx;
  }

  function compute(a, b, op) { return op === 0 ? a + b : op === 1 ? a - b : a * b; }

  /* --- forward pass. off: array of Sets (neurons switched off per hidden layer) --- */
  function forward(m, a, b, op, off) {
    const idx = active(a, b, op, m.fmt);
    const acts = [];
    let h = null, nz = null;
    m.layers.forEach((L, li) => {
      const z = new Float32Array(L.out);
      if (li === 0) {
        for (let o = 0; o < L.out; o++) {
          let s = L.b[o]; const r = o * L.in;
          for (const i of idx) s += L.W[r + i];
          z[o] = s;
        }
      } else {
        for (let o = 0; o < L.out; o++) {
          let s = L.b[o]; const r = o * L.in;
          for (let k = 0; k < nz.length; k++) s += L.W[r + nz[k]] * h[nz[k]];
          z[o] = s;
        }
      }
      const offS = off && off[li];
      const nzl = [];
      for (let o = 0; o < L.out; o++) {
        if (z[o] <= 0 || (offS && offS.has(o))) z[o] = 0; else nzl.push(o);
      }
      acts.push(z); h = z; nz = nzl;
    });
    const R = m.readout, logits = new Float32Array(R.out);
    for (let o = 0; o < R.out; o++) {
      let s = R.b[o]; const r = o * R.in;
      for (let k = 0; k < nz.length; k++) s += R.W[r + nz[k]] * h[nz[k]];
      logits[o] = s;
    }
    return { acts, logits, idx };
  }

  /* --- read the answer off the 42 outputs --- */
  function softmax(v) { const m = Math.max(...v); const e = v.map(x => Math.exp(x - m)); const s = e.reduce((p, q) => p + q, 0); return e.map(x => x / s); }
  function decode(logits) {
    const sign = logits[1] > logits[0] ? 1 : 0, nOut = (logits.length - 2) / 10;
    const digits = [], probs = [];
    let margin = logits[sign] - logits[1 - sign];
    for (let p = 0; p < nOut; p++) {
      const g = Array.from(logits.slice(2 + p * 10, 12 + p * 10));
      let best = 0; for (let d = 1; d < 10; d++) if (g[d] > g[best]) best = d;
      const second = Math.max(...g.filter((_, d) => d !== best));
      margin = Math.min(margin, g[best] - second);
      digits.push(best); probs.push(softmax(g));
    }
    const mag = digits.reduce((v, d) => v * 10 + d, 0);
    return { value: sign ? -mag : mag, sign, digits, probs, signProb: softmax([logits[0], logits[1]]), margin };
  }

  /* --- seeded random numbers --- */
  function rng(seed) {
    let t = seed >>> 0;
    const r = () => { t += 0x6D2B79F5; let x = t; x = Math.imul(x ^ (x >>> 15), x | 1); x ^= x + Math.imul(x ^ (x >>> 7), x | 61); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
    r.normal = () => { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
    return r;
  }

  function std(arr) { let s = 0, q = 0; for (const x of arr) { s += x; q += x * x; } const n = arr.length; return Math.sqrt(Math.max(0, q / n - (s / n) ** 2)); }

  const nextOf = (m, i) => (i + 1 < m.layers.length ? m.layers[i + 1] : m.readout);
  function setNext(m, i, L) { if (i + 1 < m.layers.length) m.layers[i + 1] = L; else m.readout = L; }

  /* replace the incoming-weight columns of `N` (out x n) by columns built from cols(newIndex) */
  function rebuildCols(N, nIn, colFn) {
    const W = new Float32Array(N.out * nIn);
    for (let o = 0; o < N.out; o++) for (let c = 0; c < nIn; c++) W[o * nIn + c] = colFn(o, c);
    return { W, b: N.b.slice(), out: N.out, in: nIn, tag: N.tag };
  }

  /* WIDEN layer i to newW neurons: each new neuron copies an existing one;
     the outgoing weights of a neuron are shared among it and its copies by
     random fractions that add up to 1, so the next layer sees the same sum. */
  function widen(m0, i, newW, seed = 1, dead = null) {
    const m = clone(m0), L = m.layers[i], n = L.out, r = rng(seed);
    if (newW <= n) return m;
    const live = []; for (let j = 0; j < n; j++) if (!dead || !dead.has(j)) live.push(j);
    const src = []; for (let j = 0; j < n; j++) src.push(j);
    for (let j = n; j < newW; j++) src.push(live[Math.floor(r() * live.length)]);
    const W = new Float32Array(newW * L.in), b = new Float32Array(newW), tag = new Uint8Array(newW);
    src.forEach((s, j) => { W.set(L.W.subarray(s * L.in, (s + 1) * L.in), j * L.in); b[j] = L.b[s]; tag[j] = j < n ? L.tag[j] : 1; });
    m.layers[i] = { W, b, out: newW, in: L.in, tag };
    const frac = new Float32Array(newW), tot = new Float32Array(n);
    src.forEach((s, j) => { frac[j] = -Math.log(1 - r()); tot[s] += frac[j]; });   // Dirichlet(1) via exponentials
    src.forEach((s, j) => (frac[j] /= tot[s]));
    const N = nextOf(m, i);
    setNext(m, i, rebuildCols(N, newW, (o, c) => N.W[o * N.in + src[c]] * frac[c]));
    if (i + 1 < m.layers.length) m.layers[i + 1].tag = N.tag;
    return m;
  }

  /* random orthogonal n x n matrix (rows), by Gram-Schmidt on a Gaussian matrix */
  function orthogonal(n, r) {
    const Q = new Float64Array(n * n);
    for (let k = 0; k < n * n; k++) Q[k] = r.normal();
    for (let i = 0; i < n; i++) {
      const qi = Q.subarray(i * n, (i + 1) * n);
      for (let pass = 0; pass < 2; pass++)
        for (let j = 0; j < i; j++) {
          const qj = Q.subarray(j * n, (j + 1) * n);
          let d = 0; for (let k = 0; k < n; k++) d += qi[k] * qj[k];
          for (let k = 0; k < n; k++) qi[k] -= d * qj[k];
        }
      let s = 0; for (let k = 0; k < n; k++) s += qi[k] * qi[k];
      s = 1 / Math.sqrt(s); for (let k = 0; k < n; k++) qi[k] *= s;
    }
    return Q;
  }

  /* DEEPEN: insert a new layer after hidden layer i. With a random rotation Q,
     u = ReLU([Q h ; -Q h]) keeps all of h, because Q^T (ReLU(Qh) - ReLU(-Qh)) = Q^T Q h = h.
     The next layer gets N Q^T on the first half and -N Q^T on the second. */
  function deepen(m0, i, seed = 2) {
    const m = clone(m0), n = m.layers[i].out, r = rng(seed);
    const Q = orthogonal(n, r);
    const W = new Float32Array(2 * n * n);
    for (let k = 0; k < n; k++) for (let j = 0; j < n; j++) { W[k * n + j] = Q[k * n + j]; W[(n + k) * n + j] = -Q[k * n + j]; }
    const NL = { W, b: new Float32Array(2 * n), out: 2 * n, in: n, tag: new Uint8Array(2 * n).fill(3) };
    const N = nextOf(m, i);
    const M = new Float64Array(N.out * n);                     // M = N Q^T
    for (let o = 0; o < N.out; o++) {
      const row = N.W.subarray(o * n, (o + 1) * n);
      for (let k = 0; k < n; k++) { let s = 0; const q = Q.subarray(k * n, (k + 1) * n); for (let j = 0; j < n; j++) s += row[j] * q[j]; M[o * n + k] = s; }
    }
    const N2 = rebuildCols(N, 2 * n, (o, c) => (c < n ? M[o * n + c] : -M[o * n + c - n]));
    m.layers.splice(i + 1, 0, NL);
    setNext(m, i + 1, N2);
    return m;
  }

  /* RECYCLE dead neurons of layer i (they never fire on any problem): each becomes
     a copy of a working neuron, and the two share that neuron's outgoing weights. */
  function recycle(m0, i, dead, seed = 3) {
    const m = clone(m0), L = m.layers[i], r = rng(seed);
    const live = []; for (let j = 0; j < L.out; j++) if (!dead.has(j)) live.push(j);
    const N = nextOf(m, i);
    for (const j of dead) {
      const s = live[Math.floor(r() * live.length)], f = 0.2 + 0.6 * r();
      L.W.set(L.W.subarray(s * L.in, (s + 1) * L.in), j * L.in); L.b[j] = L.b[s]; L.tag[j] = 2;
      for (let o = 0; o < N.out; o++) { const w = N.W[o * N.in + s]; N.W[o * N.in + j] = w * (1 - f); N.W[o * N.in + s] = w * f; }
    }
    return m;
  }

  /* ADD INPUTS (e.g. the two sign inputs): new columns with small random weights.
     They are 0 on every old problem, so nothing changes until they are used. */
  function addInputs(m0, k = 2, seed = 4) {
    const m = clone(m0), L = m.layers[0], r = rng(seed), sc = 0.05 * std(L.W), nIn = L.in + k;
    const W = new Float32Array(L.out * nIn);
    for (let o = 0; o < L.out; o++) { W.set(L.W.subarray(o * L.in, (o + 1) * L.in), o * nIn); for (let c = L.in; c < nIn; c++) W[o * nIn + c] = r.normal() * sc; }
    m.layers[0] = { W, b: L.b, out: L.out, in: nIn, tag: L.tag };
    m.inDim = nIn;
    return m;
  }

  /* random problems (fixed seed), with a few famous ones first */
  function problems(n, seed = 7) {
    const r = rng(seed), P = [[99, 1, 0], [999, 999, 0], [0, 999, 1], [99, 99, 2], [456, 789, 0]];
    while (P.length < n) { const op = Math.floor(r() * 3), M = op === 2 ? 100 : 1000; P.push([Math.floor(r() * M), Math.floor(r() * M), op]); }
    return P;
  }

  /* GROW BY ONE DIGIT (D -> D+1, signed models): old digit columns shift right; the
     new leading digit of a and b gets random weights whose "0" column is cancelled by
     the bias; a new leading output digit is calibrated to say 0 on old problems. */
  function growDigit(m0, calib, seed = 8, margin = 6) {
    const m = clone(m0), r = rng(seed), D = m.fmt.D, D2 = D + 1, L = m.layers[0], H = L.out;
    const nIn = 20 * D2 + 5, W = new Float32Array(H * nIn), b = L.b.slice(), sc = 0.05 * std(L.W);
    for (let o = 0; o < H; o++) {
      const src = L.W.subarray(o * L.in, (o + 1) * L.in), dst = W.subarray(o * nIn, (o + 1) * nIn);
      for (const op of [0, 1]) {
        const o0 = op * 10 * D, n0 = op * 10 * D2;
        for (let k = 0; k < 10; k++) dst[n0 + k] = r.normal() * sc;
        b[o] -= dst[n0];                                   // the new digit is always 0 on old problems
        for (let k = 0; k < 10 * D; k++) dst[n0 + 10 + k] = src[o0 + k];
      }
      for (let k = 0; k < 5; k++) dst[20 * D2 + k] = src[20 * D + k];
    }
    m.layers[0] = { W, b, out: H, in: nIn, tag: L.tag };
    const R = m.readout, rs = 0.05 * std(R.W), W2 = new Float32Array((R.out + 10) * R.in), b2 = new Float32Array(R.out + 10);
    W2.set(R.W.subarray(0, 2 * R.in)); b2.set(R.b.subarray(0, 2));
    for (let k = 2 * R.in; k < 12 * R.in; k++) W2[k] = r.normal() * rs;
    W2.set(R.W.subarray(2 * R.in), 12 * R.in); b2.set(R.b.subarray(2), 12);
    m.readout = { W: W2, b: b2, out: R.out + 10, in: R.in };
    m.inDim = nIn; m.fmt = { D: D2, nOut: Math.max(D2 + 1, 4), signed: true };
    let worst = -1e9;
    for (const [a, bb, op] of calib) { const l = forward(m, a, bb, op).logits; for (let c = 1; c < 10; c++) worst = Math.max(worst, l[2 + c] - l[2]); }
    m.readout.b[2] += worst + margin;
    return m;
  }

  /* LONG MULTIPLICATION with every product and sum done by the network `m` (signed, 3 digits).
     Returns the steps so the page can play them back. a, b: decimal strings. */
  function longMultiply(m, aStr, bStr) {
    const neg = s => s.trim().startsWith("-"), mag = s => s.trim().replace(/^[+-]/, "").replace(/^0+(?=\d)/, "");
    let A = mag(aStr), B = mag(bStr);
    if (!/^\d+$/.test(A) || !/^\d+$/.test(B)) throw new Error("please type whole numbers");
    if (Math.min(A.length, B.length) > 11) throw new Error("the shorter number may have at most 11 digits");
    const net = (x, y, op) => { const v = decode(forward(m, x, y, op).logits); return v; };
    const da = [...A].reverse().map(Number), db = [...B].reverse().map(Number);
    const steps = [], out = [];
    let carry = 0, lastDigits = [];
    for (let k = 0; k < da.length + db.length - 1; k++) {
      let s = carry; const col = { k, carryIn: carry, calls: [] };
      for (let i = Math.max(0, k - db.length + 1); i < Math.min(da.length, k + 1); i++) {
        const p = net(da[i], db[k - i], 2).value;
        col.calls.push({ x: da[i], y: db[k - i], op: "×", r: p, i, j: k - i });
        if (s > 999) throw new Error("a column sum went above 999");
        const v = net(s, p, 0);
        col.calls.push({ x: s, y: p, op: "+", r: v.value });
        s = v.value; lastDigits = v.digits;
      }
      out.push(lastDigits[3]);
      carry = lastDigits[0] * 100 + lastDigits[1] * 10 + lastDigits[2];
      col.digit = lastDigits[3]; col.carryOut = carry; col.sum = s;
      steps.push(col);
    }
    for (const d of String(carry).split("").reverse()) if (carry) out.push(+d);
    const sign = net(neg(aStr) ? -1 : 1, neg(bStr) ? -1 : 1, 2).value;
    let res = out.reverse().join("").replace(/^0+(?=\d)/, "");
    if (sign < 0 && res !== "0") res = "-" + res;
    const calls = steps.reduce((s, c) => s + c.calls.length, 0) + 1;
    return { a: (neg(aStr) ? "-" : "") + A, b: (neg(bStr) ? "-" : "") + B, steps, result: res, sign, calls };
  }

  /* A TINY TRAINABLE network for numbers 0..99 (two hidden layers, Adam),
     to watch memorising versus understanding happen live. */
  function TinyNet(h, seed = 1) {
    const r = rng(seed), nIn = 43, nOut = 42;
    const mk = (o, i, s) => { const W = new Float32Array(o * i); for (let k = 0; k < W.length; k++) W[k] = r.normal() * s; return W; };
    const P = { W1: mk(h, nIn, 0.6), b1: new Float32Array(h), W2: mk(h, h, Math.sqrt(2 / h)), b2: new Float32Array(h), W3: mk(nOut, h, Math.sqrt(1 / h)), b3: new Float32Array(nOut) };
    const G = {}, Mo = {}, Ve = {}; for (const k in P) { G[k] = new Float32Array(P[k].length); Mo[k] = new Float32Array(P[k].length); Ve[k] = new Float32Array(P[k].length); }
    let t = 0;
    const idxOf = (a, b, op) => [Math.floor(a / 10), 10 + a % 10, 20 + Math.floor(b / 10), 30 + b % 10, 40 + op];
    const target = (a, b, op) => { const v = compute(a, b, op), m = Math.abs(v); return [v < 0 ? 1 : 0, Math.floor(m / 1000) % 10, Math.floor(m / 100) % 10, Math.floor(m / 10) % 10, m % 10]; };
    function fwd(idx) {
      const z1 = new Float32Array(h), z2 = new Float32Array(h), lo = new Float32Array(nOut);
      for (let o = 0; o < h; o++) { let s = P.b1[o]; for (const i of idx) s += P.W1[o * nIn + i]; z1[o] = s > 0 ? s : 0; }
      for (let o = 0; o < h; o++) { let s = P.b2[o]; const row = o * h; for (let k = 0; k < h; k++) if (z1[k]) s += P.W2[row + k] * z1[k]; z2[o] = s > 0 ? s : 0; }
      for (let o = 0; o < nOut; o++) { let s = P.b3[o]; const row = o * h; for (let k = 0; k < h; k++) if (z2[k]) s += P.W3[row + k] * z2[k]; lo[o] = s; }
      return { z1, z2, lo };
    }
    function predictOK(a, b, op) {
      const { lo } = fwd(idxOf(a, b, op)), t = target(a, b, op);
      if ((lo[1] > lo[0] ? 1 : 0) !== t[0]) return false;
      for (let p = 0; p < 4; p++) { let best = 0; for (let d = 1; d < 10; d++) if (lo[2 + p * 10 + d] > lo[2 + p * 10 + best]) best = d; if (best !== t[p + 1]) return false; }
      return true;
    }
    function step(batch, lr, wd = 1e-4) {
      for (const k in G) G[k].fill(0);
      let loss = 0;
      for (const [a, b, op] of batch) {
        const idx = idxOf(a, b, op), { z1, z2, lo } = fwd(idx), t = target(a, b, op), d3 = new Float32Array(nOut);
        const groups = [[0, 2, t[0]], [2, 10, t[1]], [12, 10, t[2]], [22, 10, t[3]], [32, 10, t[4]]];
        for (const [s0, n, y] of groups) {
          let mx = -1e9; for (let k = 0; k < n; k++) mx = Math.max(mx, lo[s0 + k]);
          let sum = 0; for (let k = 0; k < n; k++) sum += Math.exp(lo[s0 + k] - mx);
          for (let k = 0; k < n; k++) d3[s0 + k] = Math.exp(lo[s0 + k] - mx) / sum - (k === y ? 1 : 0);
          loss += -(lo[s0 + y] - mx - Math.log(sum));
        }
        const d2 = new Float32Array(h), d1 = new Float32Array(h);
        for (let o = 0; o < nOut; o++) { const g = d3[o]; if (!g) continue; G.b3[o] += g; const row = o * h; for (let k = 0; k < h; k++) if (z2[k]) { G.W3[row + k] += g * z2[k]; d2[k] += g * P.W3[row + k]; } }
        for (let o = 0; o < h; o++) { if (!z2[o]) continue; const g = d2[o]; G.b2[o] += g; const row = o * h; for (let k = 0; k < h; k++) if (z1[k]) { G.W2[row + k] += g * z1[k]; d1[k] += g * P.W2[row + k]; } }
        for (let o = 0; o < h; o++) { if (!z1[o]) continue; const g = d1[o]; G.b1[o] += g; for (const i of idx) G.W1[o * nIn + i] += g; }
      }
      t++; const n = batch.length, b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
      for (const k in P) {
        const p = P[k], g = G[k], m = Mo[k], v = Ve[k];
        for (let i = 0; i < p.length; i++) { const gi = g[i] / n; m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi; p[i] -= lr * (m[i] / c1 / (Math.sqrt(v[i] / c2) + 1e-8) + wd * p[i]); }
      }
      return loss / n;
    }
    return { step, predictOK, h };
  }

  return { OPS, load, growDigit, longMultiply, TinyNet, clone, params, zeros, widths, active, compute, forward, decode, widen, deepen, recycle, addInputs, problems, rng };
})();
