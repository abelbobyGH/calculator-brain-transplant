/*
 The 3D view: Qwen as a tower of 24 floors with 896 real signals each, and the calculator beside it.
 Plain WebGL, no library, so that it also works without internet.

 Everything mint belongs to Qwen. Everything coral belongs to the small brain, also where it shows up inside Qwen.

 The page tells the scene what to show by setting `scene.aim`:
   focus (floor to pull apart), lit[24], calc (0..4: how far the signal is inside the calculator), read/write (cables), cam
 and hands over real signals with setFrame / setCalc. The scene moves smoothly to whatever was asked.
*/
const FLOORS = 24, SIZE = 896, COLS = 32, ROWS = 28, GAP = 5;
const IN = 24, H1 = 25, H2 = 26, OUT = 27, PLATES = 28;
const MINT = [0.80, 0.97, 0.90], CORAL = [1.0, 0.36, 0.27];

class Scene {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext('webgl', {antialias: true, alpha: false, powerPreference: 'high-performance'});
    if (!gl) throw new Error('no WebGL');
    this.still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.time = 0; this.free = {x: 0, y: 0, w: 1, h: 1}; this.drag = {yaw: 0, pitch: 0, zoom: 1};
    this.D = 4; this.edges = [[], [], []]; this.calcOn = 0;
    this.aim = {focus: -1, lit: new Array(FLOORS).fill(.3), calc: 0, asleep: 0, read: [0, 0, 0], write: 0, gate: 0, flow: 0, moved: 0, cam: {yaw: -.5, pitch: .34, dist: 330, x: 22, y: 0, follow: 0}};
    this.now = {focus: 12, open: 0, lit: new Float32Array(FLOORS).fill(.1), calc: 0, asleep: 0, read: [0, 0, 0], write: 0, gate: 0, flow: 0, moved: 0, cam: {...this.aim.cam}};
    this.aim.tower = this.now.tower = 1; this.aim.small = this.now.small = 0; this.y = new Float32Array(PLATES);
    this.buildCells(); this.programs(); this.pointer();
  }

  // ---- where every cell sits ----
  buildCells() {
    const base = [];
    for (let f = 0; f < FLOORS; f++) for (let i = 0; i < SIZE; i++) base.push(i % COLS - (COLS - 1) / 2, f, Math.floor(i / COLS) - (ROWS - 1) / 2);
    for (const p of [H1, H2]) for (let i = 0; i < 512; i++) base.push(i % 32 - 15.5, p, Math.floor(i / 32) - 7.5);
    this.inAt = base.length / 3;
    for (let i = 0; i < 85; i++) base.push(...this.lamp(i, 4));
    this.outAt = base.length / 3;
    for (let i = 0; i < 52; i++) base.push(...this.outLamp(i));
    this.base = new Float32Array(base); this.n = base.length / 3;
    this.val = new Float32Array(this.n * 2); this.want = new Float32Array(this.n * 2);     // [glow, coral] now and wanted
  }
  lamp(i, D) {                                           // the calculator's input: one column of 10 lamps per digit, 3 for + - x
    const a = 10 * D, b = 20 * D;
    if (i < b) { const k = Math.floor(i / 10), right = k >= D; return [(right ? k - D : k - D + 1) * 3 + (right ? 5 : -5), IN, i % 10 * 1.5 - 6.75]; }
    if (i < b + 3) return [0, IN, (i - b) * 3 - 3];
    return [(i - b - 3) * 34 - 17, IN, 9];
  }
  outLamp(i) { return i < 2 ? [-13, OUT, i * 3 - 1.5] : [Math.floor((i - 2) / 10) * 5 - 8, OUT, (i - 2) % 10 * 1.5 - 6.75]; }

  // ---- real signals ----
  setFrame(glow, moved) {                                // glow: 24 x 896 bytes, moved: 3 x 896 bytes (floors 22..24) or null
    for (let i = 0; i < FLOORS * SIZE; i++) this.want[2 * i] = glow[i] / 255;
    for (let i = 0; i < FLOORS * SIZE; i++) { const j = i - 21 * SIZE; this.want[2 * i + 1] = moved && j >= 0 ? moved[j] / 255 : 0; }
  }
  setCalc(c) {
    const from = FLOORS * SIZE;
    this.want.fill(0, 2 * from); this.edges = [[], [], []];
    if (!c) return;
    if (c.digits !== this.D) {
      this.D = c.digits;
      for (let i = 0; i < 85; i++) this.base.set(i < 20 * c.digits + 5 ? this.lamp(i, c.digits) : [0, IN, 0], 3 * (this.inAt + i));
      const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.bBase); gl.bufferData(gl.ARRAY_BUFFER, this.base, gl.STATIC_DRAW);
    }
    c.h.forEach((h, l) => { for (let i = 0; i < 512; i++) this.want[2 * (from + 512 * l + i)] = h[i] / 255; });
    for (const i of c.input) this.want[2 * (this.inAt + i)] = 1;
    this.want[2 * (this.outAt + (c.minus > .5 ? 1 : 0))] = c.minus > .5 ? 1 : .25;
    c.slots.forEach((s, k) => s.forEach((p, d) => { this.want[2 * (this.outAt + 2 + 10 * k + d)] = p; }));
    this.edges = c.edges;
  }

  // ---- drawing ----
  programs() {
    const gl = this.gl;
    const make = (v, f) => {
      const p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, 'precision highp float;' + f]]) {
        const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o);
        if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o));
        gl.attachShader(p, o);
      }
      gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = new Proxy({}, {get: (c, k) => c[k] ?? (c[k] = gl.getUniformLocation(p, k))});
      return {p, u, a: k => gl.getAttribLocation(p, k)};
    };
    const view = `uniform vec4 uRot; uniform vec4 uCam; uniform vec4 uFit;
      vec4 see(vec3 p){ p -= uCam.xyz; float x = uRot.x*p.x + uRot.y*p.z, z = uRot.x*p.z - uRot.y*p.x;
        float y = uRot.z*p.y - uRot.w*z, w = uCam.w - uRot.w*p.y - uRot.z*z; return vec4(x*uFit.x + uFit.z*w, y*uFit.y + uFit.w*w, 0., w); }`;
    const disc = `varying vec3 vC; varying float vHot; void main(){ float r = length(gl_PointCoord - .5) * 2.;
      float core = 1. - smoothstep(.22, .42, r), halo = pow(max(0., 1. - r), 2.4) * vHot; gl_FragColor = vec4(vC * (core + halo * .75), 1.); }`;
    this.pCell = make(view + `attribute vec3 aBase; attribute vec2 aVal; uniform vec4 uPlate[${PLATES}]; uniform float uPx; uniform float uMoved; uniform float uTower; uniform float uSmall;
      varying vec3 vC; varying float vHot;
      void main(){ int k = int(aBase.y + .5); vec4 pl = uPlate[k]; gl_Position = see(vec3(aBase.x, 0., aBase.z) + pl.xyz);
        float small = step(23.5, aBase.y), g = pow(min(1., aVal.x * mix(1.3, 1., small)), mix(1.35, .7, small)), m = pow(aVal.y, 1.25) * uMoved * (1. - small);
        float lit = pl.w, e = max(g * (1. - .75 * m), m) * lit, warm = max(small, clamp(aVal.y * 2.2, 0., 1.) * uMoved);
        vec3 c = mix(vec3(${MINT}), vec3(${CORAL}), warm);
        vC = (c * (mix(.05, .10, small) + .07 * lit + e * 1.3) + vec3(.35, .30, .28) * pow(e, 3.) * mix(1. - warm, 1., small)) * mix(uTower, uSmall, small); vHot = smoothstep(.12, .6, e);
        gl_PointSize = clamp(uPx / gl_Position.w * (.66 + 2.3 * e + small * .5), 1.4, 64.); }`, disc);
    this.pGeo = make(view + `attribute vec3 aPos; attribute vec3 aCol; varying vec3 vC; void main(){ vC = aCol; gl_Position = see(aPos); }`,
      `varying vec3 vC; void main(){ gl_FragColor = vec4(vC, 1.); }`);
    this.pDot = make(view + `attribute vec3 aPos; attribute vec4 aCol; uniform float uPx; varying vec3 vC; varying float vHot;
      void main(){ vC = aCol.rgb; vHot = 1.; gl_Position = see(aPos); gl_PointSize = clamp(uPx * aCol.a / gl_Position.w, 1., 90.); }`, disc);
    this.pBack = make(`attribute vec2 aPos; varying vec2 v; void main(){ v = aPos; gl_Position = vec4(aPos, 0., 1.); }`,
      `varying vec2 v; uniform vec4 uLamp; void main(){ vec2 d = (v - uLamp.xy) * uLamp.zw; float r = length(d);
        vec3 c = mix(vec3(.043,.235,.222), vec3(.0157,.149,.141), smoothstep(0., 1.15, r));
        c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255.; gl_FragColor = vec4(c, 1.); }`);
    this.bBase = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.bBase); gl.bufferData(gl.ARRAY_BUFFER, this.base, gl.STATIC_DRAW);
    this.bVal = gl.createBuffer(); this.bDyn = gl.createBuffer(); this.bQuad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bQuad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enable(gl.BLEND);
  }

  pointer() {
    let last = null;
    const c = this.canvas;
    c.addEventListener('pointerdown', e => { last = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', e => {
      if (!last) return;
      this.drag.yaw += (e.clientX - last[0]) * .006;
      if (e.pointerType === 'mouse') this.drag.pitch = Math.max(-.5, Math.min(.9, this.drag.pitch + (e.clientY - last[1]) * .004));
      last = [e.clientX, e.clientY];
    });
    for (const k of ['pointerup', 'pointercancel']) c.addEventListener(k, () => { last = null; });
  }
  resetView() { this.drag = {yaw: 0, pitch: 0, zoom: 1}; }

  layout() {                                             // height of every floor: the one in focus gets room around it
    const n = this.now, mid = (FLOORS - 1) / 2;
    for (let f = 0; f < FLOORS; f++) { const d = f - n.focus; this.y[f] = (f - mid) * GAP + n.open * (Math.tanh(d * 1.4) * 9 - Math.tanh((mid - n.focus) * .1) * 3); }
    this.y[IN] = -38; this.y[H1] = -16; this.y[H2] = 8; this.y[OUT] = 30;
  }
  plate(k) { return k < FLOORS ? [0, this.y[k], 0] : [Scene.CX, this.y[k], 0]; }
  cellAt(k, i) {                                         // world position of a calculator cell
    const j = 3 * (k === H1 ? FLOORS * SIZE + i : k === H2 ? FLOORS * SIZE + 512 + i : k === IN ? this.inAt + i : this.outAt + i);
    return [this.base[j] + Scene.CX, this.y[k], this.base[j + 2]];
  }

  project(p) {                                           // world -> CSS pixels on the canvas (the same sums as in the shader)
    const [c, s, cp, sp] = this.rot, [tx, ty, tz, dist] = this.camv, [fx, fy, ox, oy] = this.fit;
    const X = p[0] - tx, Y = p[1] - ty, Z = p[2] - tz, x = c * X + s * Z, z = c * Z - s * X;
    const y = cp * Y - sp * z, w = dist - sp * Y - cp * z;
    return [(x * fx / w + ox + 1) / 2 * this.w, (1 - (y * fy / w + oy)) / 2 * this.h, w];
  }

  cable(a, b, bend) {                                    // a smooth curve between two points
    const m1 = [a[0] + bend, a[1], a[2]], m2 = [b[0] - bend, b[1], b[2]];
    return t => { const u = 1 - t; return [0, 1, 2].map(i => u * u * u * a[i] + 3 * u * u * t * m1[i] + 3 * u * t * t * m2[i] + t * t * t * b[i]); };
  }

  draw(dt) {
    const gl = this.gl, dpr = Math.min(devicePixelRatio || 1, 2), W = this.canvas.clientWidth, H = this.canvas.clientHeight;
    if (!W || !H) return;
    if (this.canvas.width !== Math.round(W * dpr) || this.canvas.height !== Math.round(H * dpr)) { this.canvas.width = Math.round(W * dpr); this.canvas.height = Math.round(H * dpr); }
    this.w = W; this.h = H; this.time += dt;
    // ---- glide towards what the page asked for ----
    const n = this.now, a = this.aim, k = 1 - Math.exp(-dt * 4.2), fast = 1 - Math.exp(-dt * 9);
    const to = (x, y, r = k) => x + (y - x) * r;
    n.open = to(n.open, a.focus < 0 ? 0 : 1); if (a.focus >= 0) n.focus = to(n.focus, a.focus);
    for (let f = 0; f < FLOORS; f++) n.lit[f] = to(n.lit[f], a.lit[f], fast);
    for (const q of ['calc', 'write', 'gate', 'flow', 'moved', 'asleep', 'tower', 'small']) n[q] = to(n[q], a[q]);
    n.read = n.read.map((v, i) => to(v, a.read[i]));
    for (const q in a.cam) n.cam[q] = to(n.cam[q], a.cam[q], 1 - Math.exp(-dt * 2.4));
    for (let i = 0; i < this.val.length; i++) this.val[i] += (this.want[i] - this.val[i]) * fast;
    this.layout();
    // ---- camera ----
    const yaw = n.cam.yaw + this.drag.yaw + (this.still ? 0 : Math.sin(this.time * .16) * .13), pitch = n.cam.pitch + this.drag.pitch;
    this.rot = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
    const cy = a.focus >= 0 && n.cam.follow > .01 ? to(n.cam.y, this.y[Math.round(a.focus)], n.cam.follow) : n.cam.y;
    this.camv = [n.cam.x, cy, 0, n.cam.dist * this.drag.zoom];
    const fr = this.free, S = Math.min(fr.h, fr.w * 1.12), foc = 3.9;
    this.fit = [foc * S / W, foc * S / H, (fr.x + fr.w / 2) / W * 2 - 1, 1 - (fr.y + fr.h / 2) / H * 2];
    const px = foc * S * dpr / 2;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const use = p => { gl.useProgram(p.p); if (p !== this.pBack) { gl.uniform4fv(p.u.uRot, this.rot); gl.uniform4fv(p.u.uCam, this.camv); gl.uniform4fv(p.u.uFit, this.fit); } };
    const attr = (p, name, size, stride, off) => { const l = p.a(name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, stride * 4, off * 4); };
    // ---- the light behind everything ----
    use(this.pBack); gl.blendFunc(gl.ONE, gl.ZERO); gl.bindBuffer(gl.ARRAY_BUFFER, this.bQuad); attr(this.pBack, 'aPos', 2, 0, 0);
    gl.uniform4f(this.pBack.u.uLamp, this.fit[2], this.fit[3] + .15, W / S * .62, H / S * .55); gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_COLOR);                                            // "screen": light adds up without burning out

    const wake = 1 - n.asleep * .8, tri = [], lin = [], dots = [];
    const put = (list, p, c, s) => list.push(p[0], p[1], p[2], c[0] * s, c[1] * s, c[2] * s);
    // ---- floors as thin glass ----
    for (let q = 0; q < PLATES; q++) {
      const big = q < FLOORS, P = this.plate(q), hx = q === IN || q === OUT ? 17 : 17, hz = big ? 15 : 9;
      const warm = big && q >= 21 ? n.moved : 0, c = big ? MINT.map((v, i) => v + (CORAL[i] - v) * warm) : CORAL;
      const on = big ? n.lit[q] : wake * (.35 + .65 * Math.min(1, Math.max(0, n.calc - (q - IN) + .5)));
      const C = [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]].map(([x, z]) => [P[0] + x, P[1], P[2] + z]);
      const dim = big ? n.tower : n.small, near = big ? n.open * Math.exp(-((q - n.focus) ** 2) * 1.5) : .5;
      for (const i of [0, 1, 2, 0, 2, 3]) put(tri, C[i], c, dim * on * (.018 + .045 * near));
      for (let i = 0; i < 4; i++) { const s = dim * (.05 + on * (.12 + .5 * near)); put(lin, C[i], c, s); put(lin, C[(i + 1) % 4], c, s); }
    }
    // ---- cables: three that read, one that writes ----
    const gate = [32, 6, 0], entry = [Scene.CX - 17, this.y[IN], 0], out = [Scene.CX - 17, this.y[OUT], 0];
    this.gateAt = gate;
    const reads = [0, 13, 17].map((f, i) => [this.cable([17, this.y[f], 0], gate, 9), n.read[i]]);
    const inner = this.cable(gate, entry, 7), back = this.cable([Scene.CX - 17, out[1], 0], [17, this.y[21], 0], -14);
    const trace = (fn, c, s, N = 26) => { for (let i = 0; i < N; i++) { put(lin, fn(i / N), c, s); put(lin, fn((i + 1) / N), c, s); } };
    const pulses = (fn, c, s, count, speed) => {
      if (s < .02) return;
      for (let i = 0; i < count; i++) { const t = this.still ? (i + .5) / count : (i / count + this.time * speed) % 1, p = fn(t), g = Math.sin(Math.PI * t) ** .5 * s; dots.push(p[0], p[1], p[2], c[0] * g, c[1] * g, c[2] * g, 3.1); }
    };
    for (const [fn, s] of reads) { trace(fn, MINT, (.10 + .35 * s) * wake * n.tower); pulses(fn, MINT, s * n.tower, 9, .42); }
    trace(inner, CORAL, (.10 + .5 * n.flow) * wake * Math.max(n.small, n.flow)); pulses(inner, CORAL, n.flow, 8, .5);
    trace(back, CORAL, (.10 + .6 * n.write) * wake * n.small); pulses(back, CORAL, n.write, 12, .5);
    // ---- the gate: a ring with two halves that slide apart ----
    const [c0, s0] = [this.rot[0], this.rot[1]], ring = 5, side = (x, y) => [gate[0] + x * c0, gate[1] + y, gate[2] + x * s0];
    const gc = MINT.map((v, i) => v + (CORAL[i] - v) * n.gate);
    for (let i = 0; i < 40; i++) { const t = i / 40 * Math.PI * 2, u = (i + 1) / 40 * Math.PI * 2; put(lin, side(Math.cos(t) * ring, Math.sin(t) * ring), gc, .75 * wake); put(lin, side(Math.cos(u) * ring, Math.sin(u) * ring), gc, .75 * wake); }
    for (const d of [-1, 1]) for (let r = 0; r < 5; r++) {
      const y = (r - 2) * 1.8, full = Math.sqrt(ring * ring - y * y), from = full * n.gate * .86;
      put(lin, side(d * from, y), gc, .7 * wake); put(lin, side(d * full, y), gc, .7 * wake);
    }
    // ---- the strongest real connections inside the calculator ----
    [[IN, H1], [H1, H2], [H2, OUT]].forEach(([p, q], l) => {
      const s = Math.max(0, Math.min(1, n.calc - l)) * (1 - .45 * Math.max(0, Math.min(1, n.calc - l - 1))) * wake;
      if (s > .01) for (const [i, j, v] of this.edges[l]) { const A = this.cellAt(p, i), B = this.cellAt(q, j); put(lin, A, CORAL, s * v * .20); put(lin, B, CORAL, s * v * .5); }
    });
    use(this.pGeo); gl.bindBuffer(gl.ARRAY_BUFFER, this.bDyn);
    for (const [list, mode] of [[tri, gl.TRIANGLES], [lin, gl.LINES]]) { gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.DYNAMIC_DRAW); attr(this.pGeo, 'aPos', 3, 6, 0); attr(this.pGeo, 'aCol', 3, 6, 3); gl.drawArrays(mode, 0, list.length / 6); }
    // ---- the cells ----
    const plates = new Float32Array(PLATES * 4);
    for (let q = 0; q < PLATES; q++) plates.set([...this.plate(q), q < FLOORS ? n.lit[q] : wake * Math.max(.06, Math.min(1, q === IN ? n.calc * 3 : n.calc - (q - IN) + 1))], 4 * q);
    use(this.pCell); gl.uniform4fv(gl.getUniformLocation(this.pCell.p, 'uPlate'), plates); gl.uniform1f(this.pCell.u.uPx, px); gl.uniform1f(this.pCell.u.uMoved, n.moved); gl.uniform1f(this.pCell.u.uTower, n.tower); gl.uniform1f(this.pCell.u.uSmall, n.small);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bBase); attr(this.pCell, 'aBase', 3, 3, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bVal); gl.bufferData(gl.ARRAY_BUFFER, this.val, gl.DYNAMIC_DRAW); attr(this.pCell, 'aVal', 2, 2, 0);
    gl.drawArrays(gl.POINTS, 0, this.n);
    if (dots.length) { use(this.pDot); gl.uniform1f(this.pDot.u.uPx, px); gl.bindBuffer(gl.ARRAY_BUFFER, this.bDyn); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dots), gl.DYNAMIC_DRAW); attr(this.pDot, 'aPos', 3, 7, 0); attr(this.pDot, 'aCol', 4, 7, 3); gl.drawArrays(gl.POINTS, 0, dots.length / 7); }
  }
}
Scene.CX = 64;                                           // how far to the right of the tower the calculator stands
