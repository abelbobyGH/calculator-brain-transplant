/*
 The page: asks the server (or loads a recording), then walks through what happened, one step at a time.
 All numbers come from the recorded events described in brain.py.
*/
{
const $ = id => document.getElementById(id);
const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter(k => k != null)); return e; };
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const nice = n => String(n).replace('-', '−');
const pct = p => p >= .995 ? '99%+' : p < .01 ? '<1%' : Math.round(p * 100) + '%';
const OPS = ['+', '−', '×'], CHARS = 24 * 896;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = x => { x = clamp(x); return x * x * (3 - 2 * x); };

let EXAMPLES = [], live = false, plugged = true, scene = null, run = null, calling = null, runs = [];

// ---------------------------------------------------------------- words for the raw data
const token = s => { const t = s.replace(/\r/g, '').replace(/\n/g, '↵').trim(); return t === '' ? '(space)' : t.includes('\uFFFD') ? '(half a letter)' : [...t].length > 13 ? [...t].slice(0, 12).join('') + '…' : t; };
const sumText = t => `${nice(t.problem[0])} ${OPS[t.problem[2]]} ${nice(t.problem[1])}`;
const spoken = t => { const out = []; let on = false; for (const [s, , d] of t.pieces) { if (d >= 0) { if (on) out[out.length - 1] += d; else out.push(String(d)); } on = d >= 0; } return out; };
const truth = r => r.ex?.answer ?? r.trace.truth;

// ---------------------------------------------------------------- the pieces of evidence next to each step
const proof = {
  pieces: t => el('div', 'pieces', ...t.pieces.map(p => el('span', '', p[0]))),
  digits(t) {
    const strip = el('div', 'strip'), x = d => 2 + 96 * clamp(Math.log(d / .02) / Math.log(100 / .02));
    for (const [s, d, n] of t.pieces) { const i = el('i', n >= 0 ? 'n' : ''); i.style.left = x(Math.max(d, .02)) + '%'; i.title = s; strip.append(i); }
    const cut = el('b'); cut.style.left = x(t.limit) + '%';
    const a = el('small', '', 'exactly like a digit'), b = el('small', '', 'nothing like a digit'); b.style.cssText = 'right:0;text-align:right';
    strip.append(cut, a, b);
    return el('div', '', el('div', 'pieces', ...t.pieces.map(p => el('span', p[2] >= 0 ? 'num' : '', p[0]))), strip);
  },
  looked(t, k) {
    const top = Math.max(...t.pieces.map(p => p[k]), 1e-6);
    return el('div', 'pieces', ...t.pieces.map(p => { const s = el('span', '', p[0]), v = p[k] / top; s.style.background = `color-mix(in srgb,var(--mint) ${Math.round(v * 92)}%,transparent)`; if (v > .45) s.style.color = 'var(--dark)'; return s; }));
  },
  gate(t) {
    const m = el('div', 'meter'), i = el('i'), at = clamp(50 + t.gate.score / 16 * 50, 2, 98);
    i.style.left = '50%'; requestAnimationFrame(() => requestAnimationFrame(() => { i.style.left = at + '%'; }));
    const a = el('small', '', 'no'), b = el('small', '', 'yes'); a.style.left = 0; b.style.right = 0; m.append(i, a, b);
    return el('div', '', el('div', 'verdict' + (t.open ? ' warm' : ''), t.open ? 'The gate opens' : 'The gate stays shut'), m, proof.looked(t, 3));
  },
  which(t) {
    const [a, b] = spoken(t), best = t.op.indexOf(Math.max(...t.op));
    const row = (s, p, win) => { const f = el('i'); requestAnimationFrame(() => requestAnimationFrame(() => { f.style.width = p * 100 + '%'; })); return el('div', win ? 'win' : '', el('span', '', s), el('u', '', f), el('span', '', pct(p))); };
    return el('div', '', el('div', 'bars', ...[`${a} + ${b}`, `${a} − ${b}`, `${b} − ${a}`, `${a} × ${b}`].map((s, i) => row(s, t.op[i], i === best))));
  },
  calc(t) {
    const c = t.calc, digits = c.slots.map(s => s.indexOf(Math.max(...s))), first = Math.min(digits.findIndex(d => d > 0) < 0 ? digits.length - 1 : digits.findIndex(d => d > 0), digits.length - 1);
    const cells = digits.map((d, k) => el('div', k < first ? 'zero' : '', el('b', '', String(d)), el('small', '', pct(c.slots[k][d]))));
    if (c.minus > .5) cells.unshift(el('div', '', el('b', '', '−'), el('small', '', pct(c.minus))));
    return el('div', '', el('div', 'expr', sumText(t) + ' ='), el('div', 'slots', ...cells));
  },
  write(t) {
    const rows = [el('span'), el('small', '', 'without'), el('small', '', 'with')], cell = (x, hot) => el('div', 'cell' + (hot ? ' hot' : ''), el('span', '', token(x[0])), el('small', '', pct(x[1])));
    for (const f of [23, 22, 21, 20]) rows.push(el('small', 'soft', 'Floor ' + (f + 1)), cell(t.lens[0].alone[f]), cell(t.lens[0].with[f], f >= 21));
    return el('div', 'vs', ...rows);
  },
};

// ---------------------------------------------------------------- where the camera stands
const CAM = {
  all: {yaw: -.5, pitch: .30, dist: 280, x: 23, y: 0, follow: 0},
  tower: {yaw: -.62, pitch: .34, dist: 236, x: 4, y: 0, follow: .25},
  floor: {yaw: -.62, pitch: .52, dist: 150, x: 4, y: 0, follow: .86},
  gate: {yaw: -.42, pitch: .30, dist: 172, x: 9, y: 6, follow: .3},
  calc: {yaw: .34, pitch: .40, dist: 142, x: 64, y: -3, follow: 0},
  top: {yaw: -.5, pitch: .42, dist: 176, x: 14, y: 40, follow: .4},
};
const look = (cam, o = {}) => Object.assign(scene.aim, {focus: -1, calc: 0, asleep: plugged ? 0 : 1, read: [0, 0, 0], write: 0, gate: 0, flow: 0, moved: 0, tower: cam === 'calc' ? .22 : 1, small: {all: 1, calc: 1, top: .3}[cam] ?? .10}, o, {cam: CAM[cam]});
const lit = f => { for (let i = 0; i < 24; i++) scene.aim.lit[i] = f(i); };
const climb = (from, to, u) => { const at = from + (to - from) * u; lit(i => i > at + .5 ? .10 : i > at - 1.2 ? 1.1 : .55); return Math.round(clamp(at, from, to)); };
const floorTag = (f, text, warm) => ({at: () => { const y = scene.y[f]; return [[-17, y, 15], [-17, y, -15], [17, y, 15]].map(p => scene.project(p)).reduce((a, b) => b[0] < a[0] ? b : a); }, text, cls: warm ? 'c' : '', left: true});
const calcTag = (text, y = 41) => ({at: () => scene.project([Scene.CX, y, 0]), text, cls: 'c'});
const gateTag = text => ({at: () => scene.project([32, 14, 0]), text, cls: ''});
const above = (plate, i, text, dy, z, cls = '') => ({at: () => { const p = scene.cellAt(plate, i); return scene.project([p[0], p[1] + dy, z ?? p[2]]); }, text, cls: 'd ' + cls});

// ---------------------------------------------------------------- the steps
// {name, title, body, proof, fine, dur (seconds), paint(u, first), tags}
const stepPieces = (r) => ({name: 'Pieces', title: 'Your message is cut into pieces', dur: 7,
  body: `A network can't read a sentence the way you do. It gets ${r.trace.pieces.length} little pieces, one after the other. Notice that digits always come one at a time.`,
  proof: () => proof.pieces(r.trace), fine: 'The pieces are called tokens. Qwen knows about 150,000 of them.',
  paint(u) { look('all', {flow: 0}); lit(i => .16 + .5 * Math.max(0, 1 - Math.abs(i - u * 30 + 3) / 3)); }, tags: [floorTag(23, 'Qwen, the big brain'), ...(plugged ? [calcTag('The small brain')] : [])]});

function openSteps(r) {
  const t = r.trace, c = t.calc, nums = spoken(t), original = t.calculator === 'calculator';
  const far = Math.max(...t.pieces.filter(p => p[2] >= 0).map(p => p[1])), near = Math.min(...t.pieces.filter(p => p[2] < 0).map(p => p[1]), 99);
  const order = [...t.reply.length ? t.symbols : []];
  return [stepPieces(r),
    {name: 'Digits', title: 'Floor 1 spots the numbers', dur: 9, body: `Every digit leaves its own pattern of signals. Each piece is compared with those ten patterns. Close match? Then it is a digit. Here that gives ${nums[0]} and ${nums[1]}.`,
      proof: () => proof.digits(t), fine: `Distance to the closest digit pattern: at most ${far.toFixed(2)} for the real digits, at least ${near.toFixed(0)} for everything else here. The line marks the cut-off, ${t.limit}.`,
      paint(u) { look('floor', {focus: 0, read: [ease(u * 3), 0, 0]}); lit(i => i === 0 ? 1.1 : .08); }, tags: [floorTag(0, 'Floor 1')]},
    {name: 'Climb', title: 'The big brain works out what you mean', dur: 9, body: 'Each floor takes 896 signals, mixes them, and hands 896 new ones up. No single dot means "add" or "stickers". The meaning is spread over all of them.',
      proof: () => { const b = el('div', 'expr', ''), s = el('p', 'soft', ''); s.style.margin = '8px 0 0'; return el('div', '', b, s); },
      tick(u, box) { const f = Math.round(1 + 12 * u); box.querySelector('.expr').textContent = `Floor ${f + 1} of 24`; box.querySelector('p').textContent = `If it had to speak right now, it would say: ${token(t.lens[0].alone[f][0])}`; },
      fine: 'The dots show the signals at the end of your message, where the reply will form. The brighter a dot, the further it is from its usual value.',
      paint(u) { look('tower', {focus: Math.round(1 + 12 * u)}); climb(1, 13, u); }, tags: [floorTag(23, 'Qwen, the big brain')]},
    {name: 'Gate', title: 'Floor 14: is this a sum?', dur: 9, warm: true, body: 'The gate listens in and decides whether to wake the small brain. It must be sure: most messages are not sums, and those should be left alone.',
      proof: () => proof.gate(t), fine: `Score ${t.gate.score > 0 ? '+' : ''}${t.gate.score.toFixed(1)}. Above 0 the gate opens. The pieces it looked at most are lit up. It also needs exactly two numbers that the small brain can handle.`,
      paint(u) { look('gate', {focus: 13, read: [.3, ease(u * 4), 0], gate: ease(u * 2.2 - .9)}); lit(i => i === 13 ? 1.1 : i < 13 ? .3 : .08); }, tags: [floorTag(13, 'Floor 14'), gateTag('The gate')]},
    {name: 'Which sum', title: 'Floor 18: add, take away or times?', dur: 8, warm: true, body: 'By now Qwen has understood the sentence well enough to read off what should happen to the two numbers, and in which order.',
      proof: () => proof.which(t), fine: 'Order matters: "take 5 from 9" names the 5 first.',
      paint(u) { look('gate', {focus: 17, read: [.3, .3, ease(u * 4)], gate: 1, flow: ease(u * 3 - 1.6) * .5}); lit(i => i === 17 ? 1.1 : i < 17 ? .3 : .08); }, tags: [floorTag(17, 'Floor 18'), gateTag('The gate, open')]},
    {name: 'Small brain', title: 'The small brain does the sum', dur: 11, warm: true, body: `The numbers light up its input lamps. The signal runs through 1,024 cells, and only some of them fire: ${c.firing[0]} in the first layer, ${c.firing[1]} in the second. Together they vote on every digit of the answer.`,
      proof: () => proof.calc(t), fine: (original ? 'This is the first small brain we trained, the one with a single flaw. ' : '') + (t.off.length ? `Cell ${t.off[0][1]} in layer ${t.off[0][0]} is switched off. ` : '') + 'The percentage is how sure it is of each digit. The lines are the strongest real connections for this sum.',
      paint(u) { look('calc', {gate: 1, read: [.3, .3, .3], flow: 1, calc: clamp(u * 1.5) * 4}); lit(() => .10); },
      tags: [...c.input.filter(i => i < 20 * c.digits + 3).map(i => above(IN, i, i < 20 * c.digits ? String(i % 10) : OPS[i - 20 * c.digits], -4, 11)), ...c.slots.map((s, k) => above(OUT, 2 + 10 * k + 4, String(s.indexOf(Math.max(...s))), 7, 0, c.slots.slice(0, k + 1).every(q => q.indexOf(Math.max(...q)) === 0) && k < c.slots.length - 1 ? 'z' : '')), ...(c.minus > .5 ? [above(OUT, 1, '−', 7, 0)] : [])]},
    {name: 'Write', title: 'Floor 22: the answer is written in', dur: 10, warm: true, body: `Qwen was about to say "${token(t.lens[0].alone[23][0])}". The small brain's answer is written over that thought, in Qwen's own code. Two floors later Qwen is about to say "${nice(token(t.lens[0].with[23][0]))}" instead.`,
      proof: () => proof.write(t), fine: 'What Qwen would say after each floor, without and with the small brain. Coral dots are the signals that changed.',
      paint(u) { look('top', {focus: 21, gate: 1, flow: .3, calc: 4, write: ease(u * 3), moved: ease(u * 3 - .8)}); lit(i => i < 21 ? .22 : clamp(u * 5 - (i - 21) * .7, .15, 1.1)); }, tags: [floorTag(21, 'Floor 22', true), floorTag(23, 'Floor 24')]},
    {name: 'Speak', title: 'Qwen says it, one digit at a time', dur: Math.max(6, order.length * 1.0 + 3), warm: true, reveal: true, body: '',
      proof: () => el('div', '', el('div', 'say', ''), el('p', 'body', '')),
      tick(u, box, s) {
        const k = Math.min(order.length, Math.floor(u * s.dur / 1.0 + .4)); box = box.firstChild; box.firstChild.textContent = nice(order.slice(0, k).join('')) || ' ';
        const p = box.lastChild, done = k === order.length;
        if (!done) { p.textContent = ''; return; }
        const key = r.done ? 'd' : 'w'; if (p.dataset.k === key) return; p.dataset.k = key; p.replaceChildren(...ending(r));
      },
      fine: 'For every digit the whole trip up the tower is repeated, and the next digit is written in on floor 22.',
      paint(u, s) { const k = Math.min(order.length - 1, Math.floor(u * s.dur / 1.0)), v = (u * s.dur) % 1; if (this.k !== k) { this.k = k; show(r, k); }
        look('all', {gate: 1, calc: 4, write: 1, moved: 1, flow: .2}); const over = u * s.dur > order.length; lit(i => over ? .62 : .26 + .75 * Math.max(0, 1 - Math.abs(i - v * 30) / 4)); },
      enter() { this.k = -1; }, tags: [floorTag(21, 'written in here', true), calcTag('the small brain')]}];
}

function ending(r) {
  const t = r.trace, right = String(truth(r)), out = [];
  if (r.reply === right) out.push(el('b', '', 'Right. '), `${sumText(t)} = ${nice(right)}, checked with ordinary arithmetic. `);
  else if (r.ex?.answer != null) out.push(el('b', '', 'Wrong. '), `The right answer is ${nice(right)}. The arithmetic is fine, but it misread the sentence as ${sumText(t)}. `);
  else out.push(el('b', '', 'Wrong. '), `It should be ${nice(right)}. This is the small brain's one mistake, and now Qwen makes it too. `);
  if (!r.done) out.push(el('span', 'soft', 'Qwen alone is still working on its own answer…'));
  else out.push(el('span', 'soft', aloneVerdict(r)));
  return out;
}
const canCheck = r => { const g = r.trace.gate; return g.score > 0 && g.two_numbers && g.in_range; };      // a sum the small brain could have done
const aloneOK = r => r.alone.replace(/,/g, '').match(/-?\d+/g)?.includes(String(truth(r)));
function aloneVerdict(r) {
  const short = r.alone.length < 70 ? ` It said "${r.alone.replace(/\.$/, '')}".` : '';
  return aloneOK(r) ? `Without the small brain, Qwen gets this one too.${short}` : r.done.cut ? 'Without the small brain, Qwen was still writing out its working when we stopped it.' : `Without the small brain, Qwen gets it wrong.${short}`;
}

function why(t) {                                       // why the gate stayed shut
  const n = spoken(t).length, big = Math.max(...spoken(t).map(s => s.length), 0);
  if (t.gate.score <= 0) return n === 0 ? 'There is nothing to add up here.' : 'There are numbers here, but the message does not ask for the result of one sum of two numbers.';
  if (!t.gate.two_numbers) return n < 2 ? 'It sounds like a sum, but the numbers are not written as two groups of digits.' : big > 4 ? 'It is a sum, but the small brain only knows numbers up to 9999.' : `It looks like a sum, but it holds ${n} groups of digits. The small brain takes exactly two.`;
  return 'It is a sum, but the small brain only knows its times tables up to 99.';
}
const speakPlain = (r, title, body, fine, cam) => ({name: 'Speak', title, body, fine, dur: 6, reveal: true, waits: true,
  proof: () => el('div', '', el('div', 'say plain', ''), el('p', 'body', '')),
  tick(u, box) { const w = r.words.length ? r.words[clamp(this.k, 0, r.words.length - 1)].text : ''; const [say, note] = box.firstChild.children;
    if (say.textContent !== w) { say.textContent = w; say.classList.toggle('short', w.length < 32); say.scrollTop = 1e6; }
    if (!r.trace.on && canCheck(r) && this.finished() && !note.textContent) note.append(...(aloneOK(r) ? [el('b', '', 'Right. '), 'This time it managed on its own.'] : r.done.cut ? ['We stopped it here. It was still writing out its working.'] : [el('b', '', 'Wrong. '), `It should be ${nice(truth(r))}.`])); },
  enter() { this.k = 0; this.since = 0; },
  paint(u, s, dt) {
    look(cam, {}); this.since += dt; if (this.since > .11 && this.k < r.words.length - 1) { this.since = 0; this.k++; const f = r.words[this.k].frame; if (f) scene.setFrame(f, null); }
    const v = (scene.time * 1.6) % 1; lit(i => still ? .7 : .42 + .5 * Math.max(0, 1 - Math.abs(i - v * 30) / 4));
  },
  finished() { return r.done && this.k >= r.words.length - 1; }, tags: [floorTag(23, 'Qwen, the big brain'), ...(plugged ? [calcTag('the small brain, asleep')] : [])]});

function closedSteps(r) {
  const t = r.trace, nums = spoken(t);
  return [stepPieces(r),
    {name: 'Digits', title: nums.length ? `Floor 1 spots ${nums.length === 1 ? 'one number' : nums.length + ' numbers'}` : 'Floor 1 finds no digits', dur: 7,
      body: nums.length ? `Every digit leaves its own pattern of signals. Comparing each piece with those ten patterns gives ${nums.join(', ')}.` : 'Every digit leaves its own pattern of signals. None of these pieces looks like one.', proof: () => proof.digits(t),
      fine: 'Each dot is one piece of your message. The line marks the cut-off.', paint(u) { look('floor', {focus: 0, read: [ease(u * 3), 0, 0]}); lit(i => i === 0 ? 1.1 : .08); }, tags: [floorTag(0, 'Floor 1')]},
    {name: 'Climb', title: 'The big brain works out what you mean', dur: 8, body: 'Each floor takes 896 signals, mixes them, and hands 896 new ones up. The meaning is spread over all of them.', proof: () => null, fine: 'The brighter a dot, the further it is from its usual value.',
      paint(u) { look('tower', {focus: Math.round(1 + 12 * u)}); climb(1, 13, u); }, tags: [floorTag(23, 'Qwen, the big brain')]},
    {name: 'Gate', title: 'Floor 14: is this a sum?', dur: 9, body: why(t) + ' So the small brain is not woken up.', proof: () => proof.gate(t), fine: `Score ${t.gate.score > 0 ? '+' : ''}${t.gate.score.toFixed(1)}. ${t.gate.score > 0 ? 'It is a sum, but a fixed rule keeps the gate shut: two numbers, and not too big.' : 'It would have to be above 0.'} The pieces the gate looked at most are lit up.`,
      paint(u) { look('gate', {focus: 13, read: [.2, ease(u * 4) * (1 - ease(u * 2 - 1) * .8), 0]}); lit(i => i === 13 ? 1.1 : i < 13 ? .3 : .08); }, tags: [floorTag(13, 'Floor 14'), gateTag('The gate, shut')]},
    speakPlain(r, 'Qwen answers in its own words', 'Nothing was changed on the way, so this is exactly what Qwen would have said without the transplant.', 'In our test this was true for all 619 ordinary chat messages, word for word.', 'all')];
}
const offSteps = r => [stepPieces(r),
  {name: 'Climb', title: 'All 24 floors, no help', dur: 9, body: 'The small brain is unplugged. Qwen has to come up with the answer alone. It learned from text, not from a calculator, so it writes down what looks right.',
    proof: () => { const b = el('div', 'expr', ''), s = el('p', 'soft', ''); s.style.margin = '8px 0 0'; return el('div', '', b, s); },
    tick(u, box) { const f = Math.round(23 * u); box.querySelector('.expr').textContent = `Floor ${f + 1} of 24`; box.querySelector('p').textContent = `If it had to speak right now, it would say: ${token(r.trace.lens[0].alone[f][0])}`; },
    fine: 'The dots show the signals at the end of your message, where the reply will form.', paint(u) { look('tower', {focus: Math.round(23 * u)}); climb(0, 23, u); }, tags: [floorTag(23, 'Qwen, the big brain')]},
  speakPlain(r, 'Qwen answers alone', canCheck(r) ? 'Plug the small brain back in and ask again to compare.' : 'This message is not a sum for the small brain, so plugging it in would change nothing.', 'It writes one piece at a time, and each piece takes a full trip up the tower.', 'all')];

const introSteps = () => [
  {name: 'Big brain', title: 'This is Qwen, a big brain made of numbers', dur: 11, body: 'It is a language model, a program that writes by choosing one likely next word after another. Think of a tower with 24 floors. Your words go in at the bottom, the reply comes out at the top.',
    fine: 'Each dot is one of 896 real signals on that floor. The brighter, the more unusual.', paint(u) { look('tower'); lit(i => .45 + .75 * Math.max(0, 1 - Math.abs(i - (u * 2.4 % 1) * 32 + 3) / 6)); }, tags: [floorTag(0, 'Your words go in'), floorTag(23, 'The reply comes out')]},
  {name: 'Its weak spot', title: 'It is good with words, and shaky with sums', dur: 10, body: 'We asked it a sum. It learned from text, so it writes down what looks right, and here that is wrong.', proof: () => el('div', '', el('div', 'expr', '87 × 46 = 3922'), el('p', 'body', el('b', '', 'Wrong. '), 'It is 4002.')),
    fine: 'It does better when it may write out its working. You can try that yourself further on.', paint() { look('tower'); lit(i => .4 + .4 * (i / 23)); }, tags: [floorTag(23, 'Qwen, the big brain')]},
  {name: 'Small brain', title: 'This little one only knows sums', dur: 11, warm: true, body: 'It has 1,024 cells and has never seen a word. We trained it from scratch, then tested it on every sum it can be asked. It got all 799,959,603 right.',
    fine: 'It is about 1,500 times smaller than Qwen, counted in adjustable numbers.', paint(u) { look('calc', {gate: 1, flow: .6, calc: clamp(u * 2) * 4}); lit(() => .1); }, tags: [calcTag('the small brain', 43)]},
  {name: 'Transplant', leadsOn: true, title: 'We joined them, and changed neither', dur: 12, warm: true, body: 'Three cables listen in on Qwen: one finds the numbers, one decides whether it is a sum at all, one reads which sum. A fourth writes the answer back in, just before Qwen speaks.',
    fine: 'Only the connections were trained: about 22,000 numbers, next to Qwen\'s 494 million.', paint(u) { look('all', {gate: ease(u * 3 - 1), read: [1, clamp(u * 4 - .6), clamp(u * 4 - 1.2)], flow: ease(u * 4 - 1.8), calc: clamp(u * 3 - 1.2) * 4, write: ease(u * 4 - 2.8), moved: ease(u * 4 - 3)}); lit(i => [0, 13, 17, 21].includes(i) ? 1.1 : .3); },
    tags: [floorTag(0, 'finds the numbers'), floorTag(13, 'is it a sum?'), floorTag(17, 'which sum?'), floorTag(21, 'writes the answer', true)]}];

// ---------------------------------------------------------------- playing the steps
const player = {steps: [], i: 0, t: 0, on: false, flow: true, box: null};       // on: go to the next step by itself; flow: time runs
const ICON = {pause: 'M7 5h4v14H7zM13 5h4v14h-4z', play: 'M8 5v14l11-7z', again: 'M12 5V2L7 6.500 12 11V8a5 5 0 1 1-5 5H5a7 7 0 1 0 7-8z'};
function icon(k) { $('play').querySelector('path').setAttribute('d', ICON[k]); $('play').setAttribute('aria-label', {pause: 'Pause', play: 'Play', again: 'Watch again'}[k]); }
function start(steps, at = 0, on = true) {
  player.steps = steps;
  $('segs').replaceChildren(...steps.map((s, i) => { const b = el('button', s.warm ? 'c' : '', el('u', '', el('i')), el('span', '', s.name)); b.setAttribute('aria-label', s.title); b.onclick = () => go(i); return b; }));
  go(at, on);
}
function go(i, on = player.on) {
  const s = player.steps[i]; if (!s) { if (i > 0 && player.steps.at(-1).leadsOn) { run = home; begin(home, 0, on); } return; }
  Object.assign(player, {i, t: 0, on, flow: true}); scene?.resetView(); s.enter?.();
  if (run && i < player.steps.length - 1) show(run, 0);
  $('stitle').textContent = s.title; $('sbody').textContent = s.body; $('sbody').hidden = !s.body; $('sfine').textContent = s.fine || '';
  const p = s.proof?.(); $('proof').replaceChildren(...(p ? [p] : [])); player.box = p ? $('proof') : null;
  [...$('segs').children].forEach((b, k) => { b.toggleAttribute('aria-current', k === i); if (k === i) b.setAttribute('aria-current', 'step'); b.style.setProperty('--p', k < i ? 1 : 0); });
  $('prev').disabled = i === 0; $('next').disabled = i === player.steps.length - 1 && !s.leadsOn; icon(on ? 'pause' : 'play');
  $('tags').replaceChildren(...(s.tags || []).map(t => { const e = el('div', 'tag ' + t.cls, t.text); t.el = e; return e; }));
  if (s.reveal && run) reveal(run);
}
function tick(dt) {
  const s = player.steps[player.i]; if (!s) return;
  const last = player.i === player.steps.length - 1;
  if (player.flow) player.t += dt;
  let u = clamp(player.t / s.dur);
  if (s.waits && !s.finished()) { u = Math.min(u, .96); player.t = Math.min(player.t, s.dur * .96); }
  s.paint(u, s, dt); if (player.box) s.tick?.(u, player.box, s);
  $('segs').children[player.i]?.style.setProperty('--p', u);
  if (u >= 1 && player.on) { if (s.leadsOn) { run = home; begin(home); } else if (last) { player.on = false; icon('again'); } else go(player.i + 1); }
}
$('play').onclick = () => { const s = player.steps[player.i]; if (!player.on && player.i === player.steps.length - 1 && player.t >= s.dur) return go(0, true); player.on = player.flow = !player.on; icon(player.on ? 'pause' : 'play'); };
$('next').onclick = () => go(player.i + 1); $('prev').onclick = () => go(player.i - 1);
addEventListener('keydown', e => {
  if (e.target.closest('input,canvas,[role=switch]') || e.altKey || e.ctrlKey || e.metaKey) return;
  if (scrollY > innerHeight * .6) return;
  if (e.key === 'ArrowRight') go(player.i + 1); if (e.key === 'ArrowLeft') go(player.i - 1);
});
function show(r, k) {                                    // hand the signals of answer place k to the 3D view
  if (!scene || !r?.trace) return;
  scene.setFrame(r.frames.subarray(k * CHARS, (k + 1) * CHARS), r.moved && r.moved.subarray(k * 3 * 896, (k + 1) * 3 * 896)); scene.setCalc(r.trace.calc || idle);
}
let idle = null;                                         // the calculator's signals from the first example, for the tour

// ---------------------------------------------------------------- the conversation
function bubble(r) {
  r.box = el('div', 'it', el('span', 'soft', 'Follow the signal…')); $('log').append(el('div', 'you', r.text), r.box); $('log').scrollTop = 1e6;
}
function reveal(r) { r.shown = true; paintReply(r); }
function paintReply(r) {
  if (!r.shown || !r.box) return;
  const t = r.trace, again = el('button', '', 'Watch again'), kids = []; again.onclick = () => replay(r);
  if (t.open) {
    kids.push(el('div', 'reply', nice(r.reply)), el('div', 'cmp', 'said by the small brain' + (r.reply === String(truth(r)) ? '' : `, but wrong: it should be ${nice(truth(r))}`)));
    if (r.done) { const v = aloneOK(r) ? 'also right' : r.done.cut ? 'not finished yet' : 'wrong';
      kids.push(r.alone.length < 70 ? el('div', 'cmp', 'Qwen alone: ', el('b', '', r.alone), ` (${v})`) : el('details', 'cmp', el('summary', '', 'Qwen alone: ', el('b', '', v)), el('div', 'words', r.alone + (r.done.cut ? ' …' : '')))); }
  } else kids.push(el('div', 'words', (r.alone || r.words.at(-1)?.text || '') + (r.done?.cut ? ' …' : '')), el('div', 'cmp', t.on ? 'Qwen\'s own words. The gate stayed shut.' : 'Qwen alone, small brain unplugged.' + (r.done && canCheck(r) && !aloneOK(r) && !r.done.cut ? ` Wrong: it should be ${nice(truth(r))}.` : '')));
  r.box.replaceChildren(...kids, again); $('log').scrollTop = 1e6;
}
function replay(r) { run = r; begin(r); $('stage').scrollIntoView({block: 'start'}); listen(r); }
function begin(r, at = 0, on = true) { show(r, 0); start(!r.trace.on ? offSteps(r) : r.trace.open ? openSteps(r) : closedSteps(r), at, on); }

function feed(r, ev) {
  if (ev.type === 'trace') { r.trace = ev; r.frames = bytes(ev.frames); r.moved = ev.moved && bytes(ev.moved); r.reply = ev.reply; if (ev.calc) ev.calc.h = ev.calc.h.map(bytes); r.words = []; r.alone = ''; if (run === r) { if (!r.quiet) begin(r); listen(r); } }
  else if (ev.type === 'word') r.words.push({text: ev.text, frame: ev.frame && bytes(ev.frame)});
  else if (ev.type === 'done') { r.done = ev; r.alone = ev.alone; paintReply(r); }
  else if (ev.type === 'error') fail(r, ev.error);
}
function fail(r, text) { r.box.replaceChildren(el('span', '', text)); $('stitle').textContent = 'That did not work'; $('sbody').hidden = false; $('sbody').textContent = text; $('proof').replaceChildren(); $('sfine').textContent = ''; }

async function ask(ex) {                                 // ex: an example, or {text}
  calling?.abort(); calling = new AbortController();
  const r = run = {ex: ex.key ? ex : null, text: ex.text, words: [], alone: '', from: ex}; runs.push(r); bubble(r);
  if (scrollY > innerHeight * .5) $('stage').scrollIntoView({block: 'start'}); else if (innerWidth <= 1060) $('view').scrollIntoView({block: 'start', behavior: still ? 'auto' : 'smooth'});
  try {
    if (ex.key && !live) {
      const res = await fetch(`data/recorded/${ex.key}${plugged || ex.hidden ? '' : '_off'}.json`, {signal: calling.signal});
      if (!res.ok) throw new Error('The recording could not be loaded.');
      for (const ev of await res.json()) feed(r, ev);
      return;
    }
    const res = await fetch('ask', {method: 'POST', signal: calling.signal, body: JSON.stringify({text: ex.text, on: plugged, calculator: ex.calculator, off: ex.off})});
    if (!res.ok) throw new Error((await res.json()).error);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '';
    for (;;) { const {value, done} = await reader.read(); if (done) break; rest += value; const lines = rest.split('\n'); rest = lines.pop(); for (const l of lines) if (l) feed(r, JSON.parse(l)); }
  } catch (e) { if (e.name !== 'AbortError') fail(r, e.message === 'Failed to fetch' ? 'The connection to the live brain was lost. Is serve.py still running?' : e.message); else if (!r.trace) r.box.replaceChildren(el('span', 'soft', 'Stopped.')); }
}
$('form').onsubmit = e => { e.preventDefault(); const v = $('q').value.trim(); if (!v || !live) return; $('q').value = ''; ask({text: v}); };
$('plug').onclick = () => {
  plugged = !plugged; $('plug').setAttribute('aria-checked', plugged);
  $('plugname').textContent = plugged ? 'Small brain plugged in' : 'Small brain unplugged'; $('plugnote').textContent = plugged ? 'Unplug it to compare' : 'Qwen is on its own now';
  const last = run?.from; if (last && !last.hidden) ask(last);
};
$('tour').onclick = () => { if (!plugged) { plugged = true; $('plug').setAttribute('aria-checked', true); $('plugname').textContent = 'Small brain plugged in'; $('plugnote').textContent = 'Unplug it to compare'; } run = home || run; show(run, 0); start(introSteps(), 0, true); if (innerWidth <= 1060) $('view').scrollIntoView({block: 'start'}); };
let home = null;

// ---------------------------------------------------------------- listen in on every floor
function listen(r, k = 0) {
  const t = r.trace, n = t.lens.length;
  $('lensq').textContent = `Listening to: "${r.text}"`;
  $('lensk').replaceChildren(...(n < 2 ? [] : t.lens.map((_, i) => { const b = el('button', '', i < n - 1 ? nice(t.symbols[i]) : 'end'); b.setAttribute('aria-pressed', i === k); b.setAttribute('aria-label', i < n - 1 ? `Digit ${i + 1}: ${t.symbols[i]}` : 'The end of the answer'); b.onclick = () => listen(r, i); return b; })));
  const L = t.lens[k], cell = (x, hot) => { const e = el('div', 'w' + (hot ? ' hot' : ''), el('span', '', token(x[0])), el('small', '', pct(x[1]))); e.style.setProperty('--v', x[1]); return e; };
  const rows = [el('span', 'h'), el('span', 'h', 'Qwen alone'), el('span', 'h' + (L.with ? ' warm' : ''), L.with ? 'With the small brain' : 'Gate shut: the same')];
  for (let f = 23; f >= 0; f--) rows.push(el('span', 'f', String(f + 1)), cell(L.alone[f]), cell((L.with || L.alone)[f], L.with && f >= 21));
  $('floors').replaceChildren(...rows);
}

// ---------------------------------------------------------------- the broken cell
const game = {cells: null, off: null, at: [0, 0], found: new Set()};
function board(l) {
  const c = $('g' + (l + 1)), W = c.clientWidth; if (!W || !game.cells) return;
  const cols = 32, rows = 16, s = W / cols, dpr = Math.min(devicePixelRatio || 1, 2), x = c.getContext('2d');
  c.style.height = s * rows + 'px'; c.width = W * dpr; c.height = s * rows * dpr; x.scale(dpr, dpr);
  for (let i = 0; i < 512; i++) {
    const cx = (i % cols + .5) * s, cy = ((i / cols | 0) + .5) * s, v = game.cells.fire[l][i], off = game.off && game.off[0] === l && game.off[1] === i, key = l + ':' + i;
    x.beginPath(); x.arc(cx, cy, s * (v > 0 ? .17 + .24 * Math.sqrt(v) : .11), 0, 7); x.fillStyle = v > 0 ? `rgb(${255} ${150 + 85 * v | 0} ${125 + 90 * v | 0} / ${.35 + .65 * Math.sqrt(v)})` : '#6b2a1f'; x.fill();
    if (game.found.has(key)) { x.beginPath(); x.arc(cx, cy, s * .46, 0, 7); x.strokeStyle = game.cells.broken[l][i] ? '#ffb3a4' : '#ccf7e6'; x.lineWidth = 2; x.stroke(); }
    if (off) { x.beginPath(); x.arc(cx, cy, s * .48, 0, 7); x.fillStyle = '#ccf7e6'; x.fill(); x.strokeStyle = '#2b0906'; x.lineWidth = 2; x.beginPath(); x.moveTo(cx - s * .2, cy - s * .2); x.lineTo(cx + s * .2, cy + s * .2); x.moveTo(cx + s * .2, cy - s * .2); x.lineTo(cx - s * .2, cy + s * .2); x.stroke(); }
    else if (document.activeElement === c && game.at[l] === i) { x.beginPath(); x.arc(cx, cy, s * .48, 0, 7); x.strokeStyle = '#fff'; x.lineWidth = 2; x.stroke(); }
  }
}
function switchOff(l, i) {
  const C = game.cells; if (!C) return;
  if (i == null || (game.off && game.off[0] === l && game.off[1] === i)) game.off = null; else { game.off = [l, i]; game.at[l] = i; }
  const o = game.off;
  if (!o) { $('score').textContent = '99 + 1 = 0'; $('cellnote').textContent = 'All cells are on. Click a dot to switch it off.'; }
  else {
    const says = C.says[l][i], b = C.broken[l][i], many = b.toLocaleString('en'), name = `Cell ${i} in the ${l ? 'second' : 'first'} layer is off. `;
    $('score').textContent = `99 + 1 = ${says}`;
    if (says === 100) game.found.add(l + ':' + i);
    $('cellnote').textContent = name + (says === 100 ? (b ? `99 + 1 is cured, but ${many} other sum${b > 1 ? 's are' : ' is'} wrong now. Not perfect yet.` : 'Cured, and nothing else breaks. This brain now gets all 2,010,000 sums right.')
      : b ? `Still wrong, and ${many} other sum${b > 1 ? 's' : ''} broke as well.` : C.fire[l][i] ? 'Nothing changes. The others make up for it.' : 'Nothing changes. It was not firing here anyway.');
  }
  const f = [...game.found], perfect = f.filter(k => { const [a, b] = k.split(':'); return !C.broken[a][b]; }).length;
  $('found').textContent = `Found so far: ${f.length} of the 19 cells that cure it, ${perfect} of the 5 that cure it perfectly.`;
  $('sayit').disabled = !live && !!o && !(o[0] === 1 && o[1] === 121);
  board(0); board(1);
}
for (const l of [0, 1]) {
  const c = $('g' + (l + 1));
  c.onclick = e => { const r = c.getBoundingClientRect(), s = r.width / 32; switchOff(l, clamp(Math.floor((e.clientY - r.top) / s), 0, 15) * 32 + clamp(Math.floor((e.clientX - r.left) / s), 0, 31)); };
  c.onkeydown = e => { const d = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -32, ArrowDown: 32}[e.key]; if (d) { game.at[l] = clamp(game.at[l] + d, 0, 511); board(l); e.preventDefault(); } if (e.key === 'Enter' || e.key === ' ') { switchOff(l, game.at[l]); e.preventDefault(); } };
  c.onfocus = c.onblur = () => board(l);
}
$('n121').onclick = () => { game.off = null; switchOff(1, 121); $('cellnote').textContent = 'Cell 121 in the second layer is off. We found it by studying what each cell does: it belongs to the times table, and it butts in. Without it, all 2,010,000 sums are right.'; };
$('allon').onclick = () => switchOff();
$('sayit').onclick = () => {
  const o = game.off;
  if (!plugged) $('plug').click();
  if (!o) ask(EXAMPLES.find(e => e.key === 'ninety')); else if (o[0] === 1 && o[1] === 121) ask(EXAMPLES.find(e => e.key === 'ninety_fixed'));
  else ask({text: 'What is 99 + 1?', calculator: 'calculator', off: [[o[0] + 1, o[1]]], hidden: true});
};

// ---------------------------------------------------------------- the test results (results/compare.json, exam 5)
const RACE = [['Qwen with the small brain', 99.6, 'Every one of 619 ordinary chat replies stayed word for word the same.', true], ['Qwen, retrained on sums for 40 minutes', 88.0, 'Learns sums too, but slips on digits. 421 of the 619 chat replies changed.'],
  ['Qwen alone, short answer', 40.6, 'The big brain as it is.'], ['Qwen with an untrained small brain', 0, 'Same cables, random cells: proof that the skill sits in the small brain, not in the wiring.']];
$('race').append(...RACE.map(([n, v, s, us]) => { const f = el('i'); f.style.width = v + '%'; return el('div', 'r' + (us ? ' us' : ''), el('b', '', n), el('span', 'n', v + '%'), el('div', 't', f), el('span', 'fine', s)); }));

// ---------------------------------------------------------------- live or recorded?
function status(text, on) { $('status').textContent = text; $('status').classList.toggle('live', !!on); }
async function watch() {
  $('send').disabled = $('q').disabled = true;
  for (;;) {
    let s; try { const r = await fetch('status'); if (!r.ok) throw 0; s = await r.json(); } catch { break; }
    if (s.error) { status('The live brain could not start: ' + s.error + '. The examples still work.'); return; }
    if (s.ready) { live = true; $('send').disabled = $('q').disabled = false; status('Live: Qwen is running on this computer. Type anything.', true); if (game.cells) switchOff(game.off?.[0], game.off?.[1]); return; }
    status(`${s.stage}, ${Math.round(s.since)} s. The examples already work.`);
    await new Promise(k => setTimeout(k, 700));
  }
  $('form').hidden = true; $('form').style.display = 'none';
  status('Recorded: the examples replay real runs. Typing your own needs the live version.');
}

// ---------------------------------------------------------------- go
async function main() {
  try { scene = new Scene($('gl')); } catch (e) { $('view').append(el('p', 'soft', 'The 3D view needs WebGL, which this browser does not offer. The steps still work.')); scene = {aim: {lit: [], cam: {}}, time: 0, y: [], setFrame() {}, setCalc() {}, resetView() {}, project: () => [0, 0, 1], cellAt: () => [0, 0, 0], draw(dt) { this.time += dt; }}; }
  EXAMPLES = await (await fetch('data/examples.json')).json();
  $('chips').append(...EXAMPLES.filter(e => !e.hidden).map(e => { const b = el('button', '', e.label); b.title = e.text; b.onclick = () => ask(e); return b; }));
  watch();
  // open on a finished answer, with the first page of the tour
  const first = EXAMPLES[0], r = home = run = {ex: first, text: first.text, words: [], alone: '', from: first, quiet: true}; runs.push(r); bubble(r);
  for (const ev of await (await fetch(`data/recorded/${first.key}.json`)).json()) feed(r, ev);
  r.quiet = false; idle = r.trace.calc; reveal(r); show(r, 0); start(introSteps(), 0, !still);
  fetch('data/cells.json').then(x => x.json()).then(c => { game.cells = c; for (const l of [0, 1]) $('cap' + (l + 1)).textContent = `${c.fire[l].filter(v => v > 0).length} of 512 fire`; switchOff(); });
}
let seen = true, before = performance.now();
const eye = new IntersectionObserver(e => { seen = e[0].isIntersecting; }); eye.observe($('view'));
const size = new ResizeObserver(() => { board(0); board(1); }); size.observe($('g1'));
function frame(now) {
  const dt = Math.min(.05, (now - before) / 1000); before = now;
  if (seen && scene && player.steps.length) {
    tick(dt);
    const c = $('gl').getBoundingClientRect(), v = $('view').getBoundingClientRect(), pad = 12;
    scene.free = {x: v.left - c.left + pad, y: v.top - c.top + pad, w: v.width - 2 * pad, h: v.height - 2 * pad};
    scene.draw(dt);
    for (const t of player.steps[player.i].tags || []) {
      const [x, y] = t.at(), e = t.el, w = e.offsetWidth, h = e.offsetHeight, f = scene.free;
      const X = clamp(t.left ? x - w - 6 : x - w / 2, f.x, f.x + f.w - w), Y = clamp(y - h / 2, f.y, f.y + f.h - h);
      e.style.transform = `translate(${X.toFixed(1)}px,${Y.toFixed(1)}px)`;
    }
  }
  requestAnimationFrame(frame);
}
main().catch(e => { $('stitle').textContent = 'The page could not start'; $('sbody').textContent = e.message; console.error(e); });
requestAnimationFrame(frame);
}
