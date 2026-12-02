import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import {
  HH_DEFAULTS,
  hhRates,
  hhSteadyGates,
  hhStep,
  hhSimulate,
  hhCurrents,
  heroLabels,
  flapAngle,
  particleRate,
  membranePolarity,
  hhNarration,
} from '../assets/js/models/hh.js';

const golden = JSON.parse(readFileSync(new URL('golden/hh.json', import.meta.url), 'utf8'));
const S = golden.scenarios;
const P = golden.params;
const DT = golden.dt;

const V_TOL = 1e-6;   // mV
const GATE_TOL = 1e-9;

function close(a, b, tol, msg = '') {
  assert.ok(Math.abs(a - b) <= tol, `expected ${a} to be within ${tol} of ${b} ${msg}`);
}
function traceClose(got, want, tol, msg = '') {
  assert.equal(got.length, want.length, `trace length mismatch ${msg}`);
  for (let i = 0; i < want.length; i++) close(got[i], want[i], tol, msg);
}

// --- Golden: JS mirror vs the real CoNeX HH ---

test('rest (I=0) matches golden v and gates', () => {
  const r = hhSimulate(P, 0.0, S.rest.steps, DT);
  traceClose(r.v, S.rest.v, V_TOL, 'rest v');
  traceClose(r.m, S.rest.m, GATE_TOL, 'rest m');
  traceClose(r.h, S.rest.h, GATE_TOL, 'rest h');
  traceClose(r.n, S.rest.n, GATE_TOL, 'rest n');
  assert.deepEqual(r.spikes, S.rest.spikes);
});

test('2 ms pulse matches golden v, gates, currents and spike steps', () => {
  const { pulse_amplitude: A, pulse_steps: ps } = S.pulse;
  const r = hhSimulate(P, (i) => (i >= 2000 && i < 2000 + ps ? A : 0.0), S.pulse.steps, DT);
  traceClose(r.v, S.pulse.v, V_TOL, 'pulse v');
  traceClose(r.m, S.pulse.m, GATE_TOL, 'pulse m');
  traceClose(r.n, S.pulse.n, GATE_TOL, 'pulse n');
  traceClose(r.i_Na, S.pulse.i_Na, V_TOL, 'pulse i_Na');
  traceClose(r.i_K, S.pulse.i_K, V_TOL, 'pulse i_K');
  assert.deepEqual(r.spikes, S.pulse.spikes);
});

test('constant 10 uA/cm2 for 50 ms matches golden (repetitive firing)', () => {
  const r = hhSimulate(P, 10.0, S.const_10.steps, DT);
  traceClose(r.v, S.const_10.v, V_TOL, 'const_10 v');
  traceClose(r.m, S.const_10.m, GATE_TOL, 'const_10 m');
  assert.deepEqual(r.spikes, S.const_10.spikes);
  assert.equal(r.spikes.filter(Boolean).length, S.const_10.spikes.filter(Boolean).length);
});

test('constant 5 uA/cm2 for 200 ms matches golden (onset only)', () => {
  const r = hhSimulate(P, 5.0, S.const_5.steps, DT);
  traceClose(r.v, S.const_5.v, V_TOL, 'const_5 v');
  assert.deepEqual(r.spikes, S.const_5.spikes);
  assert.equal(r.spikes.filter(Boolean).length, S.const_5.spikes.filter(Boolean).length);
});

// --- Gate rates and steady states (hand-computed) ---

test('hhRates at -65 mV matches hand-computed HH (1952) rates', () => {
  const r = hhRates(-65);
  // u = (-65+40)/10 = -2.5; alpha_m = -u/expm1(-u) = 2.5/expm1(2.5)
  close(r.alpha_m, 2.5 / Math.expm1(2.5), 1e-12, 'alpha_m');
  close(r.beta_m, 4 * Math.exp(0), 1e-12, 'beta_m at -65 = 4');
  close(r.alpha_h, 0.07 * Math.exp(0), 1e-12, 'alpha_h at -65 = 0.07');
  close(r.beta_h, 1 / (1 + Math.exp(3)), 1e-12, 'beta_h');
  close(r.alpha_n, 0.1 * (1 / Math.expm1(1)), 1e-12, 'alpha_n'); // q = -1
  close(r.beta_n, 0.125 * Math.exp(0), 1e-12, 'beta_n at -65 = 0.125');
});

test('hhRates is finite at the singular voltages -40 and -55 mV', () => {
  for (const v of [-40, -55]) {
    const r = hhRates(v);
    for (const k of Object.keys(r)) assert.ok(Number.isFinite(r[k]), `rate ${k} finite at ${v}`);
  }
  // alpha_m(-40) = 1 (the Taylor limit); alpha_n(-55) = 0.1
  close(hhRates(-40).alpha_m, 1.0, 1e-6, 'alpha_m limit at -40');
  close(hhRates(-55).alpha_n, 0.1, 1e-6, 'alpha_n limit at -55');
});

test('hhSteadyGates at -65 mV matches hand-computed alpha/(alpha+beta)', () => {
  const g = hhSteadyGates(-65);
  const r = hhRates(-65);
  close(g.m, r.alpha_m / (r.alpha_m + r.beta_m), 1e-12, 'm_inf');
  close(g.h, r.alpha_h / (r.alpha_h + r.beta_h), 1e-12, 'h_inf');
  close(g.n, r.alpha_n / (r.alpha_n + r.beta_n), 1e-12, 'n_inf');
  // m_inf ~ 0.0529, h_inf ~ 0.5961, n_inf ~ 0.3177 (measured)
  close(g.m, 0.0529, 1e-3, 'm_inf magnitude');
  close(g.h, 0.5961, 1e-3, 'h_inf magnitude');
  close(g.n, 0.3177, 1e-3, 'n_inf magnitude');
});

test('hhStep: no reset after a spike (v keeps rising past threshold)', () => {
  // A state well above threshold with strong inward Na current: v must keep
  // increasing (no reset to a low value), unlike LIF.
  const p = { ...P, threshold: 0 };
  const state = { v: 5, m: 0.5, h: 0.5, n: 0.3 };
  const r = hhStep(state, p, 0, DT);
  assert.ok(r.v > state.v, `v should rise without reset, got ${r.v} from ${state.v}`);
});

// --- Pure mapping functions (AMENDMENT 5) ---

test('flapAngle: gate variable -> opening angle (hand-computed)', () => {
  assert.equal(flapAngle(0), 0);
  assert.equal(flapAngle(1), 90);
  assert.equal(flapAngle(0.5), 45);
  assert.equal(flapAngle(0.2), 18);
});

test('hhCurrents: readout values satisfy I_K = g_K n^4 (v - E_K) and I_Na = g_Na m^3 h (v - E_Na)', () => {
  // The hero shows gate labels and the current readout from the SAME sample;
  // this checks that relationship holds for the displayed numbers.
  const p = { ...P };
  const s = { v: -64, m: 0.3, h: 0.6, n: 0.73 };
  const c = hhCurrents(s, p);
  close(c.i_K, p.g_K * s.n ** 4 * (s.v - p.E_K), 1e-9, 'I_K = g_K n^4 (v - E_K)');
  close(c.i_Na, p.g_Na * s.m ** 3 * s.h * (s.v - p.E_Na), 1e-9, 'I_Na = g_Na m^3 h (v - E_Na)');
  close(c.i_L, p.g_L * (s.v - p.E_L), 1e-9, 'I_L = g_L (v - E_L)');
});

test('heroLabels: every printed number (m, h, n, I_Na, I_K) is consistent for one sample', () => {
  // The hero prints the m/h/n labels and the I_Na/I_K readout from heroLabels;
  // this checks the printed gate values equal the sample AND that the printed
  // currents satisfy the HH equations for those same printed gate values.
  const p = { ...P };
  const s = { v: -62.3, m: 0.68, h: 0.14, n: 0.68 };
  const lab = heroLabels(s, p);
  // printed gate labels are the sample's gates
  close(lab.m, s.m, 1e-12, 'printed m');
  close(lab.h, s.h, 1e-12, 'printed h');
  close(lab.n, s.n, 1e-12, 'printed n');
  // printed currents satisfy the HH equations for the printed gates
  close(lab.i_K, p.g_K * lab.n ** 4 * (s.v - p.E_K), 1e-9, 'I_K = g_K n^4 (v - E_K)');
  close(lab.i_Na, p.g_Na * lab.m ** 3 * lab.h * (s.v - p.E_Na), 1e-9, 'I_Na = g_Na m^3 h (v - E_Na)');
});

test('flapAngle throws on a gate outside [0,1]', () => {
  assert.throws(() => flapAngle(1.2), /gate must be in \[0,1\]/);
  assert.throws(() => flapAngle(-0.1), /gate must be in \[0,1\]/);
});

test('particleRate: proportional to |current| (hand-computed)', () => {
  assert.equal(particleRate(0, 1), 0);
  assert.equal(particleRate(10, 1), 10);
  assert.equal(particleRate(-10, 1), 10); // sign dropped
  assert.equal(particleRate(10, 2), 20);  // scale
});

test('membranePolarity: voltage -> [-1,1] (hand-computed)', () => {
  close(membranePolarity(-65), 0, 1e-12, 'neutral at rest');
  close(membranePolarity(-90), -1, 1e-12, 'fully hyperpolarized');
  close(membranePolarity(40), 1, 1e-12, 'fully depolarized');
  close(membranePolarity(-77.5), -0.5, 1e-12, 'mid hyperpolarized'); // (-77.5+65)/25
  close(membranePolarity(10), 75 / 105, 1e-12, 'mid depolarized');   // (10+65)/105
  close(membranePolarity(-100), -1, 1e-12, 'clamped below');
  close(membranePolarity(100), 1, 1e-12, 'clamped above');
});

test('hhNarration: driven by the model state (hand-computed)', () => {
  const base = { v_rest: -65, i_Na: 0, i_K: 0, h: 0.6 };
  assert.equal(hhNarration({ ...base, v: -75 }), 'afterhyperpolarization: v below rest, K+ still flowing out');
  assert.equal(hhNarration({ ...base, v: 10, i_Na: -60, h: 0.6 }), 'Na+ rushes in: strong inward current');
  assert.equal(hhNarration({ ...base, v: -60, i_K: 30 }), 'K+ gates open: repolarization');
  assert.equal(hhNarration({ ...base, v: 10, i_Na: -30, h: 0.3 }), 'h closes: Na+ inactivates');
  assert.equal(hhNarration({ ...base, v: 10, i_Na: -30, h: 0.6 }), 'Na+ gates open: depolarization accelerates');
  assert.equal(hhNarration({ ...base, v: -65 }), 'at rest');
});

// ---------------------------------------------------------------------------
// Plate drawing: the gate plot colours follow the ion, and the current plot
// leaves headroom below the top-left legend. Mounts the real plate against a
// minimal mock of the ui.js contract and inspects the recorded draw() calls.
// ---------------------------------------------------------------------------

function makeEl(tag = 'div') {
  const e = {
    tagName: tag, children: [], style: {}, attributes: {}, textContent: '',
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { e.children.push(c); return c; },
    insertBefore(c, ref) {
      const i = ref ? e.children.indexOf(ref) : -1;
      if (i < 0) e.children.push(c); else e.children.splice(i, 0, c);
      return c;
    },
    removeChild(c) { e.children = e.children.filter((x) => x !== c); return c; },
    addEventListener() {}, removeEventListener() {},
    setAttribute(k, v) { e.attributes[k] = v; },
    getAttribute(k) { return e.attributes[k]; },
    getBoundingClientRect() { return { left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300 }; },
    querySelector() { return makeEl(); }, querySelectorAll() { return []; },
  };
  return e;
}

function makeCtx() {
  const state = {};
  return new Proxy(state, {
    get(t, prop) {
      if (prop in t) return t[prop];
      if (prop === 'measureText') return (s) => ({ width: String(s).length * 6 });
      return () => {};
    },
    set(t, prop, v) { t[prop] = v; return true; },
  });
}

globalThis.document = globalThis.document || {
  createElement(tag) { return makeEl(tag); },
  createElementNS(_ns, tag) { return makeEl(tag); },
};
globalThis.window = globalThis.window || { addEventListener() {}, removeEventListener() {} };

function mulberry32(seed) {
  let s = seed >>> 0;
  return function next() {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A minimal ui mock that records every plot draw() so a test can inspect the
// series (label + colour) and the yRange the plate asked for.
function makeUi() {
  const ui = { _figures: [] };
  ui.layout = (root) => {
    const controls = makeEl('div');
    const figures = makeEl('div');
    const notes = makeEl('div');
    root.appendChild(controls); root.appendChild(figures); root.appendChild(notes);
    return { controls, figures, notes };
  };
  ui.section = (parent, title) => { const s = makeEl('section'); s.textContent = title; parent.appendChild(s); return s; };
  const makeControl = (parent, opts) => {
    let v = opts.value;
    const c = { _listeners: [], get() { return v; }, set(x) { v = x; }, onInput(fn) { c._listeners.push(fn); } };
    parent.appendChild(makeEl('input'));
    return c;
  };
  ui.slider = (parent, opts) => makeControl(parent, opts);
  ui.button = (parent, opts) => { const b = makeEl('button'); b.textContent = opts.label; b.onclick = opts.onClick; parent.appendChild(b); return b; };
  const makeFigure = (parent, kind) => {
    const fig = { kind, draws: [] };
    ui._figures.push(fig);
    parent.appendChild(makeEl('figure'));
    return { draw(...args) { fig.draws.push(args); } };
  };
  ui.plot = (parent) => makeFigure(parent, 'plot');
  ui.raster = (parent) => makeFigure(parent, 'raster');
  ui.heatmap = (parent) => makeFigure(parent, 'heatmap');
  ui.canvas = (parent, opts) => {
    const canvas = makeEl('canvas');
    const ctx = makeCtx();
    canvas.getContext = () => ctx;
    parent.appendChild(canvas);
    const st = { canvas, ctx, width: 400, height: opts.height };
    st.onResize = () => {};
    return st;
  };
  ui.hero = (parent, opts) => { const st = ui.canvas(parent, opts); st.narration = () => {}; return st; };
  ui.narration = (parent) => { const e = makeEl('p'); parent.appendChild(e); return { set() {}, get() { return ''; } }; };
  ui.fitText = () => 0;
  ui.tryThis = (parent, text) => { const e = makeEl('div'); e.textContent = text; parent.insertBefore(e, parent.firstChild); return e; };
  ui.note = (parent, html) => { const e = makeEl('p'); e.innerHTML = html; parent.appendChild(e); return e; };
  ui.equation = (parent, html) => { const e = makeEl('div'); e.innerHTML = html; parent.appendChild(e); return e; };
  ui.code = (parent, fn) => { const e = makeEl('pre'); parent.appendChild(e); return e; };
  ui.rng = (seed) => { const next = mulberry32(seed); return { next, normal() { return (next() - 0.5) * 2; } }; };
  ui.color = () => '#000000';
  ui.onTheme = () => {};
  ui.live = (parent, opts) => {
    const { dt, step, onFrame } = opts;
    let t = 0;
    for (let i = 0; i < 3; i++) { if (step) step(); t += dt; if (onFrame) onFrame(t); }
    return { play() {}, pause() {}, playing() { return false; }, reset() {}, t: () => t };
  };
  return ui;
}

// Import the plate once (dynamic import is async; cache the promise).
let hhPlatePromise = null;
function hhPlate() {
  if (!hhPlatePromise) {
    const here = dirname(fileURLToPath(import.meta.url));
    hhPlatePromise = import(pathToFileURL(join(here, '..', 'assets', 'plates', 'neuron-hh.js')).href);
  }
  return hhPlatePromise;
}

test('HH plate: gate plot colours follow the ion (m,h = Na, n = K)', async () => {
  const mod = await hhPlate();
  const ui = makeUi();
  const root = makeEl('div');
  mod.mount(root, ui);
  const gateFig = ui._figures.find((f) => f.kind === 'plot' && f.draws.length && f.draws[0][0].some((s) => s.label === 'm'));
  assert.ok(gateFig, 'gate plot not found');
  const series = gateFig.draws[gateFig.draws.length - 1][0];
  const byLabel = Object.fromEntries(series.map((s) => [s.label, s.color]));
  // m and h are the Na+ gates -> the Na colour (c2); n is the K+ gate -> the K
  // colour (c4). This is the same mapping the current plot and hero use.
  assert.equal(byLabel.m, 'c2', 'm should be the Na colour (c2)');
  assert.equal(byLabel.h, 'c2', 'h should be the Na colour (c2)');
  assert.equal(byLabel.n, 'c4', 'n should be the K colour (c4)');
});

test('HH plate: current plot leaves headroom below the legend', async () => {
  const mod = await hhPlate();
  const ui = makeUi();
  const root = makeEl('div');
  mod.mount(root, ui);
  const curFig = ui._figures.find((f) => f.kind === 'plot' && f.draws.length && f.draws[0][0].some((s) => s.label === 'I_Na'));
  assert.ok(curFig, 'current plot not found');
  const opts = curFig.draws[curFig.draws.length - 1][1];
  const [yLo, yHi] = opts.yRange;
  // The I_K peak reaches ~825 uA/cm2 at the default I = 10 uA/cm2 (measured by
  // stepping the real model); the legend sits at the top of the plot. The range
  // must extend well past the peak so a peak at the left edge does not run
  // through the "I_Na I_K" labels.
  assert.ok(yHi > 0 && yLo < 0, 'current plot yRange should be symmetric about 0');
  assert.ok(yHi >= 1.2 * 825, `yHi ${yHi} should leave headroom above the ~825 uA/cm2 I_K peak`);
});
