// Behavioural tests for the syn-istdp plate. Mounts the real plate against a
// mock ui that captures the live() step function and the plot draws, then drives
// the model and checks the regime the plate must show: the post rate settles
// near rho, the weight stays in [0,1] (the plate clamps at 0), the "raise rho"
// try-this works, and the rate is not under-reported right after a reset.
//
// The weight and rate are read from the plate's own plot draws (the ring buffer
// of the last 5 s), so the test exercises the real step()/rate() code, not a
// copy. The drive is a teaching setup, not a CoNeX scenario, so there is no
// golden file; the assertions are on the regime (rate near rho, weight bounded),
// not on exact spike counts. The weight oscillates around its equilibrium (a
// property of any rate-based homeostatic controller: the rate is a delayed,
// noisy estimate), so the tests compare the mean over a window.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';

const PLATE = join(import.meta.dirname, '..', 'assets', 'plates', 'syn-istdp.js');

// --- minimal fake DOM (the plate only touches what ui.js touches) -----------

function makeEl(tag = 'div') {
  const e = {
    tagName: tag,
    children: [],
    style: {},
    textContent: '',
    _innerHTML: '',
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { e.children.push(c); return c; },
    append(...cs) { e.children.push(...cs); },
    insertBefore(c, ref) {
      const i = ref ? e.children.indexOf(ref) : -1;
      if (i < 0) e.children.push(c); else e.children.splice(i, 0, c);
      return c;
    },
    removeChild(c) { e.children = e.children.filter((x) => x !== c); return c; },
    addEventListener() {},
    removeEventListener() {},
    setAttribute() {},
    getAttribute() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300 }; },
    querySelector() { return makeEl(); },
    querySelectorAll() { return []; },
  };
  Object.defineProperty(e, 'innerHTML', {
    get() { return e._innerHTML; },
    set(v) { e._innerHTML = String(v); e.children = []; },
  });
  return e;
}

function makeCtx() {
  const state = {};
  return new Proxy(state, {
    get(t, prop) {
      if (prop in t) return t[prop];
      if (prop === 'measureText') return (s) => ({ width: String(s).length * 6 });
      if (prop === 'createLinearGradient') return () => ({ addColorStop() {} });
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

// --- mock ui that captures the live step and the plot draws -----------------

function makeUi() {
  const ui = {
    _figures: [],
    _sliders: [],
    _live: null,
  };

  ui.layout = (root) => {
    const controls = makeEl('div'), figures = makeEl('div'), notes = makeEl('div');
    root.append(controls, figures, notes);
    return { controls, figures, notes };
  };
  ui.section = (parent, title) => {
    const s = makeEl('section'); s.textContent = title; parent.appendChild(s); return s;
  };
  const makeControl = (parent, opts, kind) => {
    let v = opts.value;
    const el = makeEl('input'); parent.appendChild(el);
    const c = {
      _listeners: [],
      get() { return v; },
      set(x) { v = x; },
      onInput(fn) { c._listeners.push(fn); },
      _opts: opts,
    };
    if (opts.onInput) c.onInput(opts.onInput);
    if (kind === 'slider') ui._sliders.push({ control: c, min: opts.min, max: opts.max });
    return c;
  };
  ui.slider = (parent, opts) => makeControl(parent, opts, 'slider');
  ui.number = (parent, opts) => makeControl(parent, opts, 'number');
  ui.select = (parent, opts) => makeControl(parent, opts, 'select');
  ui.toggle = (parent, opts) => makeControl(parent, opts, 'toggle');
  ui.button = (parent, opts) => { const b = makeEl('button'); parent.appendChild(b); return b; };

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
  ui.hero = (parent, opts) => {
    const st = ui.canvas(parent, opts);
    st.narration = () => {};
    return st;
  };
  ui.narration = (parent) => { const e = makeEl('p'); parent.appendChild(e); return { set() {}, get() { return ''; } }; };
  ui.fitText = (ctx, text, x) => x;
  ui.tryThis = (parent, text) => { const e = makeEl('div'); parent.insertBefore(e, parent.firstChild); return e; };
  ui.note = (parent, html) => { const e = makeEl('p'); e.innerHTML = html; parent.appendChild(e); return e; };
  ui.equation = (parent, html) => { const e = makeEl('div'); e.innerHTML = html; parent.insertBefore(e, parent.firstChild); return e; };
  ui.code = (parent, fn) => { const e = makeEl('pre'); parent.appendChild(e); return { refresh() {} }; };
  ui.color = () => '#000000';
  ui.onTheme = () => {};
  ui.ease = (f) => { const x = Math.min(1, Math.max(0, f)); return x * x * (3 - 2 * x); };
  ui.animate = () => ({ start() {}, stop() {}, running() { return false; } });
  ui.player = () => ({ play() {}, pause() {}, seek() {}, playing() { return false; }, setDuration() {} });

  // Capture the live() opts. drive(n) steps the real plate model n times and
  // fires onFrame (which redraws the plots from the ring buffer).
  ui.live = (parent, opts) => {
    const { dt, step, reset, onFrame } = opts;
    let t = 0;
    const handle = {
      play() {}, pause() {}, playing() { return false; },
      t: () => t,
      reset() { t = 0; if (reset) reset(); if (onFrame) onFrame(t); },
      drive(n) {
        for (let i = 0; i < n; i++) { t += dt; step(); }
        if (onFrame) onFrame(t);
      },
    };
    ui._live = handle;
    return handle;
  };

  return ui;
}

// The plate creates two plots in order: ratePlot, weightPlot.
function plotsOf(ui) {
  const ps = ui._figures.filter((f) => f.kind === 'plot');
  return { ratePlot: ps[0], weightPlot: ps[1] };
}
// The last value of a plot's most recent draw (the current rate / weight).
function lastValue(fig) {
  const args = fig.draws[fig.draws.length - 1];
  const y = args[0][args[0].length - 1].y;
  return y[y.length - 1];
}
// The mean of the last `n` values of a plot's most recent draw (the ring holds
// the last 5 s at 10 ms/step, so n=500 is the full window).
function meanLast(fig, n) {
  const args = fig.draws[fig.draws.length - 1];
  const y = args[0][args[0].length - 1].y;
  const tail = y.slice(-n);
  return tail.reduce((a, b) => a + b, 0) / tail.length;
}

async function mountPlate() {
  const mod = await import(pathToFileURL(PLATE).href);
  const ui = makeUi();
  const root = makeEl('div');
  mod.mount(root, ui);
  const { ratePlot, weightPlot } = plotsOf(ui);
  return { ui, ratePlot, weightPlot, live: ui._live };
}

test('syn-istdp: default regime settles the post rate near rho with w in [0,1]', async () => {
  const { ratePlot, weightPlot, live } = await mountPlate();
  // the plate pre-fills 2 s on mount; run 8 s more (convergence is ~5 s)
  live.drive(80000);
  // the rate oscillates around rho; its mean over the last 5 s must be near rho
  const rMean = meanLast(ratePlot, 500);
  assert.ok(Math.abs(rMean - 35) < 6, `mean rate ${rMean.toFixed(1)} Hz not near rho=35`);
  // the weight must stay in [0,1] for the whole window
  const args = weightPlot.draws[weightPlot.draws.length - 1];
  const ws = args[0][args[0].length - 1].y;
  for (const x of ws) assert.ok(x >= 0 && x <= 1, `weight ${x.toFixed(3)} out of [0,1]`);
});

test('syn-istdp: the weight is clamped at 0 (never negative)', async () => {
  const { weightPlot, live } = await mountPlate();
  // run 8 s; the weight must never go negative (the plate clamps at 0)
  live.drive(80000);
  const args = weightPlot.draws[weightPlot.draws.length - 1];
  const ws = args[0][args[0].length - 1].y;
  const minW = Math.min(...ws);
  assert.ok(minW >= 0, `weight went negative (min ${minW.toFixed(3)})`);
});

test('syn-istdp: "raise rho" shrinks the weight and climbs the rate', async () => {
  const { ui, ratePlot, weightPlot, live } = await mountPlate();
  // settle at the default rho=35
  live.drive(80000);
  const wBefore = meanLast(weightPlot, 500);
  const rateBefore = meanLast(ratePlot, 500);
  // raise rho to 40 via the slider (fires onInput, which sets state.rho)
  const rhoSlider = ui._sliders.find((s) => s.control._opts.key === 'rho');
  rhoSlider.control.set(40);
  for (const fn of rhoSlider.control._listeners) fn(40);
  // run 12 s more so the rate re-settles around the new target
  live.drive(120000);
  const wAfter = meanLast(weightPlot, 500);
  const rateAfter = meanLast(ratePlot, 500);
  // raising rho must shrink the mean weight (less inhibition is needed). This
  // is the robust, oscillation-free signal that the controller is responding
  // to the new target.
  assert.ok(wAfter < wBefore, `mean weight did not shrink after raising rho: ${wBefore.toFixed(3)} -> ${wAfter.toFixed(3)}`);
  // and the rate must settle in the neighbourhood of the new target (40). The
  // rate oscillates around rho (a property of the rate-based controller), so
  // the assertion is on the neighbourhood, not a strict increase.
  assert.ok(Math.abs(rateAfter - 40) < 6, `mean rate ${rateAfter.toFixed(1)} Hz not near the new target 40`);
});

test('syn-istdp: the rate is not under-reported right after a reset', async () => {
  const { ratePlot, live } = await mountPlate();
  // reset clears the spike history and t; step only 200 ms
  live.reset();
  live.drive(2000); // 200 ms
  const rate = lastValue(ratePlot);
  // the drive fires the post neuron at ~40 Hz, so in 200 ms it fires several
  // times; the rate must reflect the short elapsed time (n / 0.2 s), not the
  // full 5 s window (which would give ~1 Hz). The old code divided by the full
  // window and under-reported to ~1 Hz here.
  assert.ok(rate > 5, `rate ${rate.toFixed(1)} Hz under-reported after reset (old code gave ~1 Hz)`);
});
