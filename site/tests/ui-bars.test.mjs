// Tests for the bar baseline in ui.js plot() (review item C1): a bar plot whose
// y-range crosses zero must draw each bar from y=0, not from the bottom edge of
// the plot. Drives the real ui.plot against a recording canvas context and
// checks the fillRect geometry.

import { test } from 'node:test';
import assert from 'node:assert/strict';

// --- DOM / canvas stubs ------------------------------------------------------

function fakeEl(tag = 'div') {
  const e = {
    tagName: tag,
    children: [],
    className: '',
    textContent: '',
    style: {},
    value: '',
    checked: false,
    _listeners: {},
    append(...cs) { e.children.push(...cs); },
    appendChild(c) { e.children.push(c); return c; },
    insertBefore(c) { e.children.push(c); return c; },
    addEventListener(ev, fn) { (e._listeners[ev] ||= []).push(fn); },
    setAttribute() {},
    getBoundingClientRect() { return { left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300 }; },
  };
  return e;
}

// A recording 2d context: fillRect calls are captured so the test can check the
// bar geometry.
function recordingCtx(fills) {
  return new Proxy({
    fillRect(x, y, w, h) { fills.push({ x, y, w, h }); },
    measureText(s) { return { width: String(s).length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
  }, {
    get(t, prop) {
      if (prop in t) return t[prop];
      return () => {};
    },
    set(t, prop, v) { t[prop] = v; return true; },
  });
}

// ui.plot builds its own canvas via document.createElement('canvas'); point that
// at a canvas whose getContext returns a recording context. A stable array,
// cleared with .length = 0 (reassigning would detach the context).
const currentFills = [];
globalThis.document = {
  documentElement: { setAttribute() {} },
  createElement: (t) => {
    const e = fakeEl(t);
    if (t === 'canvas') {
      e.clientWidth = 300;
      e.getContext = () => recordingCtx(currentFills);
    }
    return e;
  },
  createTextNode: (s) => ({ textContent: s }),
  addEventListener() {},
};
globalThis.window = { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} };
globalThis.location = { hash: '' };
globalThis.history = { replaceState() {} };
globalThis.localStorage = { getItem: () => null, setItem() {} };
globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };

const ui = await import('../assets/js/ui.js');

// The plot's pixel mapping (mirrors drawAxes in ui.js): M = {left:48,right:12,
// top:12,bottom:34}, width 300, height H.
function sy(value, yRange, H) {
  const y0 = H - 34, y1 = 12;
  return y0 - ((value - yRange[0]) / (yRange[1] - yRange[0])) * (y0 - y1);
}

// Draw a single bar at x=0 with the given value and return its fillRect.
function drawBar(value, yRange, H = 200) {
  currentFills.length = 0;
  const parent = fakeEl('div');
  const plot = ui.plot(parent, { height: H, xLabel: 'x', yLabel: 'y' });
  plot.draw([{ x: [0], y: [value], label: 'v', color: 'c1', style: 'bars' }], { xRange: [0, 1], yRange });
  // the only fillRect in a bar plot is the bar itself
  assert.equal(currentFills.length, 1, `expected one bar fillRect, got ${currentFills.length}`);
  return { fill: currentFills[0], sy };
}

test('C1: a negative bar in a zero-crossing range starts at y=0, not the plot bottom', () => {
  const yRange = [-5, 5];
  const value = -4;
  const { fill, sy } = drawBar(value, yRange);
  const zeroY = sy(0, yRange, 200);
  const valY = sy(value, yRange, 200);
  // the bar's top edge must be the zero line, and it must extend down to the
  // value (the buggy code put the top at the value and extended to the bottom)
  assert.ok(Math.abs(fill.y - zeroY) < 1, `bar top ${fill.y.toFixed(1)} is not the zero line ${zeroY.toFixed(1)}`);
  assert.ok(Math.abs(fill.h - Math.abs(zeroY - valY)) < 1, `bar height ${fill.h.toFixed(1)} is not |zero - value| ${Math.abs(zeroY - valY).toFixed(1)}`);
});

test('C1: a positive bar in a zero-crossing range also starts at y=0', () => {
  const yRange = [-5, 5];
  const value = 4;
  const { fill, sy } = drawBar(value, yRange);
  const zeroY = sy(0, yRange, 200);
  const valY = sy(value, yRange, 200);
  // the bar spans from the value (top) down to the zero line
  assert.ok(Math.abs(fill.y - valY) < 1, `bar top ${fill.y.toFixed(1)} is not the value ${valY.toFixed(1)}`);
  assert.ok(Math.abs(fill.h - Math.abs(zeroY - valY)) < 1, `bar height ${fill.h.toFixed(1)} is not |zero - value| ${Math.abs(zeroY - valY).toFixed(1)}`);
});

test('C1: a bar plot whose range does not cross zero still draws from the bottom', () => {
  // the clamp keeps the old behaviour when the range is all positive: the
  // baseline is the bottom edge (sy(0) would be below the plot)
  const yRange = [0, 10];
  const value = 6;
  const { fill, sy } = drawBar(value, yRange);
  const bottomY = sy(0, yRange, 200); // = y0, the bottom edge
  const valY = sy(value, yRange, 200);
  assert.ok(Math.abs(fill.y - valY) < 1, `bar top ${fill.y.toFixed(1)} is not the value ${valY.toFixed(1)}`);
  assert.ok(Math.abs(fill.h - (bottomY - valY)) < 1, `bar height ${fill.h.toFixed(1)} is not value-to-bottom ${bottomY - valY.toFixed(1)}`);
});
