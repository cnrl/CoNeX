// Tests for the per-draw shape of ui.heatmap (review item 2, syn-connections):
// the connection pattern has a different shape per type (dense 16x3, conv2d 3x3,
// one2one 16x16), so the heatmap must use the rows/cols passed at draw time, not
// a fixed 16x16. Drives the real ui.heatmap against a recording canvas context
// and counts the cell fillRects (one per row*col).

import { test } from 'node:test';
import assert from 'node:assert/strict';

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

// A stable array the recording context pushes into; cleared with .length = 0
// (reassigning would detach the context, which captured the array at creation).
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

// Draw a heatmap with the given shape and return the number of cell fillRects.
// With colorBar off, the only fillRects are the cells (one per row*col).
function cellCount(rows, cols, values) {
  currentFills.length = 0;
  const parent = fakeEl('div');
  const heat = ui.heatmap(parent, { rows, cols, label: 'x' });
  heat.draw(values, { min: 0, max: 1 });
  return currentFills.length;
}

test('heatmap: a draw with rows=3, cols=3 draws 9 cells (not 16x16)', () => {
  const n = cellCount(3, 3, new Array(9).fill(0.5));
  assert.equal(n, 9, `expected 9 cells for a 3x3 draw, got ${n}`);
});

test('heatmap: a draw with rows=16, cols=3 draws 48 cells (the dense pattern)', () => {
  const n = cellCount(16, 3, new Array(48).fill(0.5));
  assert.equal(n, 48, `expected 48 cells for a 16x3 draw, got ${n}`);
});

test('heatmap: the shape can change between draws on the same figure', () => {
  currentFills.length = 0;
  const parent = fakeEl('div');
  const heat = ui.heatmap(parent, { rows: 16, cols: 16, label: 'x' });
  // first draw: a 3x3 kernel (conv2d)
  heat.draw(new Array(9).fill(0.5), { min: 0, max: 1, rows: 3, cols: 3 });
  const n3 = currentFills.length;
  // second draw: a 16x3 dense matrix
  currentFills.length = 0;
  heat.draw(new Array(48).fill(0.5), { min: 0, max: 1, rows: 16, cols: 3 });
  const n16 = currentFills.length;
  assert.equal(n3, 9, `first draw should be 3x3=9 cells, got ${n3}`);
  assert.equal(n16, 48, `second draw should be 16x3=48 cells, got ${n16}`);
});

test('heatmap: a draw without rows/cols falls back to the creation shape', () => {
  const n = cellCount(4, 4, new Array(16).fill(0.5));
  assert.equal(n, 16, `expected 16 cells for the creation 4x4 shape, got ${n}`);
});
