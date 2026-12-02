// Tests that a URL-hash value reaches a plate's onInput after mount.
//
// registerControl() sets the control's DOM value silently (so a plate's onInput
// does not run before it has mounted); applyLinkedValues() then fires each such
// control's onInput once. This is what makes "Copy link to this setup" restore
// the plate's state, not just the control's displayed value.
//
// Drives the real site/assets/js/ui.js against a minimal DOM stub.

import { test } from 'node:test';
import assert from 'node:assert/strict';

// A fake element that supports what ui.slider/number/select/toggle touch.
function fakeEl(tag = 'div') {
  const e = {
    tagName: tag,
    children: [],
    className: '',
    textContent: '',
    value: '',
    checked: false,
    min: '', max: '', step: '', type: '',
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

globalThis.document = {
  documentElement: { setAttribute() {} },
  createElement: (t) => fakeEl(t),
  createTextNode: (s) => ({ textContent: s }),
  addEventListener() {},
};
globalThis.location = { hash: '' };
globalThis.history = { replaceState() {} };
globalThis.localStorage = { getItem: () => null, setItem() {} };

const ui = await import('../assets/js/ui.js');

const parent = () => fakeEl('div');

test('a slider value from the hash reaches onInput after applyLinkedValues', async () => {
  globalThis.location.hash = '#tau=25';
  const seen = [];
  ui.slider(parent(), { key: 'tau', label: 'tau', unit: 'ms', min: 1, max: 100, step: 1, value: 10, onInput: (v) => seen.push(v) });
  assert.equal(seen.length, 0, 'onInput must not fire before applyLinkedValues');
  ui.applyLinkedValues();
  assert.deepEqual(seen, [25], 'onInput fired once with the hash value');
});

test('a select value from the hash reaches onInput (the enc-poisson case)', async () => {
  globalThis.location.hash = '#encoder=i2l';
  const seen = [];
  ui.select(parent(), {
    key: 'encoder', label: 'encoder', value: 'simple',
    options: [{ value: 'simple', label: 'SimplePoisson' }, { value: 'i2l', label: 'Intensity2Latency' }],
    onInput: (v) => seen.push(v),
  });
  assert.equal(seen.length, 0, 'onInput must not fire before applyLinkedValues');
  ui.applyLinkedValues();
  assert.deepEqual(seen, ['i2l'], 'onInput fired once with the hash value');
});

test('a number value from the hash reaches onInput', async () => {
  globalThis.location.hash = '#seed=7';
  const seen = [];
  ui.number(parent(), { key: 'seed', label: 'seed', unit: '', value: 42, onInput: (v) => seen.push(v) });
  ui.applyLinkedValues();
  assert.deepEqual(seen, [7]);
});

test('a toggle value from the hash reaches onInput', async () => {
  globalThis.location.hash = '#loop=1';
  const seen = [];
  ui.toggle(parent(), { key: 'loop', label: 'loop', value: false, onInput: (v) => seen.push(v) });
  ui.applyLinkedValues();
  assert.deepEqual(seen, [true]);
});

test('applyLinkedValues fires each linked control once, and only linked ones', async () => {
  globalThis.location.hash = '#a=3&b=9';
  const seenA = [], seenB = [], seenC = [];
  ui.slider(parent(), { key: 'a', label: 'a', unit: '', min: 0, max: 10, step: 1, value: 1, onInput: (v) => seenA.push(v) });
  ui.slider(parent(), { key: 'b', label: 'b', unit: '', min: 0, max: 10, step: 1, value: 2, onInput: (v) => seenB.push(v) });
  ui.slider(parent(), { key: 'c', label: 'c', unit: '', min: 0, max: 10, step: 1, value: 3, onInput: (v) => seenC.push(v) });
  ui.applyLinkedValues();
  assert.deepEqual(seenA, [3]);
  assert.deepEqual(seenB, [9]);
  assert.deepEqual(seenC, [], 'a control with no hash value is not fired');
  // a second call fires nothing (the linked set is consumed)
  ui.applyLinkedValues();
  assert.deepEqual(seenA, [3]);
  assert.deepEqual(seenB, [9]);
});

test('an out-of-range hash value is ignored (no onInput)', async () => {
  globalThis.location.hash = '#tau=999'; // above max 100
  const seen = [];
  ui.slider(parent(), { key: 'tau', label: 'tau', unit: 'ms', min: 1, max: 100, step: 1, value: 10, onInput: (v) => seen.push(v) });
  ui.applyLinkedValues();
  assert.deepEqual(seen, [], 'invalid hash value must not reach onInput');
});

test('a control with no onInput is not fired (nothing to call)', async () => {
  globalThis.location.hash = '#x=5';
  assert.doesNotThrow(() => {
    ui.slider(parent(), { key: 'x', label: 'x', unit: '', min: 0, max: 10, step: 1, value: 1 });
    ui.applyLinkedValues();
  });
});
