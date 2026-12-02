// Tests for site/assets/js/models/stdp-pairing.js: the pure logic behind the
// STDP plate's pairing-timeline hero and its playback. The model is stepped
// with the real functions from models/plasticity.js; the golden numbers come
// from site/tests/golden/plasticity.json (produced by the real CoNeX classes).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import * as M from '../assets/js/models/plasticity.js';
import * as P from '../assets/js/models/stdp-pairing.js';

const here = dirname(fileURLToPath(import.meta.url));
const golden = JSON.parse(readFileSync(join(here, 'golden', 'plasticity.json'), 'utf8'));

const DT = 1;
const PERIOD = 200;
const WIN = P.PAIR_WINDOW_MS;
const PARAMS = { a_plus: 0.01, a_minus: 0.0105, tau_s: 10, w0: 0.5, w_min: 0, w_max: 1, bound: 'no_bound' };

// Step the plate's live protocol (one pairing every PERIOD ms, post shifted by
// `offset`) from t=0 to t=upto and return the history array.
function runHistory(offset, upto) {
  let preT = 0, postT = 0, w = PARAMS.w0;
  const hist = [];
  for (let t = 0; t <= upto; t++) {
    const { pre: preS, post: postS } = M.stdpPairingSpikes(t, { period: PERIOD, offset });
    preT = M.stepTrace(preT, preS, { tau_s: PARAMS.tau_s, dt: DT });
    postT = M.stepTrace(postT, postS, { tau_s: PARAMS.tau_s, dt: DT });
    const dw = M.stdpDw({
      weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT],
      a_plus: PARAMS.a_plus, a_minus: PARAMS.a_minus, w_min: PARAMS.w_min, w_max: PARAMS.w_max,
      positive_bound: PARAMS.bound, negative_bound: PARAMS.bound,
    })[0];
    w += dw;
    hist.push({ t, preT, postT, w, preS, postS, dw });
  }
  return hist;
}

// --- pairing timeline state -------------------------------------------------

test('pairingTimelineState: offset +10 -> dt positive, post reads the pre trace', () => {
  const hist = runHistory(10, 210);
  const st = P.pairingTimelineState(210, hist, { center: 200, offset: 10, windowMs: WIN });
  assert.equal(st.dt, 10, 'dt must be +10 ms');
  assert.ok(st.dt > 0, 'sign of dt must be positive');
  assert.equal(st.readout.kind, 'post', 'the post spike is the second spike');
  assert.equal(st.readout.t, 210, 'read-out at the post spike');
  // it must read the PRE trace (the other neuron), not the post trace
  assert.ok(Math.abs(st.readout.trace - hist[210].preT) < 1e-12, 'post spike reads pre_trace');
  assert.ok(Math.abs(st.readout.trace - hist[210].postT) > 0.1, 'must not read its own trace');
});

test('pairingTimelineState: offset -10 -> dt negative, pre reads the post trace', () => {
  const hist = runHistory(-10, 200);
  const st = P.pairingTimelineState(200, hist, { center: 200, offset: -10, windowMs: WIN });
  assert.equal(st.dt, -10, 'dt must be -10 ms');
  assert.ok(st.dt < 0, 'sign of dt must be negative');
  assert.equal(st.readout.kind, 'pre', 'the pre spike is the second spike');
  assert.equal(st.readout.t, 200, 'read-out at the pre spike');
  assert.ok(Math.abs(st.readout.trace - hist[200].postT) < 1e-12, 'pre spike reads post_trace');
  assert.ok(Math.abs(st.readout.trace - hist[200].preT) > 0.1, 'must not read its own trace');
});

// --- the label's Δw equals the model's actual weight change -----------------

test('the read-out Δw equals the model weight change for that step (1e-9)', () => {
  for (const offset of [10, -10]) {
    const hist = runHistory(offset, 210);
    const st = P.pairingTimelineState(210, hist, { center: 200, offset, windowMs: WIN });
    const r = hist[st.readout.t];
    // the weight actually changed by r.dw at that step
    const actual = hist[st.readout.t].w - hist[st.readout.t - 1].w;
    assert.ok(Math.abs(st.readout.dw - actual) < 1e-9, `Δw label != model change at offset ${offset}`);
    assert.ok(Math.abs(st.readout.dw - r.dw) < 1e-9, `Δw label != recorded dw at offset ${offset}`);
  }
});

// --- sweep mode -------------------------------------------------------------

test('sweep offsets are exactly -40..40 in 5 ms steps', () => {
  assert.deepEqual(P.SWEEP_OFFSETS, Array.from({ length: 17 }, (_, i) => -40 + i * 5));
  // the first 17 pairings visit each offset once, in order
  const visited = Array.from({ length: 17 }, (_, k) => P.sweepOffsetAt(k));
  assert.deepEqual(visited, P.SWEEP_OFFSETS);
  // it wraps for pairings beyond one sweep
  assert.equal(P.sweepOffsetAt(17), -40);
  assert.equal(P.sweepOffsetAt(33), 40);
});

test('sweep: each measured Δw matches the golden dt sweep (1e-6) where covered', () => {
  const g = golden.stdp_sweep;
  const gp = g.params;
  for (const dt of g.dts) {
    const measured = P.measuredDwForOffset(dt, {
      a_plus: gp.a_plus, a_minus: gp.a_minus, tau_s: gp.tau_s, dt: gp.dt,
      w0: gp.w0, w_min: gp.w_min, w_max: gp.w_max, bound: gp.positive_bound,
    });
    assert.ok(Math.abs(measured - g.results[String(dt)].dw) <= 1e-6,
      `measured Δw at dt=${dt} (${measured}) != golden (${g.results[String(dt)].dw})`);
  }
});

test('sweep: measured Δw matches the analytic window (1e-6) for all sweep offsets', () => {
  for (const dt of P.SWEEP_OFFSETS) {
    const measured = P.measuredDwForOffset(dt, PARAMS);
    const analytic = P.analyticDwAtOffset(dt, PARAMS);
    assert.ok(Math.abs(measured - analytic) <= 1e-6,
      `measured Δw at dt=${dt} (${measured}) != analytic (${analytic})`);
  }
});

// --- playback mapping -------------------------------------------------------

test('playback: the slow window and fast-forward never skip or repeat a step', () => {
  // modelTimeFromReal must be continuous and strictly increasing, so stepping
  // the model to floor(modelTimeFromReal(rt)) over 2 pairings (400 ms) runs
  // exactly 400 steps, each once.
  const target = 400; // 2 pairings * 200 ms
  let t = 0, steps = 0;
  const seen = new Set();
  // walk real time in 1 ms increments (the live runner's cadence)
  let rt = 0;
  while (t < target) {
    const m = Math.floor(P.modelTimeFromReal(rt, { period: PERIOD }));
    while (t < m) {
      assert.ok(!seen.has(t), `step ${t} repeated`);
      seen.add(t);
      t += DT;
      steps++;
    }
    rt += 1;
    if (rt > 100000) break; // safety
  }
  assert.equal(t, target, 'reached exactly 400 ms of model time');
  assert.equal(steps, 400, 'exactly 400 steps over 2 pairings');
  assert.equal(seen.size, 400, 'no step skipped or repeated');
});

test('playback: modelTimeFromReal is continuous and strictly increasing', () => {
  let prev = P.modelTimeFromReal(0, { period: PERIOD });
  for (let rt = 1; rt <= 10000; rt++) {
    const m = P.modelTimeFromReal(rt, { period: PERIOD });
    assert.ok(m > prev, `not increasing at rt=${rt}: ${prev} -> ${m}`);
    // continuity: a 1 ms real step never jumps more than the fast-gap rate
    assert.ok(m - prev < 20, `discontinuity at rt=${rt}: jump ${m - prev}`);
    prev = m;
  }
});

test('playbackPhase: window then gap, repeating', () => {
  const wEnd = P.WINDOW_REAL_SECONDS * 1000;
  const cycle = wEnd + P.GAP_REAL_SECONDS * 1000;
  assert.equal(P.playbackPhase(0), 'window');
  assert.equal(P.playbackPhase(wEnd - 1), 'window');
  assert.equal(P.playbackPhase(wEnd + 1), 'gap');
  assert.equal(P.playbackPhase(cycle - 1), 'gap');
  assert.equal(P.playbackPhase(cycle + 1), 'window');
});

// --- narration --------------------------------------------------------------

test('pairingNarration names the phase correctly', () => {
  assert.match(P.pairingNarration({ dt: 10, readout: { trace: 0.31 } }), /pre fires first/);
  assert.match(P.pairingNarration({ dt: -10, readout: { trace: 0.31 } }), /post fires first/);
  assert.match(P.pairingNarration({ dt: 40, readout: { trace: 0.01 } }), /far apart/);
  assert.match(P.pairingNarration({ dt: 10, readout: null }), /pre fires first/);
});
