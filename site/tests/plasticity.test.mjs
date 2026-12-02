// Tests for site/assets/js/models/plasticity.js.
// Deterministic parts are compared against site/tests/golden/plasticity.json
// (produced by scripts/site/golden_plasticity.py from the real CoNeX classes).
// The Poisson encoders use torch's Philox RNG in the golden, which the site's
// mulberry32 PRNG cannot reproduce, so those are tested by property instead.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import * as M from '../assets/js/models/plasticity.js';
import * as T from '../assets/js/models/rstdp-timeline.js';

const here = dirname(fileURLToPath(import.meta.url));
const golden = JSON.parse(readFileSync(join(here, 'golden', 'plasticity.json'), 'utf8'));

const close = (a, b, eps = 1e-5) => Math.abs(a - b) <= eps;
const closeArr = (a, b, eps = 1e-5) =>
  a.length === b.length && a.every((x, i) => close(x, b[i], eps));
const sameBool = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

// Replay a scripted-spike STDP/iSTDP/RSTDP run and compare against the golden.
function replayStdp(g, rule) {
  const p = g.params;
  const steps = g.pre_spikes.length;
  const nSrc = g.pre_spikes[0].length;
  const nDst = g.post_spikes_in[0].length;
  let w = new Array(nSrc * nDst).fill(p.w0);
  let preT = new Array(nSrc).fill(0);
  let postT = new Array(nDst).fill(0);
  for (let t = 0; t < steps; t++) {
    const preS = g.pre_spikes[t];
    const postS = g.post_spikes_in[t];
    preT = preT.map((v, i) => M.stepTrace(v, preS[i], { tau_s: p.tau_s, dt: p.dt }));
    postT = postT.map((v, i) => M.stepTrace(v, postS[i], { tau_s: p.tau_s, dt: p.dt }));
    const dw = rule({
      weights: w, pre_spike: preS, post_spike: postS, pre_trace: preT, post_trace: postT,
      a_plus: p.a_plus, a_minus: p.a_minus, w_min: p.w_min, w_max: p.w_max,
      positive_bound: p.positive_bound, negative_bound: p.negative_bound,
      rho: p.rho, lr: p.lr, is_inhibitory: p.is_inhibitory, tau_s: p.tau_s,
    });
    w = w.map((x, i) => x + dw[i]);
    assert.ok(closeArr(w, g.weights[t]), `weight mismatch at step ${t}`);
    assert.ok(closeArr(preT, g.pre_trace[t]), `pre_trace mismatch at step ${t}`);
    assert.ok(closeArr(postT, g.post_trace[t]), `post_trace mismatch at step ${t}`);
  }
}

test('SimpleSTDP replays the golden weight and trace trajectory', () => {
  replayStdp(golden.stdp, M.stdpDw);
});

// Replay one isolated pairing (pre at t_pre, post at t_post, then a gap) and
// return the final weight, mirroring the plate's step() math.
function replayPairing(p, tPre, tPost, steps) {
  let w = p.w0, preT = 0, postT = 0;
  for (let t = 0; t < steps; t++) {
    const preS = t === tPre ? 1 : 0;
    const postS = t === tPost ? 1 : 0;
    preT = M.stepTrace(preT, preS, { tau_s: p.tau_s, dt: p.dt });
    postT = M.stepTrace(postT, postS, { tau_s: p.tau_s, dt: p.dt });
    w += M.stdpDw({
      weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT],
      a_plus: p.a_plus, a_minus: p.a_minus, w_min: p.w_min, w_max: p.w_max,
      positive_bound: p.positive_bound, negative_bound: p.negative_bound,
    })[0];
  }
  return w;
}

test('STDP dt sweep: pre before post potentiates, post before pre depresses (golden)', () => {
  const g = golden.stdp_sweep;
  const p = g.params;
  for (const dt of g.dts) {
    const tPre = dt >= 0 ? 0 : -dt;
    const tPost = dt >= 0 ? dt : 0;
    const steps = Math.max(tPre, tPost) + p.gap_ms;
    const w1 = replayPairing(p, tPre, tPost, steps);
    const r = g.results[String(dt)];
    assert.ok(Math.abs(w1 - r.w1) <= 1e-6, `w1 mismatch at dt=${dt}: ${w1} vs ${r.w1}`);
    assert.ok(Math.abs((w1 - p.w0) - r.dw) <= 1e-6, `dw mismatch at dt=${dt}`);
    // the sign follows the pairing order, not the magnitude
    if (dt > 0) assert.ok(r.dw > 0, `dt=${dt} must potentiate`);
    if (dt < 0) assert.ok(r.dw < 0, `dt=${dt} must depress`);
  }
  // the size decays with |dt| on each side
  assert.ok(Math.abs(g.results['5'].dw) > Math.abs(g.results['10'].dw) > Math.abs(g.results['20'].dw) > Math.abs(g.results['40'].dw), 'LTP side must decay with |dt|');
  assert.ok(Math.abs(g.results['-5'].dw) > Math.abs(g.results['-10'].dw) > Math.abs(g.results['-20'].dw) > Math.abs(g.results['-40'].dw), 'LTD side must decay with |dt|');
});

// Replay the plate's live protocol (one pairing every `period` ms, post shifted
// by `offset`) and compare the full weight trajectory against the golden.
function replayProtocol(g) {
  const p = g.params;
  let w = p.w0, preT = 0, postT = 0;
  const steps = g.pre_spikes.length;
  for (let t = 0; t < steps; t++) {
    const preS = g.pre_spikes[t];
    const postS = g.post_spikes[t];
    preT = M.stepTrace(preT, preS, { tau_s: p.tau_s, dt: p.dt });
    postT = M.stepTrace(postT, postS, { tau_s: p.tau_s, dt: p.dt });
    w += M.stdpDw({
      weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT],
      a_plus: p.a_plus, a_minus: p.a_minus, w_min: p.w_min, w_max: p.w_max,
      positive_bound: p.positive_bound, negative_bound: p.negative_bound,
    })[0];
    assert.ok(Math.abs(w - g.weights[t]) <= 1e-6, `weight mismatch at step ${t}`);
  }
  return w;
}

test('STDP plate protocol: offset > 0 ends above the initial weight (golden)', () => {
  const g = golden.stdp_protocol_pos;
  const w = replayProtocol(g);
  assert.ok(w > g.params.w0, 'pre before post must potentiate the weight');
  // the change must be visible, not a hair's breadth (a_minus = 1.05 * a_plus)
  assert.ok(w - g.params.w0 > 0.02, `potentiation too small: ${w - g.params.w0}`);
});

test('STDP plate protocol: offset < 0 ends below the initial weight (golden)', () => {
  const g = golden.stdp_protocol_neg;
  const w = replayProtocol(g);
  assert.ok(w < g.params.w0, 'post before pre must depress the weight');
  // the change must be visible, not a hair's breadth (a_minus = 1.05 * a_plus)
  assert.ok(g.params.w0 - w > 0.02, `depression too small: ${g.params.w0 - w}`);
});

test('stdpPairingSpikes places the post spike at the offset, pre at the period', () => {
  const { pre, post } = M.stdpPairingSpikes(0, { period: 200, offset: 10 });
  assert.equal(pre, 1);
  assert.equal(post, 0);
  assert.equal(M.stdpPairingSpikes(10, { period: 200, offset: 10 }).post, 1);
  assert.equal(M.stdpPairingSpikes(200, { period: 200, offset: 10 }).pre, 1);
  // negative offset: the post spike leads the pre spike (post at t=190, pre at t=200)
  assert.equal(M.stdpPairingSpikes(190, { period: 200, offset: -10 }).post, 1);
  assert.equal(M.stdpPairingSpikes(200, { period: 200, offset: -10 }).pre, 1);
  // no post spike before the first pairing
  assert.equal(M.stdpPairingSpikes(5, { period: 200, offset: -10 }).post, 0);
});

test('SimpleiSTDP alpha equals 2*rho*tau_s/1000 and replays the golden weights', () => {
  const i = golden.istdp;
  assert.ok(close(M.istdpAlpha({ rho: i.params.rho, tau_s: i.params.tau_s }), i.alpha));
  replayStdp(i, M.istdpDw);
});

// Replay a scripted RSTDP run (dopamine + eligibility + weight) and compare
// the full trajectory against the golden. Returns the final {w, dop}.
function replayRstdp(r, eps = 1e-6) {
  const p = r.params;
  const nSrc = r.pre_spikes[0].length;
  const nDst = r.post_spikes_in[0].length;
  let w = new Array(nSrc * nDst).fill(p.w0);
  let c = new Array(nSrc * nDst).fill(0);
  let dop = 0;
  let preT = new Array(nSrc).fill(0);
  let postT = new Array(nDst).fill(0);
  for (let t = 0; t < r.pre_spikes.length; t++) {
    dop = M.dopamineStep({ dopamine_concentration: dop, tau_dopamine: p.tau_dopamine, payoff: r.payoff[t] });
    const preS = r.pre_spikes[t];
    const postS = r.post_spikes_in[t];
    preT = preT.map((v, i) => M.stepTrace(v, preS[i], { tau_s: p.tau_s, dt: p.dt }));
    postT = postT.map((v, i) => M.stepTrace(v, postS[i], { tau_s: p.tau_s, dt: p.dt }));
    const dw = M.stdpDw({ weights: w, pre_spike: preS, post_spike: postS, pre_trace: preT, post_trace: postT, a_plus: p.a_plus, a_minus: p.a_minus });
    const step = M.rstdpStep({ c, dw, tau_c: p.tau_c, dopamine_concentration: dop });
    c = step.c;
    w = w.map((x, i) => x + step.dwApplied[i]);
    assert.ok(close(dop, r.dopamine[t], eps), `dopamine mismatch at step ${t}`);
    assert.ok(closeArr(c, r.eligibility[t], eps), `eligibility mismatch at step ${t}`);
    assert.ok(closeArr(w, r.weights[t], eps), `weight mismatch at step ${t}`);
  }
  return { w, dop };
}

test('SimpleRSTDP with reward replays the golden eligibility, dopamine and weights', () => {
  replayRstdp(golden.rstdp_reward);
});

test('SimpleRSTDP with negative payoff (punishment) replays the golden and depresses the causal pairing', () => {
  const r = golden.rstdp_punishment;
  const { w, dop } = replayRstdp(r);
  // The causal pairing is pre-neuron-0 -> post-neuron-1 (pre fires t=0..3,
  // post fires t=8, so pre leads post -> potentiated by reward). Row-major
  // index = 0*2 + 1 = 1.
  const causal = 1;
  assert.ok(w[causal] < r.params.w0, `punished causal weight must fall below w0, got ${w[causal]}`);
  // the reward run potentiates the same pairing above w0, so the sign flips with the payoff
  assert.ok(golden.rstdp_reward.weights.at(-1)[causal] > r.params.w0, 'reward must potentiate the causal pairing');
  // dopamine must go negative under punishment
  assert.ok(dop < 0, `dopamine must be negative under punishment, got ${dop}`);
});

// Replay the plate's delayed-reward protocol (1x1 synapse, hard bound) and
// compare the full weight/eligibility/dopamine trajectory against the golden.
// The golden is float32 (CoNeX default) and the JS is float64, so over the
// 1200-step run the drift is ~1e-6; use 1e-5 (same as the 10-step RSTDP test).
function replayRstdpDelayed(g, eps = 1e-5) {
  const p = g.params;
  let w = p.w0, c = 0, dop = 0, preT = 0, postT = 0;
  const steps = g.pre_spikes.length;
  for (let t = 0; t < steps; t++) {
    dop = M.dopamineStep({ dopamine_concentration: dop, tau_dopamine: p.tau_dopamine, payoff: g.payoff[t] });
    const preS = g.pre_spikes[t], postS = g.post_spikes[t];
    preT = M.stepTrace(preT, preS, { tau_s: p.tau_s, dt: p.dt });
    postT = M.stepTrace(postT, postS, { tau_s: p.tau_s, dt: p.dt });
    const dw = M.stdpDw({
      weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT],
      a_plus: p.a_plus, a_minus: p.a_minus, w_min: p.w_min, w_max: p.w_max,
      positive_bound: p.bound, negative_bound: p.bound,
    })[0];
    const s = M.rstdpStep({ c: [c], dw: [dw], tau_c: p.tau_c, dopamine_concentration: dop });
    c = s.c[0];
    w += s.dwApplied[0];
    assert.ok(close(dop, g.dopamine[t], eps), `dopamine mismatch at step ${t}`);
    assert.ok(close(c, g.eligibility[t], eps), `eligibility mismatch at step ${t}`);
    assert.ok(close(w, g.weights[t], eps), `weight mismatch at step ${t}`);
  }
  return { w, dop };
}

test('RSTDP delayed reward: the weight change shrinks as the reward delay grows (golden)', () => {
  const d0 = replayRstdpDelayed(golden.rstdp_delayed_reward_d0);
  const d100 = replayRstdpDelayed(golden.rstdp_delayed_reward_d100);
  const d300 = replayRstdpDelayed(golden.rstdp_delayed_reward_d300);
  const w0 = golden.rstdp_delayed_reward_d0.params.w0;
  const dw0 = d0.w - w0, dw100 = d100.w - w0, dw300 = d300.w - w0;
  // longer delay -> smaller potentiation (the eligibility has decayed more)
  assert.ok(dw0 > dw100 && dw100 > dw300, `weight change must shrink with delay: ${dw0}, ${dw100}, ${dw300}`);
  assert.ok(dw300 > 0, 'even a 300 ms delay still potentiates a little');
  // the hard bound keeps the weight within [w_min, w_max]
  for (const g of [golden.rstdp_delayed_reward_d0, golden.rstdp_delayed_reward_d100, golden.rstdp_delayed_reward_d300]) {
    for (const x of g.weights) assert.ok(x >= g.params.w_min - 1e-9 && x <= g.params.w_max + 1e-9, `weight ${x} left [${g.params.w_min}, ${g.params.w_max}]`);
  }
});

test('RSTDP delayed punishment lowers the weight (golden)', () => {
  const g = golden.rstdp_delayed_punishment_d100;
  const { w, dop } = replayRstdpDelayed(g);
  assert.ok(w < g.params.w0, `punishment must lower the weight, got ${w} from ${g.params.w0}`);
  assert.ok(dop < 0, `dopamine must be negative under punishment, got ${dop}`);
  for (const x of g.weights) assert.ok(x >= g.params.w_min - 1e-9 && x <= g.params.w_max + 1e-9, 'weight must stay in bounds');
});

// Step the plate's delayed-reward protocol (the same math as the plate's
// step()) and return the per-step history {t, w, c, dop, dwApplied}.
function rstdpDelayedHistory({ a_plus = 0.01, a_minus = 0.002, tau_c = 50, tau_s = 10, w0 = 0.5, tau_dopamine = 20, period = 400, offset = 2, rewardDelay = 100, rewardSize = 1.0, w_min = 0, w_max = 1, bound = 'hard_bound', steps = 800 } = {}) {
  let w = w0, c = 0, dop = 0, preT = 0, postT = 0;
  const hist = [];
  const rewardT0 = offset + rewardDelay;
  for (let t = 0; t < steps; t++) {
    const preS = t % period === 0 ? 1 : 0;
    const postS = t >= offset && (t - offset) % period === 0 ? 1 : 0;
    const payoff = (t >= rewardT0 && (t - rewardT0) % period === 0) ? rewardSize : 0;
    dop = M.dopamineStep({ dopamine_concentration: dop, tau_dopamine, payoff });
    preT = M.stepTrace(preT, preS, { tau_s, dt: 1 });
    postT = M.stepTrace(postT, postS, { tau_s, dt: 1 });
    const dw = M.stdpDw({ weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT], a_plus, a_minus, w_min, w_max, positive_bound: bound, negative_bound: bound })[0];
    const s = M.rstdpStep({ c: [c], dw: [dw], tau_c, dopamine_concentration: dop });
    c = s.c[0];
    const dwApplied = s.dwApplied[0];
    w += dwApplied;
    hist.push({ t, w, c, dop, dwApplied });
  }
  return hist;
}

test('RSTDP hero timeline: the read-out reports the c left, the step Δw, and the total from the reward', () => {
  const period = 400, offset = 2, rewardDelay = 100;
  const hist = rstdpDelayedHistory({ period, offset, rewardDelay, steps: 3 * period });
  // the second period's reward (center = period, reward at period + offset + rewardDelay)
  const center = period;
  const rewardT = center + offset + rewardDelay;
  const st = T.rstdpTimelineState(rewardT, hist, { center, offset, rewardDelay, period });
  assert.ok(st.readout, 'the read-out must be present at the reward time');
  // the c left at the reward is the model's eligibility at that step
  assert.ok(close(st.readout.cLeft, hist[rewardT].c, 1e-9), `c left ${st.readout.cLeft} != model c ${hist[rewardT].c}`);
  // the dopamine peak is the model's dopamine at that step
  assert.ok(close(st.readout.dopPeak, hist[rewardT].dop, 1e-9), `dop peak ${st.readout.dopPeak} != model dop ${hist[rewardT].dop}`);
  // the step Δw equals the model's weight change at the single reward step
  const modelStepDw = hist[rewardT].w - hist[rewardT - 1].w;
  assert.ok(close(st.readout.stepDw, modelStepDw, 1e-9), `step Δw ${st.readout.stepDw} != model ${modelStepDw}`);
  // the total from this reward equals the model weight difference across the
  // reward's window [rewardT, rewardT + period) (settled once t >= rewardT + period)
  const settled = T.rstdpTimelineState(rewardT + period, hist, { center, offset, rewardDelay, period });
  const modelTotal = hist[rewardT + period].w - hist[rewardT].w;
  assert.ok(close(settled.readout.total, modelTotal, 1e-9), `total ${settled.readout.total} != model ${modelTotal}`);
  // the total is much larger than the single step (the change accumulates while
  // dopamine decays), and the running total is 0 at the reward (the decay has
  // not happened yet) and grows monotonically to the settled value
  assert.ok(Math.abs(settled.readout.total) > 3 * Math.abs(st.readout.stepDw), 'total must exceed the single step');
  assert.ok(close(st.readout.total, 0, 1e-9), 'running total is 0 at the reward');
  const mid = T.rstdpTimelineState(rewardT + Math.floor(period / 2), hist, { center, offset, rewardDelay, period });
  assert.ok(Math.abs(mid.readout.total) < Math.abs(settled.readout.total), 'running total grows toward the settled value');
  // the window brackets the whole causal chain: pre, post and reward all inside
  assert.ok(st.windowStart < center && center < st.windowEnd, 'window must contain the pre spike');
  assert.ok(st.windowStart < rewardT && rewardT < st.windowEnd, 'window must contain the reward');
  // before the reward the read-out is null
  const before = T.rstdpTimelineState(rewardT - 1, hist, { center, offset, rewardDelay, period });
  assert.equal(before.readout, null, 'no read-out before the reward');
});

test('RSTDP hero timeline: punishment flips the Δw sign', () => {
  const period = 400, offset = 2, rewardDelay = 100;
  const hist = rstdpDelayedHistory({ period, offset, rewardDelay, rewardSize: -1.0, steps: 3 * period });
  const center = period;
  const rewardT = center + offset + rewardDelay;
  const st = T.rstdpTimelineState(rewardT, hist, { center, offset, rewardDelay, period });
  const modelStepDw = hist[rewardT].w - hist[rewardT - 1].w;
  assert.ok(st.readout.stepDw < 0, `punishment must give a negative step Δw, got ${st.readout.stepDw}`);
  assert.ok(close(st.readout.stepDw, modelStepDw, 1e-9), `step Δw ${st.readout.stepDw} != model ${modelStepDw}`);
  const settled = T.rstdpTimelineState(rewardT + period, hist, { center, offset, rewardDelay, period });
  const modelTotal = hist[rewardT + period].w - hist[rewardT].w;
  assert.ok(settled.readout.total < 0, `punishment must give a negative total, got ${settled.readout.total}`);
  assert.ok(close(settled.readout.total, modelTotal, 1e-9), `total ${settled.readout.total} != model ${modelTotal}`);
});

test('RSTDP hero timeline: fmt4 prints 0 without a sign for tiny values', () => {
  assert.equal(T.fmt4(-1e-6), '0');
  assert.equal(T.fmt4(0), '0');
  assert.equal(T.fmt4(0.00097), '0.0009700');
  assert.equal(T.fmt4(1.0), '1.000');
});

test('SimpleRSTDP without reward leaves weights unchanged (no dopamine)', () => {
  const r = golden.rstdp_noreward;
  // with zero payoff the dopamine stays 0, so weights must equal the init value
  for (const row of r.weights) {
    for (const x of row) assert.ok(close(x, r.params.w0, 1e-9));
  }
  // and the reward run must have moved at least one weight
  const moved = golden.rstdp_reward.weights.flat().some((x) => !close(x, r.params.w0, 1e-9));
  assert.ok(moved, 'reward run should change a weight');
});

// --- encoders ---

test('Intensity2Latency matches the golden exactly (deterministic)', () => {
  const e = golden.encoders;
  const out = M.intensity2Latency(e.image, { time_window: e.params.time_window });
  // golden stores 0/1 floats; compare by truthiness
  assert.ok(out.length === e.intensity2latency.length);
  assert.ok(out.every((x, i) => Boolean(x) === (e.intensity2latency[i] !== 0)));
});

test('Intensity2Latency: stronger pixels spike sooner (lower latency)', () => {
  // a single bright pixel spikes earlier than a dim one
  const img = [0.2, 0.8];
  const out = M.intensity2Latency(img, { time_window: 20 });
  const firstSpike = (i) => {
    for (let t = 0; t < 20; t++) if (out[t * 2 + i]) return t;
    return -1;
  };
  assert.ok(firstSpike(1) < firstSpike(0), 'brighter pixel should spike sooner');
});

test('Intensity2Latency: below-threshold pixels never spike', () => {
  const img = [0.0, 0.5];
  const out = M.intensity2Latency(img, { time_window: 20, threshold: 0.3 });
  assert.ok(out.every((x, i) => i % 2 === 0 ? !x : true), 'below-threshold pixel must not spike');
});

test('SimplePoisson: expected spike count scales with intensity and ratio', () => {
  const n = 1000;
  const img = new Array(n).fill(0.5);
  const tw = 100;
  const ratio = 0.5;
  const out = M.simplePoisson(img, { time_window: tw, ratio, seed: 1 });
  const total = out.filter(Boolean).length;
  // each pixel spikes with prob ~ intensity*ratio per step -> ~ n*tw*0.25
  const expected = n * tw * 0.5 * 0.5;
  assert.ok(Math.abs(total - expected) / expected < 0.1, `spike count ${total} far from ${expected}`);
});

test('Poisson: zero-intensity pixels never spike', () => {
  const img = [0.0, 0.5];
  const out = M.poisson(img, { time_window: 50, ratio: 0.5, seed: 3 });
  assert.ok(out.every((x, i) => i % 2 === 0 ? !x : true), 'zero-intensity pixel must not spike');
});

test('Poisson: higher intensity gives more spikes on average', () => {
  const n = 200;
  const low = new Array(n).fill(0.1);
  const high = new Array(n).fill(0.9);
  const tw = 100;
  const count = (arr) => arr.filter(Boolean).length;
  const cLow = count(M.poisson(low, { time_window: tw, ratio: 0.5, seed: 5 }));
  const cHigh = count(M.poisson(high, { time_window: tw, ratio: 0.5, seed: 5 }));
  assert.ok(cHigh > cLow, 'higher intensity should spike more');
});

test('encoders reject a non-integer time_window', () => {
  assert.throws(() => M.simplePoisson([0.5], { time_window: 2.5, ratio: 0.5 }), /time_window/);
  assert.throws(() => M.poisson([0.5], { time_window: 0, ratio: 0.5 }), /time_window/);
  assert.throws(() => M.intensity2Latency([0.5], { time_window: -1 }), /time_window/);
});

// --- plate reconstruction: the spikes must reproduce the pattern (enc-poisson) ---

// The plate's 16x16 "7" pattern, values in [0,1] (mirrors enc-poisson.js pattern16).
function pattern16() {
  const img = new Array(256).fill(0);
  for (let x = 0; x < 16; x++) { img[2 * 16 + x] = 1.0; img[3 * 16 + x] = 0.6; }
  for (let y = 2; y < 14; y++) {
    const x = Math.floor(13 - (y - 2) * 0.8);
    img[y * 16 + x] = 1.0;
    if (x + 1 < 16) img[y * 16 + x + 1] = 0.6;
  }
  return img;
}
const corr = (a, b) => {
  const n = a.length;
  const ma = a.reduce((s, x) => s + x, 0) / n;
  const mb = b.reduce((s, x) => s + x, 0) / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { num += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
  return num / Math.sqrt(da * db);
};

// Rate codes: the per-pixel spike count over the run must reproduce the pattern.
// Threshold r > 0.9 measured from the Python library at time_window=100, seed=42,
// ratio=5/30: SimplePoisson 0.9594, Poisson 0.9956 (scripts/site/golden_plasticity.py
// encoders, torch.manual_seed(42)).
test('SimplePoisson: spike-count map correlates with the pattern (r > 0.9)', () => {
  const img = pattern16();
  const out = M.simplePoisson(img, { time_window: 100, ratio: 5 / 30, seed: 42 });
  const r = corr(img, M.spikeCounts(out, 256, 100));
  assert.ok(r > 0.9, `count map corr ${r.toFixed(4)} <= 0.9`);
});

test('Poisson: spike-count map correlates with the pattern (r > 0.9)', () => {
  const img = pattern16();
  const out = M.poisson(img, { time_window: 100, ratio: 5 / 30, seed: 42 });
  const r = corr(img, M.spikeCounts(out, 256, 100));
  assert.ok(r > 0.9, `count map corr ${r.toFixed(4)} <= 0.9`);
});

// Rate codes: a zero-intensity pixel never spikes.
test('SimplePoisson: zero-intensity pixels never spike', () => {
  const img = pattern16();
  const out = M.simplePoisson(img, { time_window: 100, ratio: 5 / 30, seed: 42 });
  const counts = M.spikeCounts(out, 256, 100);
  for (let i = 0; i < 256; i++) if (img[i] === 0) assert.equal(counts[i], 0, `zero pixel ${i} spiked`);
});

test('Poisson: zero-intensity pixels never spike', () => {
  const img = pattern16();
  const out = M.poisson(img, { time_window: 100, ratio: 5 / 30, seed: 42 });
  const counts = M.spikeCounts(out, 256, 100);
  for (let i = 0; i < 256; i++) if (img[i] === 0) assert.equal(counts[i], 0, `zero pixel ${i} spiked`);
});

// Latency code: the count is uniform (every pixel spikes once), so the pattern
// lives in the first-spike time. Reconstruct brighter = earlier and correlate.
// Measured from the Python library: r = 1.0000 at time_window=100.
test('Intensity2Latency: first-spike-time map correlates with the pattern (r > 0.99)', () => {
  const img = pattern16();
  const T = 100;
  const out = M.intensity2Latency(img, { time_window: T });
  const first = M.firstSpikeTimes(out, 256, T);
  const recon = first.map((f) => (f >= T ? 0 : (T - f) / T)); // earlier -> brighter
  const r = corr(img, recon);
  assert.ok(r > 0.99, `first-spike-time corr ${r.toFixed(4)} <= 0.99`);
});

// Latency code: a brighter pixel spikes earlier than a dimmer one.
test('Intensity2Latency: brighter pixels spike earlier than dimmer ones', () => {
  const img = pattern16();
  const T = 100;
  const first = M.firstSpikeTimes(M.intensity2Latency(img, { time_window: T }), 256, T);
  const bright = 2 * 16 + 0;   // intensity 1.0
  const dim = 3 * 16 + 0;      // intensity 0.6
  assert.ok(first[bright] < first[dim], `bright ${first[bright]} not earlier than dim ${first[dim]}`);
});

// Latency code: a zero-intensity pixel is the weakest, so it spikes last (latest
// latency). This is the CoNeX/BindsNET behaviour (default threshold = min_val = 0,
// so 0 is not "below" threshold); it is NOT "never spikes".
test('Intensity2Latency: zero-intensity pixel spikes at the last step (latest latency)', () => {
  const img = pattern16();
  const T = 100;
  const first = M.firstSpikeTimes(M.intensity2Latency(img, { time_window: T }), 256, T);
  const zero = 0; // top-left corner is black
  assert.equal(img[zero], 0);
  assert.equal(first[zero], T - 1, `zero pixel first-spike ${first[zero]} != last step ${T - 1}`);
});

// Intensity2Latency threshold: at 0 (library default) every zero pixel spikes at
// the last step; at 0.01 no zero pixel spikes. Both compared to the golden.
test('Intensity2Latency threshold=0: all zero pixels spike at the last step (golden)', () => {
  const e = golden.encoders;
  const img = e.image;
  const T = e.params.time_window;
  const out = M.intensity2Latency(img, { time_window: T, threshold: 0.0 });
  assert.ok(out.every((x, i) => Boolean(x) === (e.intensity2latency_thr0[i] !== 0)), 'thr0 != golden');
  const first = M.firstSpikeTimes(out, 256, T);
  for (let i = 0; i < 256; i++) if (img[i] === 0) assert.equal(first[i], T - 1, `zero pixel ${i} first-spike ${first[i]} != ${T - 1}`);
});

test('Intensity2Latency threshold=0.01: no zero pixel spikes (golden)', () => {
  const e = golden.encoders;
  const img = e.image;
  const T = e.params.time_window;
  const out = M.intensity2Latency(img, { time_window: T, threshold: 0.01 });
  assert.ok(out.every((x, i) => Boolean(x) === (e.intensity2latency_thr001[i] !== 0)), 'thr001 != golden');
  const counts = M.spikeCounts(out, 256, T);
  for (let i = 0; i < 256; i++) if (img[i] === 0) assert.equal(counts[i], 0, `zero pixel ${i} spiked`);
});

// --- hero: flash state and the "spikes so far" map (enc-poisson) ---

test('flashIntensity: full at the spike, decays to 0 over the duration', () => {
  assert.equal(M.flashIntensity(100, 100, 150), 1, 'full at the spike time');
  assert.ok(M.flashIntensity(175, 100, 150) > 0 && M.flashIntensity(175, 100, 150) < 1, 'mid-decay');
  assert.equal(M.flashIntensity(250, 100, 150), 0, 'gone after the duration');
  assert.equal(M.flashIntensity(99, 100, 150), 0, '0 before the spike');
});

test('accumulatedMap count: builds the per-pixel count up to tNow', () => {
  // 2 pixels, 4 steps: pixel 0 spikes at t=0,2; pixel 1 at t=1,3
  const spikes = [
    true, false,
    false, true,
    true, false,
    false, true,
  ];
  assert.deepEqual(M.accumulatedMap(spikes, 2, 4, 4, 'count'), [2, 2], 'full run');
  assert.deepEqual(M.accumulatedMap(spikes, 2, 4, 2, 'count'), [1, 1], 'up to t=2');
  assert.deepEqual(M.accumulatedMap(spikes, 2, 4, 0, 'count'), [0, 0], 't=0 is empty');
});

test('accumulatedMap latency: earlier first-spike is brighter, later spikes ignored', () => {
  // 2 pixels, 4 steps: pixel 0 first spikes at t=0, pixel 1 at t=3
  const spikes = [
    true, false,
    false, false,
    false, false,
    false, true,
  ];
  const acc = M.accumulatedMap(spikes, 2, 4, 4, 'latency');
  assert.ok(acc[0] > acc[1], `earlier (${acc[0]}) should be brighter than later (${acc[1]})`);
  assert.equal(acc[0], 1, 'first spike at t=0 -> brightest');
  // a pixel that has not spiked yet is 0
  assert.equal(M.accumulatedMap(spikes, 2, 4, 1, 'latency')[1], 0, 'not yet spiked -> 0');
});

// The hero flashes a pixel only when it spikes. For the Poisson rate codes a
// zero-intensity pixel never spikes, so every flashed pixel has intensity > 0:
// the spikes are on the pattern by construction.
test('Poisson encoders: every flashed pixel has intensity > 0 (spikes on the pattern)', () => {
  const img = pattern16();
  const T = 100;
  for (const spikes of [
    M.simplePoisson(img, { time_window: T, ratio: 5 / 30, seed: 42 }),
    M.poisson(img, { time_window: T, ratio: 5 / 30, seed: 42 }),
  ]) {
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < 256; i++) {
        if (spikes[t * 256 + i]) assert.ok(img[i] > 0, `pixel ${i} (intensity ${img[i]}) flashed at t=${t}`);
      }
    }
  }
});

// --- pixel <-> raster-row mapping (enc-poisson) ---

test('pixel (r,c) maps to raster row r*16+c and back', () => {
  for (const [r, c] of [[0, 0], [2, 5], [15, 15], [7, 0]]) {
    const i = M.pixelIndex(r, c, 16);
    assert.equal(i, r * 16 + c, `pixelIndex(${r},${c}) = ${i} != ${r * 16 + c}`);
    const [rr, cc] = M.pixelRC(i, 16);
    assert.equal(rr, r);
    assert.equal(cc, c);
  }
});

// A spike at pixel (r,c) lands on raster row r*16+c: the spark origin (pixelRC)
// and the raster row (pixelIndex) must agree for the same pixel.
test('a firing pixel drives its raster row and spark origin from the same index', () => {
  const [r, c] = [4, 9];
  const i = M.pixelIndex(r, c, 16);
  const [pr, pc] = M.pixelRC(i, 16);
  assert.equal(pr, r, 'spark origin row != pixel row');
  assert.equal(pc, c, 'spark origin col != pixel col');
  // raster row is the flat pixel index, matching the model's row-major layout
  assert.equal(i, r * 16 + c);
});

// --- dendritic inputs (all compared against the golden) ---

test('SimpleDendriticInput matches the golden dense current', () => {
  const c = golden.connections.dense;
  const I = M.simpleDendriticInput({ pre_spike: c.spikes, weights: c.weights, nDst: 3 });
  assert.ok(closeArr(I, c.current));
});

test('One2OneDendriticInput matches the golden current', () => {
  const c = golden.connections.one2one;
  const I = M.one2oneDendriticInput({ pre_spike: c.spikes, weights: c.weights });
  assert.ok(closeArr(I, c.current));
});

test('Conv2dDendriticInput matches the golden current', () => {
  const c = golden.connections.conv2d;
  const I = M.conv2dDendriticInput({ pre_spike: c.spikes, srcH: 4, srcW: 4, weights: c.weights, kh: 3, kw: 3, stride: 1, padding: 0 });
  assert.ok(closeArr(I, c.current));
});

test('Local2dDendriticInput matches the golden current', () => {
  const c = golden.connections.local2d;
  const I = M.local2dDendriticInput({ pre_spike: c.spikes, srcH: 4, srcW: 4, weights: c.weights, kh: 3, kw: 3, stride: 1, padding: 0 });
  assert.ok(closeArr(I, c.current));
});

test('LateralDendriticInput matches the golden current', () => {
  const c = golden.connections.lateral;
  const I = M.lateralDendriticInput({ pre_spike: c.spikes, srcH: 4, srcW: 4, weights: c.weights, kh: 3, kw: 3 });
  assert.ok(closeArr(I, c.current));
});

test('AveragePool2D matches the golden current', () => {
  const c = golden.connections.avgpool;
  const I = M.averagePool2D({ pre_spike: c.spikes, srcH: 4, srcW: 4, dstH: 2, dstW: 2 });
  assert.ok(closeArr(I, c.current));
});

test('inhibitory source flips the sign of the current', () => {
  const c = golden.connections.dense;
  const exc = M.simpleDendriticInput({ pre_spike: c.spikes, weights: c.weights, nDst: 3, inhibitory: false });
  const inh = M.simpleDendriticInput({ pre_spike: c.spikes, weights: c.weights, nDst: 3, inhibitory: true });
  assert.ok(exc.every((x, i) => close(x, -inh[i])), 'inhibitory current must be the negation');
});

test('dendritic inputs reject a mismatched weight length', () => {
  assert.throws(() => M.simpleDendriticInput({ pre_spike: [1, 0], weights: [1, 2], nDst: 3 }), /weights length/);
  assert.throws(() => M.one2oneDendriticInput({ pre_spike: [1, 0], weights: [1] }), /weights length/);
});

// --- learning rule edge cases ---

test('STDP: no activity gives zero weight change', () => {
  const dw = M.stdpDw({
    weights: [0.5, 0.5, 0.5, 0.5],
    pre_spike: [0, 0], post_spike: [0, 0], pre_trace: [0, 0], post_trace: [0, 0],
    a_plus: 0.01, a_minus: 0.002,
  });
  assert.ok(dw.every((x) => x === 0));
});

test('STDP: pre-before-post potentiates, post-before-pre depresses', () => {
  // pre trace high, post spikes now -> LTP
  const ltp = M.stdpDw({
    weights: [0.5], pre_spike: [0], post_spike: [1], pre_trace: [1], post_trace: [0],
    a_plus: 0.01, a_minus: 0.002,
  })[0];
  // pre spikes now, post trace high -> LTD
  const ltd = M.stdpDw({
    weights: [0.5], pre_spike: [1], post_spike: [0], pre_trace: [0], post_trace: [1],
    a_plus: 0.01, a_minus: 0.002,
  })[0];
  assert.ok(ltp > 0, 'pre-before-post should potentiate');
  assert.ok(ltd < 0, 'post-before-pre should depress');
});

test('STDP: hard_bound blocks learning at the weight bounds', () => {
  const atMax = M.stdpDw({
    weights: [1.0], pre_spike: [0], post_spike: [1], pre_trace: [1], post_trace: [0],
    a_plus: 0.01, a_minus: 0.002, w_min: 0, w_max: 1, positive_bound: 'hard_bound',
  })[0];
  assert.ok(atMax === 0, 'no potentiation allowed at w_max with hard_bound');
});

test('STDP: soft_bound scales the update by (w-w_min)(w_max-w)', () => {
  const dw = M.stdpDw({
    weights: [0.5], pre_spike: [0], post_spike: [1], pre_trace: [1], post_trace: [0],
    a_plus: 0.01, a_minus: 0.002, w_min: 0, w_max: 1, positive_bound: 'soft_bound',
  })[0];
  assert.ok(close(dw, 1 * 1 * 0.01 * 0.25), 'soft_bound factor (0.5)(0.5)=0.25');
});

test('STDP rejects an unknown bound name', () => {
  assert.throws(
    () => M.stdpDw({ weights: [0.5], pre_spike: [0], post_spike: [1], pre_trace: [1], post_trace: [0], a_plus: 1, a_minus: 1, positive_bound: 'bogus' }),
    /unknown bound/,
  );
});

test('iSTDP: alpha is 2*rho*tau_s/1000 when alpha is not given', () => {
  assert.ok(close(M.istdpAlpha({ rho: 0.05, tau_s: 10 }), 0.001));
  assert.ok(close(M.istdpAlpha({ rho: 0.05, alpha: 0.02, tau_s: 10 }), 0.02));
});

test('iSTDP: inhibitory sign flips the pre-spike term', () => {
  const inh = M.istdpDw({
    weights: [0.5], pre_spike: [1], post_spike: [0], pre_trace: [0], post_trace: [0.5],
    rho: 0.05, lr: 1e-5, is_inhibitory: true, tau_s: 10,
  })[0];
  const exc = M.istdpDw({
    weights: [0.5], pre_spike: [1], post_spike: [0], pre_trace: [0], post_trace: [0.5],
    rho: 0.05, lr: 1e-5, is_inhibitory: false, tau_s: 10,
  })[0];
  assert.ok(inh !== exc, 'inhibitory and excitatory signs must differ');
});

test('stepTrace rejects a non-positive tau_s', () => {
  assert.throws(() => M.stepTrace(0, 1, { tau_s: 0, dt: 1 }), /tau_s/);
});

test('dopamineStep rejects a non-positive tau_dopamine', () => {
  assert.throws(() => M.dopamineStep({ dopamine_concentration: 0, tau_dopamine: 0, payoff: 1 }), /tau_dopamine/);
});

test('lifStep: spikes and resets when v crosses threshold', () => {
  // v += ((v_rest - v) + R*I) * dt/tau = 0.9 + (0 - 0.9 + 5*0.5)*0.1 = 1.01 >= 1.0
  const r = M.lifStep({ v: 0.9, I: 0.5, R: 5, threshold: 1.0, tau: 10, v_reset: 0, v_rest: 0, dt: 1 });
  assert.ok(r.spike === true);
  assert.ok(close(r.v, 0));
  // below threshold: no spike, v integrates
  const r2 = M.lifStep({ v: 0.0, I: 0.1, R: 5, threshold: 1.0, tau: 10, v_reset: 0, v_rest: 0, dt: 1 });
  assert.ok(r2.spike === false);
  assert.ok(close(r2.v, 0.05));
});

test('axonGetSpike rejects an out-of-range delay', () => {
  assert.throws(() => M.axonGetSpike([1, 0], 2), /delay/);
});
