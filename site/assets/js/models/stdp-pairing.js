// Pure logic for the STDP plate's pairing-timeline hero and its playback.
// No DOM. All time in ms. The model is stepped with dt = 1 ms (see
// models/plasticity.js); these functions only describe what to show and how
// fast to step. The simulation steps are identical regardless of playback.

import { stepTrace, stdpDw } from './plasticity.js';

// The hero shows a window of ±60 ms around each pairing's pre spike.
export const PAIR_WINDOW_MS = 60;
// The quiet gap between the end of one window and the start of the next.
// With a 200 ms period and a 120 ms window the gap is 80 ms.
export const PAIR_GAP_MS = 80;

// Playback rates at speed 1x: the 120 ms window plays in 1.8 s of real time,
// the 80 ms gap in 0.1 s. Only the playback rate changes; the simulation
// steps (dt = 1 ms) are identical.
export const WINDOW_REAL_SECONDS = 1.8;
export const GAP_REAL_SECONDS = 0.1;

// The pre-spike center of the pairing shown in playback cycle k. Cycle 0 shows
// the pairing with pre at PERIOD (the t=0 pairing is skipped so the first
// window is fully populated by the pre-roll).
export function pairingCenterAtCycle(k, period) {
  return (k + 1) * period;
}

// The pre-spike center of the pairing whose window is active at model time m.
// The first window starts at model time PERIOD - PAIR_WINDOW_MS.
export function activePairingCenter(m, { period = 200, windowMs = PAIR_WINDOW_MS } = {}) {
  const firstWindowStart = period - windowMs;
  const k = Math.floor((m - firstWindowStart) / period);
  return (Math.max(0, k) + 1) * period;
}

// Map real playback time (ms) to model time (ms). The mapping is continuous and
// strictly increasing, so no simulation step is skipped or repeated. Each cycle
// plays the 120 ms window slowly, then fast-forwards the 80 ms gap.
export function modelTimeFromReal(realMs, { period = 200, windowMs = PAIR_WINDOW_MS, windowRealMs = WINDOW_REAL_SECONDS * 1000, gapRealMs = GAP_REAL_SECONDS * 1000 } = {}) {
  if (!Number.isFinite(realMs) || realMs < 0) return 0;
  const firstWindowStart = period - windowMs; // 140
  const gapMs = period - 2 * windowMs; // 80
  const cycleReal = windowRealMs + gapRealMs;
  const k = Math.floor(realMs / cycleReal);
  const r = realMs - k * cycleReal;
  if (r <= windowRealMs) {
    return firstWindowStart + k * period + (r / windowRealMs) * (2 * windowMs);
  }
  return firstWindowStart + k * period + 2 * windowMs + ((r - windowRealMs) / gapRealMs) * gapMs;
}

// 'window' while the slow window is playing, 'gap' while fast-forwarding.
export function playbackPhase(realMs, { windowRealMs = WINDOW_REAL_SECONDS * 1000, gapRealMs = GAP_REAL_SECONDS * 1000 } = {}) {
  if (!Number.isFinite(realMs) || realMs < 0) return 'window';
  const cycleReal = windowRealMs + gapRealMs;
  return (realMs % cycleReal) <= windowRealMs ? 'window' : 'gap';
}

// The "Sweep Δt" offsets: -40 to +40 ms in 5 ms steps (the classic Bi & Poo
// 1998 experiment). Pairing k uses offset SWEEP_OFFSETS[k mod length].
export const SWEEP_OFFSETS = Array.from({ length: 17 }, (_, i) => -40 + i * 5);

// The offset for pairing k in sweep mode (wraps for k beyond one sweep).
export function sweepOffsetAt(k) {
  return SWEEP_OFFSETS[((k % SWEEP_OFFSETS.length) + SWEEP_OFFSETS.length) % SWEEP_OFFSETS.length];
}

// The read-out at a pairing's second spike: the firing spike reads the OTHER
// neuron's trace, and dw is the model's actual weight change for that step.
// Returns null when the second spike has not happened yet.
export function readoutAt(history, secondSpikeT) {
  if (!Array.isArray(history) || secondSpikeT < 0 || secondSpikeT >= history.length) return null;
  const r = history[secondSpikeT];
  if (r.postS && !r.preS) return { t: secondSpikeT, kind: 'post', trace: r.preT, dw: r.dw };
  if (r.preS && !r.postS) return { t: secondSpikeT, kind: 'pre', trace: r.postT, dw: r.dw };
  if (r.preS && r.postS) return { t: secondSpikeT, kind: 'both', trace: r.preT, dw: r.dw };
  return null;
}

// The pairing-timeline state: given model time t, the model history (an array
// of {t, preT, postT, w, preS, postS, dw} entries, one per step, history[i].t
// === i), the pairing's pre-spike center, and its offset, return the ticks,
// the dt label, and the read-out point.
export function pairingTimelineState(t, history, { center, offset, windowMs = PAIR_WINDOW_MS } = {}) {
  if (!Array.isArray(history) || !history.length) return null;
  const preT = center;
  const postT = center + offset;
  const dt = offset;
  const windowStart = center - windowMs;
  const windowEnd = center + windowMs;
  const secondSpikeT = center + Math.max(0, offset);
  const readout = t >= secondSpikeT ? readoutAt(history, secondSpikeT) : null;
  return { preT, postT, dt, windowStart, windowEnd, readout };
}

// The trace at time `steps` after a single spike at t=0 (the real model trace).
function traceAfterSpike(steps, { tau_s, dt = 1 } = {}) {
  let tr = 0;
  for (let t = 0; t <= steps; t++) tr = stepTrace(tr, t === 0 ? 1 : 0, { tau_s, dt });
  return tr;
}

// The analytic window: the Δw for one isolated pairing at offset d. d > 0:
// the post spike reads the pre trace (potentiation); d < 0: the pre spike reads
// the post trace (depression); d = 0: both spikes coincide, so both terms apply.
export function analyticDwAtOffset(d, { a_plus, a_minus, tau_s, dt = 1 } = {}) {
  if (d === 0) return traceAfterSpike(0, { tau_s, dt }) * (a_plus - a_minus);
  return d > 0 ? traceAfterSpike(d, { tau_s, dt }) * a_plus : -traceAfterSpike(-d, { tau_s, dt }) * a_minus;
}

// The measured Δw for one isolated pairing at offset d, stepped with the real
// model (pre at t=0, post at t=d for d>0; post at t=0, pre at t=-d for d<0).
// Returns the weight change at the second spike.
export function measuredDwForOffset(d, { a_plus, a_minus, tau_s, dt = 1, w0 = 0.5, w_min = 0, w_max = 1, bound = 'no_bound' } = {}) {
  const tPre = d >= 0 ? 0 : -d;
  const tPost = d >= 0 ? d : 0;
  const steps = Math.max(tPre, tPost) + 1;
  let w = w0, preT = 0, postT = 0, dw = 0;
  for (let t = 0; t < steps; t++) {
    const preS = t === tPre ? 1 : 0;
    const postS = t === tPost ? 1 : 0;
    preT = stepTrace(preT, preS, { tau_s, dt });
    postT = stepTrace(postT, postS, { tau_s, dt });
    dw = stdpDw({
      weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT],
      a_plus, a_minus, w_min, w_max, positive_bound: bound, negative_bound: bound,
    })[0];
    w += dw;
  }
  return dw;
}

// Format a number to 4 significant digits.
export function fmt4(x) {
  if (!Number.isFinite(x)) return String(x);
  if (x === 0) return '0';
  return x.toPrecision(4);
}

// The narration line under the hero, driven by the pairing's dt and the
// read-out trace value.
export function pairingNarration({ dt, readout }) {
  if (readout) {
    const big = Math.abs(readout.trace) > 0.1;
    if (dt > 0) return big
      ? 'pre fires first → when post fires it finds pre\'s trace still high → strengthen'
      : 'spikes far apart → traces have decayed → almost no change';
    if (dt < 0) return big
      ? 'post fires first → when pre fires it finds post\'s trace → weaken'
      : 'spikes far apart → traces have decayed → almost no change';
    return 'spikes together → both terms apply';
  }
  if (dt > 0) return 'pre fires first: pre\'s trace is decaying; post will read it';
  if (dt < 0) return 'post fires first: post\'s trace is decaying; pre will read it';
  return 'waiting for the next pairing';
}
