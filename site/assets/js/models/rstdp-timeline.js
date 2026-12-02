// Pure logic for the RSTDP plate's one-period timeline hero.
// No DOM. All time in ms. The model is stepped with dt = 1 ms (see
// models/plasticity.js); these functions only describe what to show. The
// simulation steps are identical regardless of playback.
//
// The hero shows one period of the delayed-reward protocol: the pre spike at
// the period start, the post spike `offset` ms later, and the reward
// `rewardDelay` ms after the post. The eligibility c is kicked at the post
// spike and decays with tau_c, so by the time the (delayed) dopamine arrives
// only part of it is left. The window runs from PRE_LEAD_MS before the pre
// spike to REWARD_TRAIL_MS after the reward, so the whole causal chain
// (pairing -> c decays -> delayed reward -> Δw) is visible in one window.

// How far before the pre spike the window starts.
export const PRE_LEAD_MS = 50;
// How far after the reward the window ends (to show the dopamine decay).
export const REWARD_TRAIL_MS = 150;

// The pre/post/reward times for the period whose pre spike is at `center`.
export function periodTimes(center, offset, rewardDelay) {
  const preT = center;
  const postT = center + offset;
  const rewardT = center + offset + rewardDelay;
  return { preT, postT, rewardT };
}

// The window start/end (model time) for the period whose pre spike is at
// `center`.
export function windowBounds(center, offset, rewardDelay) {
  const windowStart = center - PRE_LEAD_MS;
  const windowEnd = center + offset + rewardDelay + REWARD_TRAIL_MS;
  return { windowStart, windowEnd };
}

// The center (pre-spike time) of the period whose window is active at model
// time m. The period k has its pre spike at k*period; its window is
// [k*period - PRE_LEAD_MS, k*period + offset + rewardDelay + REWARD_TRAIL_MS].
// During the quiet gap after the window the most recent period stays active.
export function activePeriodCenter(m, { period } = {}) {
  return Math.floor((m + PRE_LEAD_MS) / period) * period;
}

// The hero timeline state: given model time t, the model history (an array of
// {t, w, c, dop, dwApplied} entries, one per step, history[i].t === i), and
// the period's parameters, return the window bounds, the spike/reward times,
// and the read-out at the reward.
//
// The read-out reports two things, both from the model:
//   stepDw — the weight change at the single reward step (c_left * dopPeak,
//     which is exactly dwApplied at that step, since dwApplied = c_new *
//     dopamine and c_left = c_new).
//   total  — the weight change over the period following the reward
//     (w(rewardT + period) - w(rewardT)). The weight actually changes on EVERY
//     step while dopamine decays (w += c * dopamine), so one reward changes w
//     by ~15x the single step; the total is that accumulated change. It is
//     running while dopamine decays and settles to the full value once
//     t >= rewardT + period.
// The read-out is null until the reward has happened.
export function rstdpTimelineState(t, history, { center, offset, rewardDelay, period } = {}) {
  if (!Array.isArray(history) || !history.length) return null;
  const { preT, postT, rewardT } = periodTimes(center, offset, rewardDelay);
  const { windowStart, windowEnd } = windowBounds(center, offset, rewardDelay);
  let readout = null;
  if (t >= rewardT && rewardT < history.length) {
    const r = history[rewardT];
    const cLeft = r.c;
    const dopPeak = r.dop;
    const stepDw = cLeft * dopPeak; // the weight change at the single reward step
    // the accumulated change from this reward: the weight change over
    // [rewardT, min(t, rewardT + period)]. Capped at the last available step
    // (history.length - 1) because in the plate history grows with t, so the
    // current weight is history[t - 1].w, not history[t].w.
    const totalEnd = period ? Math.min(t, rewardT + period, history.length - 1) : history.length - 1;
    const total = history[totalEnd].w - r.w;
    readout = { t: rewardT, cLeft, dopPeak, stepDw, total };
  }
  return { preT, postT, rewardT, windowStart, windowEnd, readout };
}

// Format a number to 4 significant digits, printing 0 without a sign when
// |x| < 5e-5 (so a tiny negative like -1e-6 shows as "0", not "-0.0000").
export function fmt4(x) {
  if (!Number.isFinite(x)) return String(x);
  if (Math.abs(x) < 5e-5) return '0';
  return x.toPrecision(4);
}
