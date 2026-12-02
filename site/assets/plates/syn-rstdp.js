// Plate: Reward-modulated STDP (SimpleRSTDP) with Dopamine and Payoff.
// Live mode: eligibility, dopamine and weight are stepped each frame.
// Protocol: one causal pairing every `period` ms; the reward (payoff) arrives
// `rewardDelay` ms AFTER the post spike. The eligibility trace c is kicked at
// the post spike and decays with tau_c, so the (delayed) dopamine converts only
// the c that is left into a weight change: longer delay -> smaller change, and
// delay >> tau_c -> no change. A negative payoff (punishment) makes dopamine
// negative, so the same eligibility weakens the synapse.
//
// Hero: a one-period timeline (like the STDP plate) — the pre/post spike lanes,
// the eligibility c curve, the dopamine curve, and the reward read-out
// ("c left x dopamine peak = Δw") all in one window, so the causal chain
// (pairing -> c decays -> delayed reward -> Δw) is visible at a glance. A
// whole-run weight plot shows the cumulative change over all pairings.
import * as M from '../js/models/plasticity.js';
import * as T from '../js/models/rstdp-timeline.js';
import * as A from '../js/anim.js';

export const meta = {
  id: 'syn-rstdp',
  title: 'Reward-modulated STDP',
  conex: ['SimpleRSTDP', 'Dopamine', 'Payoff'],
  source: 'conex/behaviors/synapses/learning.py',
};

export function mount(root, ui) {
  const { controls, figures, notes } = ui.layout(root);
  const state = {
    a_plus: 0.01, a_minus: 0.002, tau_c: 50, tau_s: 10, w0: 0.5,
    tau_dopamine: 20, period: 400, offset: 2, rewardDelay: 100, rewardSize: 1.0,
    w_min: 0, w_max: 1, bound: 'hard_bound',
  };
  const DT = 1; // ms per step

  ui.tryThis(figures, 'Try this: raise the <b>reward delay</b> and watch the weight change shrink — past about tau_c the reward arrives too late and the weight barely moves. Or hit <b>punishment (−1)</b> and watch the same causal pairing weaken instead of strengthen.');

  const hero = ui.hero(figures, { height: 350 });
  const weightPlot = ui.plot(figures, { height: 200, xLabel: 'time', xUnit: 's', yLabel: 'weight', yUnit: 'a.u.' });
  const dopPlot = ui.plot(figures, { height: 180, xLabel: 'time', xUnit: 'ms', yLabel: 'dopamine', yUnit: 'a.u.' });
  const eligPlot = ui.plot(figures, { height: 180, xLabel: 'time', xUnit: 'ms', yLabel: 'eligibility c', yUnit: 'a.u.' });

  let t = 0;
  let w = state.w0, c = 0, dop = 0, preT = 0, postT = 0;
  const hist = []; // every step since start: {t, w, c, dop, postS, dwApplied}

  function step() {
    const preS = t % state.period === 0 ? 1 : 0;
    const postS = t >= state.offset && (t - state.offset) % state.period === 0 ? 1 : 0;
    // the reward arrives rewardDelay ms after the post spike of the same pairing
    const rewardT = state.offset + state.rewardDelay;
    const payoff = (t >= rewardT && (t - rewardT) % state.period === 0) ? state.rewardSize : 0;
    dop = M.dopamineStep({ dopamine_concentration: dop, tau_dopamine: state.tau_dopamine, payoff });
    preT = M.stepTrace(preT, preS, { tau_s: state.tau_s, dt: DT });
    postT = M.stepTrace(postT, postS, { tau_s: state.tau_s, dt: DT });
    const dw = M.stdpDw({ weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT], a_plus: state.a_plus, a_minus: state.a_minus, w_min: state.w_min, w_max: state.w_max, positive_bound: state.bound, negative_bound: state.bound })[0];
    const s = M.rstdpStep({ c: [c], dw: [dw], tau_c: state.tau_c, dopamine_concentration: dop });
    c = s.c[0];
    const dwApplied = s.dwApplied[0];
    w += dwApplied;
    hist.push({ t, w, c, dop, postS, dwApplied });
    t += DT;
  }

  function reset() {
    t = 0; w = state.w0; c = 0; dop = 0; preT = 0; postT = 0;
    hist.length = 0;
  }

  // The one-period timeline state for the hero at the current model time.
  function timeline() {
    const center = T.activePeriodCenter(t, { period: state.period });
    return T.rstdpTimelineState(t, hist, { center, offset: state.offset, rewardDelay: state.rewardDelay, period: state.period });
  }

  // A light-background label box, top-left at (bx, by), clamped inside the hero.
  function labelBox(bx, by, lines, color, dim, muted) {
    const ctx = hero.ctx;
    ctx.font = '13px system-ui, sans-serif';
    const pad = 6, lh = 17;
    let wMax = 0;
    for (const ln of lines) wMax = Math.max(wMax, ctx.measureText(ln).width);
    const bw = wMax + pad * 2, bh = lines.length * lh + pad * 2;
    bx = Math.max(6, Math.min(hero.width - bw - 6, bx));
    by = Math.max(6, Math.min(hero.height - bh - 6, by));
    ctx.save();
    if (dim) ctx.globalAlpha = 0.45;
    ctx.fillStyle = ui.color('paper');
    ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(bx, by, bw, bh, 4) : ctx.rect(bx, by, bw, bh);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = color; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    lines.forEach((ln, i) => ctx.fillText(ln, bx + pad, by + pad + i * lh));
    ctx.restore();
  }

  function drawHero() {
    const ctx = hero.ctx, W = hero.width, H = hero.height;
    const c1 = ui.color('c1'), c2 = ui.color('c2'), c3 = ui.color('c3');
    const c4 = ui.color('c4'), c5 = ui.color('c5'), c6 = ui.color('c6');
    const ink = ui.color('ink'), muted = ui.color('muted');
    ctx.clearRect(0, 0, W, H);
    const tl = timeline();
    if (!tl) return;
    const { preT: preSpikeT, postT: postSpikeT, rewardT, windowStart, windowEnd, readout } = tl;
    const span = windowEnd - windowStart;
    const mL = 110, mR = 14;
    const sx = (tt) => mL + ((tt - windowStart) / span) * (W - mL - mR);
    const inWin = (tt) => tt >= windowStart && tt <= windowEnd;

    // lane geometry: line at y, curve band y+10 .. y+10+bandH
    const preY = 66, postY = 138, cY = 200, dopY = 258, bandH = 34;
    const bandTop = (y) => y + 10, bandBot = (y) => y + 10 + bandH;

    // --- cumulative readout (top): w and Δw since start ---
    const dwTotal = w - state.w0;
    const cumLabel = `w = ${T.fmt4(w)}   Δw since start = ${dwTotal >= 0 ? '+' : ''}${T.fmt4(dwTotal)}`;
    ctx.fillStyle = ink; ctx.font = '13px system-ui, sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(cumLabel, ui.fitText(ctx, cumLabel, mL, W, 'left'), 8);

    // --- neuron circles + synapse in the left margin (out of the time axis) ---
    const cx = 40, r = 9;
    const sw = A.stdpSynapsePx(w, state.w_min, state.w_max);
    const wFrac = state.w_max > state.w_min ? (w - state.w_min) / (state.w_max - state.w_min) : 0.5;
    ctx.save();
    ctx.globalAlpha = 0.35 + 0.65 * Math.max(0, Math.min(1, wFrac));
    ctx.fillStyle = c3;
    ctx.fillRect(cx - sw / 2, preY, sw, postY - preY);
    ctx.restore();
    for (const [y, color, name] of [[preY, c1, 'pre'], [postY, c2, 'post']]) {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(cx, y, r, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = ink; ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.fillText(name, cx + r + 5, y);
    }
    ctx.fillStyle = ink; ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(`w = ${T.fmt4(w)}`, cx, postY + r + 6);
    // the Δw pop next to the synapse at the reward (c5 potentiate, c6 depress);
    // shows the total from this reward (the accumulated change, not one step)
    if (readout) {
      const popAge = t - readout.t;
      if (popAge < 40) {
        ctx.fillStyle = readout.total >= 0 ? c5 : c6;
        ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        ctx.fillText(`${readout.total >= 0 ? '+' : ''}${T.fmt4(readout.total)}`, cx, preY - r - 4);
      }
    }

    // --- curves: real model values, up to the cursor ---
    const i0 = Math.max(0, Math.ceil(windowStart));
    const i1 = Math.min(hist.length - 1, Math.floor(Math.min(windowEnd, t)));
    // a curve band: baseline at y (value 0), value v mapped into [bandTop, bandBot]
    const curve = (y, color, key, vMin, vMax) => {
      ctx.strokeStyle = muted; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(mL, y); ctx.lineTo(W - mR, y); ctx.stroke();
      if (i1 >= i0) {
        ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.9;
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) {
          const r = hist[i];
          const x = sx(r.t);
          const a = vMax > vMin ? (r[key] - vMin) / (vMax - vMin) : 0;
          const yy = bandBot(y) - Math.max(0, Math.min(1, a)) * bandH;
          i === i0 ? ctx.moveTo(x, yy) : ctx.lineTo(x, yy);
        }
        ctx.stroke(); ctx.globalAlpha = 1;
      }
    };
    // eligibility c (always >= 0 here) and dopamine (symmetric around 0)
    let cMax = 1e-6, dopMax = 1e-6, dopMin = 0;
    for (let i = i0; i <= i1; i++) {
      cMax = Math.max(cMax, hist[i].c);
      dopMax = Math.max(dopMax, Math.abs(hist[i].dop));
      dopMin = Math.min(dopMin, hist[i].dop);
    }
    curve(cY, c3, 'c', 0, cMax);
    // dopamine: map [-dopMax, dopMax] into the band (0 at the middle)
    ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(mL, dopY); ctx.lineTo(W - mR, dopY); ctx.stroke();
    if (i1 >= i0) {
      ctx.strokeStyle = dopMin < 0 ? c6 : c4; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.9;
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) {
        const r = hist[i];
        const x = sx(r.t);
        const a = dopMax > 0 ? (r.dop + dopMax) / (2 * dopMax) : 0.5;
        const yy = bandBot(dopY) - Math.max(0, Math.min(1, a)) * bandH;
        i === i0 ? ctx.moveTo(x, yy) : ctx.lineTo(x, yy);
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    }
    // --- shade the area under the dopamine curve from the reward onward: the
    // weight change accumulates (w += c * dopamine) on every step while both
    // are non-zero, so the shaded area grows as the pulse is revealed ---
    if (readout && i1 >= i0) {
      const dopZeroY = bandBot(dopY) - 0.5 * bandH; // dopamine = 0 is the band middle
      const s0 = Math.max(i0, Math.ceil(rewardT));
      if (i1 >= s0) {
        ctx.save();
        ctx.globalAlpha = 0.18;
        ctx.fillStyle = dopMin < 0 ? c6 : c4;
        ctx.beginPath();
        ctx.moveTo(sx(hist[s0].t), dopZeroY);
        for (let i = s0; i <= i1; i++) {
          const r = hist[i];
          const a = dopMax > 0 ? (r.dop + dopMax) / (2 * dopMax) : 0.5;
          ctx.lineTo(sx(r.t), bandBot(dopY) - Math.max(0, Math.min(1, a)) * bandH);
        }
        ctx.lineTo(sx(hist[i1].t), dopZeroY);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    }
    // lane labels in the left margin
    ctx.fillStyle = muted; ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText('eligibility c', 4, cY);
    ctx.fillText('dopamine', 4, dopY);

    // --- spike ticks on the pre/post lanes ---
    const tick = (spikeT, y, color) => {
      if (!inWin(spikeT) || t < spikeT) return;
      const x = sx(spikeT);
      ctx.strokeStyle = color; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(x, y - 16); ctx.lineTo(x, bandBot(y)); ctx.stroke();
    };
    tick(preSpikeT, preY, c1);
    tick(postSpikeT, postY, c2);

    // --- pairing marker: label the pre/post spikes that kick the eligibility ---
    if (inWin(preSpikeT) && t >= preSpikeT) {
      const px = sx(preSpikeT);
      ctx.fillStyle = muted; ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ctx.fillText('pairing', Math.max(mL, Math.min(W - mR, px)), preY - 30);
    }

    // --- reward marker: dashed vertical line + "reward" label ---
    if (inWin(rewardT)) {
      const rx = sx(rewardT);
      ctx.save();
      ctx.setLineDash([4, 3]); ctx.strokeStyle = state.rewardSize < 0 ? c6 : c4; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(rx, preY - 16); ctx.lineTo(rx, bandBot(dopY)); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = state.rewardSize < 0 ? c6 : c4; ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ctx.fillText(`reward (${state.rewardDelay} ms)`, Math.max(mL, Math.min(W - mR, rx)), preY - 30);
    }

    // --- reward read-out: dot on the c curve + box with the real numbers ---
    const drawReadout = (ro, dim) => {
      if (!ro || !inWin(ro.t)) return;
      const rx = sx(ro.t);
      const a = cMax > 0 ? ro.cLeft / cMax : 0;
      const ry = bandBot(cY) - Math.max(0, Math.min(1, a)) * bandH;
      ctx.save();
      if (dim) ctx.globalAlpha = 0.45;
      ctx.setLineDash([4, 3]); ctx.strokeStyle = ink; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(rx, preY - 16); ctx.lineTo(rx, bandBot(dopY)); ctx.stroke();
      ctx.fillStyle = c3;
      ctx.beginPath(); ctx.arc(rx, ry, 4, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      const l1 = `at the reward: c left ${T.fmt4(ro.cLeft)} × dopamine ${T.fmt4(ro.dopPeak)}`;
      const l2 = `→ ${ro.stepDw >= 0 ? '+' : ''}${T.fmt4(ro.stepDw)} this step`;
      const l3 = `total from this reward: ${ro.total >= 0 ? '+' : ''}${T.fmt4(ro.total)}`;
      labelBox(W - mR - 250, 34, [l1, l2, l3], ink, dim, muted);
    };
    if (readout) drawReadout(readout, false);

    // --- x-axis: model time in the window ---
    ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(mL, bandBot(dopY) + 10); ctx.lineTo(W - mR, bandBot(dopY) + 10); ctx.stroke();
    ctx.fillStyle = muted; ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let d = Math.ceil(windowStart / 50) * 50; d <= windowEnd; d += 50) {
      if (!inWin(d)) continue;
      ctx.beginPath(); ctx.moveTo(sx(d), bandBot(dopY) + 10); ctx.lineTo(sx(d), bandBot(dopY) + 14); ctx.stroke();
      ctx.fillText(String(d), sx(d), bandBot(dopY) + 16);
    }
    ctx.fillText('time (ms)', ui.fitText(ctx, 'time (ms)', (mL + W - mR) / 2, W, 'center'), bandBot(dopY) + 34);

    // --- live dopamine readout (top-right, above the read-out box); fmt4
    // prints 0 without a sign when |x| < 5e-5, so a tiny negative never shows
    // as "-0.0000". Only on wide layouts: at narrow widths it would collide
    // with the cumulative label, and the value is still in the read-out box
    // and the detail plot. ---
    if (W >= 500) {
      const last = hist.length ? hist[hist.length - 1] : { dop: 0 };
      ctx.fillStyle = last.dop < 0 ? c6 : c4; ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'right'; ctx.textBaseline = 'top';
      ctx.fillText(`dopamine = ${T.fmt4(last.dop)}`, W - mR, 8);
    }
  }

  function drawPlots() {
    if (!hist.length) return;
    const tl = timeline();
    const windowStart = tl ? tl.windowStart : t - state.period;
    const windowEnd = tl ? tl.windowEnd : t;
    // the three detail plots share the hero's one-period x-window so they line up
    const ring = hist.filter((r) => r.t >= windowStart && r.t <= windowEnd);
    if (!ring.length) return;
    const xs = ring.map((r) => r.t);
    let dopMax = 1e-6, dopMin = 0; for (const r of ring) { dopMax = Math.max(dopMax, Math.abs(r.dop)); dopMin = Math.min(dopMin, r.dop); }
    const dopRange = dopMin < 0 ? [-dopMax, dopMax] : [0, dopMax];
    dopPlot.draw([{ x: xs, y: ring.map((r) => r.dop), label: 'dopamine', color: dopMin < 0 ? 'c6' : 'c4' }], { xRange: [windowStart, windowEnd], yRange: dopRange, hlines: dopMin < 0 ? [{ y: 0, label: '' }] : [] });
    let cMin = 0, cMax = 1e-6; for (const r of ring) { cMin = Math.min(cMin, r.c); cMax = Math.max(cMax, r.c); }
    eligPlot.draw([{ x: xs, y: ring.map((r) => r.c), label: 'eligibility c', color: 'c3' }], { xRange: [windowStart, windowEnd], yRange: [cMin, cMax] });
    // whole-run weight on its own axis (x in s), with w0 and the bounds. No
    // legend: the y-axis is already labelled "weight (a.u.)", and a top-left
    // legend would overlap the w_max hline label.
    const runX = hist.map((r) => r.t / 1000);
    const runY = hist.map((r) => r.w);
    let rMin = Math.min(state.w0, state.w_min, ...runY), rMax = Math.max(state.w0, state.w_max, ...runY);
    const rPad = Math.max(0.002, (rMax - rMin) * 0.15);
    weightPlot.draw([{ x: runX, y: runY, label: '', color: 'c1' }], { xRange: [0, Math.max(0.5, t / 1000)], yRange: [rMin - rPad, rMax + rPad], hlines: [{ y: state.w0, label: 'w0' }, { y: state.w_min, label: 'w_min' }, { y: state.w_max, label: 'w_max' }] });
  }

  // Punishment-aware narration: the base rstdpNarration only knows positive
  // dopamine, so the negative-payoff cases are handled here.
  function narration(last) {
    if (last.punish && last.postS) return 'post fires in the window with a negative payoff: dopamine goes negative, the pairing is unlearned';
    if (last.dop < -1e-6) return 'negative dopamine present: weight += eligibility * (negative dopamine) weakens the synapse';
    if (last.dop > 1e-6) return 'delayed dopamine arrives: it converts the eligibility left over into a weight change';
    return 'eligibility trace decays (tau_c); waiting for the delayed reward';
  }

  function onFrame() {
    drawHero();
    drawPlots();
    const last = hist.length ? hist[hist.length - 1] : { postS: 0, dop: 0, punish: false };
    hero.narration(narration(last));
  }

  // fill one period so the figures are not empty before the first frame
  for (let i = 0; i < state.period / DT; i++) step();
  onFrame();

  const sec = ui.section(controls, 'RSTDP rule');
  ui.slider(sec, { key: 'a_plus', label: 'a_plus', unit: 'a.u.', min: 0, max: 0.05, step: 0.001, value: state.a_plus, onInput: (v) => { state.a_plus = v; } });
  ui.slider(sec, { key: 'a_minus', label: 'a_minus', unit: 'a.u.', min: 0, max: 0.05, step: 0.001, value: state.a_minus, onInput: (v) => { state.a_minus = v; } });
  ui.slider(sec, { key: 'tau_c', label: 'tau_c (eligibility)', unit: 'ms', min: 1, max: 200, step: 1, value: state.tau_c, onInput: (v) => { state.tau_c = v; } });
  ui.slider(sec, { key: 'tau_dopamine', label: 'tau_dopamine', unit: 'ms', min: 1, max: 100, step: 1, value: state.tau_dopamine, onInput: (v) => { state.tau_dopamine = v; } });
  ui.slider(sec, { key: 'offset', label: 'post delay after pre', unit: 'ms', min: 0, max: 40, step: 1, value: state.offset, onInput: (v) => { state.offset = v; } });
  ui.slider(sec, { key: 'rewardDelay', label: 'reward delay (after post)', unit: 'ms', min: 0, max: 300, step: 5, value: state.rewardDelay, onInput: (v) => { state.rewardDelay = v; } });
  const rewardSlider = ui.slider(sec, { key: 'rewardSize', label: 'reward (payoff)', unit: 'a.u.', min: -3, max: 3, step: 0.1, value: state.rewardSize, onInput: (v) => { state.rewardSize = v; } });
  const hint = document.createElement('div');
  hint.className = 'ui-hint';
  hint.style.cssText = 'font-size:0.8rem;color:var(--muted);margin:-0.2rem 0 0.3rem;';
  hint.textContent = 'negative = punishment';
  sec.appendChild(hint);
  // quick presets: the slider stays the source of truth, so set its value and
  // keep the shared link in sync
  const setReward = (v) => {
    state.rewardSize = v;
    rewardSlider.set(v);
    const parts = location.hash.replace(/^#/, '').split('&').filter((p) => p && p.split('=')[0] !== 'rewardSize');
    parts.push(`rewardSize=${v}`);
    history.replaceState(null, '', '#' + parts.join('&'));
  };
  ui.button(sec, { label: 'reward (+1)', onClick: () => setReward(1) });
  ui.button(sec, { label: 'punishment (−1)', onClick: () => setReward(-1) });
  ui.slider(sec, { key: 'w0', label: 'w0 (initial weight)', unit: 'a.u.', min: 0, max: 1, step: 0.05, value: state.w0, onInput: (v) => { state.w0 = v; liveHandle && liveHandle.reset(); } });

  let liveHandle = null;
  liveHandle = ui.live(controls, {
    dt: DT, unit: 'ms', modelPerSecond: 200, windowSize: state.period,
    step, reset, onFrame,
  });

  hero.onResize(onFrame);
  ui.onTheme(onFrame);

  ui.note(notes, `Reward-modulated STDP (RSTDP) splits learning into two stages. First, an <b>eligibility trace</b> <var>c</var> records recent STDP activity and decays with time constant tau_c. Second, the weight only changes when a <b>dopamine</b> signal (driven by a <b>payoff</b>/reward) is present: <var>dw</var> = <var>c</var> · dopamine. The hero is a one-period timeline: the pre and post spikes, the eligibility c curve, the dopamine curve, and the reward all in one window. The reward arrives <b>delayed</b> — <var>rewardDelay</var> ms after the post spike — so the eligibility has already decayed by the time the dopamine arrives. The weight change is set by how much <var>c</var> is left: a longer delay gives a smaller change, and a delay much larger than tau_c gives almost none. A negative payoff (punishment) makes dopamine negative, so the same eligibility now weakens the synapse: the causal pairing is unlearned. The weight is kept in [w_min, w_max] by a hard bound.`);
  ui.equation(notes, `<var>c</var> += −<var>c</var>/tau_c + <var>stdp_dw</var>; &nbsp; <var>w</var> += <var>c</var> · dopamine; &nbsp; dopamine += −dopamine/tau_dopamine + payoff`);
  ui.note(notes, `All quantities are dimensionless (a.u.); time is in ms. The pairing repeats every ${state.period} ms and the reward is delivered ${state.rewardDelay} ms after the post spike, so dopamine (tau_dopamine = ${state.tau_dopamine} ms) returns to ~0 between rewards. The per-pairing change is small (a_plus = ${state.a_plus}), so the whole-run weight plot below shows the cumulative change over all pairings. ML analogy: reinforcement learning, where a reward (dopamine / TD error) scales a stored eligibility (policy gradient). The analogy breaks because eligibility here is a decaying trace of spike timing, not a full policy gradient.`);
  ui.code(notes, () => `from conex import SimpleRSTDP, Dopamine, Payoff, PreTrace, PostTrace
SimpleRSTDP(a_plus=${state.a_plus}, a_minus=${state.a_minus}, tau_c=${state.tau_c},
            w_min=${state.w_min}, w_max=${state.w_max},
            positive_bound="${state.bound}", negative_bound="${state.bound}")
Dopamine(tau_dopamine=${state.tau_dopamine})
Payoff(initial_payoff=0.0)  # set network.payoff = ${state.rewardSize} ${state.rewardDelay} ms after the post spike`);
  return { destroy() { if (liveHandle) liveHandle.pause(); } };
}
