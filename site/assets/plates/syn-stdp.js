// Plate: Spike-timing dependent plasticity (SimpleSTDP).
// Live mode: the model is stepped each frame like an oscilloscope.
// Hero: a "pairing timeline" — two lanes (pre top, post bottom) over a
// ±60 ms window around the current pairing, a moving time cursor, a spike
// tick on each lane, each neuron's real trace drawn under its lane, an
// explicit Δt double-arrow, the read-out point (a spike reads the OTHER
// neuron's trace) with the real numbers, and a synapse bar whose thickness
// and opacity follow the weight. The quiet gap between pairings is
// fast-forwarded. A "Sweep Δt" toggle builds the STDP window from measured
// Δw dots (the classic Bi & Poo 1998 experiment).
import * as M from '../js/models/plasticity.js';
import * as P from '../js/models/stdp-pairing.js';
import * as A from '../js/anim.js';

export const meta = {
  id: 'syn-stdp',
  title: 'Spike-timing dependent plasticity',
  conex: ['SimpleSTDP', 'PreTrace', 'PostTrace'],
  source: 'conex/behaviors/synapses/learning.py',
};

export function mount(root, ui) {
  const { controls, figures, notes } = ui.layout(root);
  const state = {
    a_plus: 0.01, a_minus: 0.0105, tau_s: 10,
    w_min: 0, w_max: 1, w0: 0.5, bound: 'no_bound', offset: 10, window: 60,
    sweep: false,
  };
  const DT = 1; // ms of model time per step
  const PERIOD = 200; // ms between pairings, >> tau_s, so each pairing is isolated
  const WIN = P.PAIR_WINDOW_MS; // ±60 ms window around each pairing
  const PRE_ROLL = PERIOD - WIN; // pre-roll to the first window start (140 ms)

  ui.tryThis(figures, 'Try this: change the post offset and watch the weight rise (pre first) or fall (post first). Turn on <b>Sweep Δt</b> to build the STDP window from measured Δw dots.');

  const hero = ui.hero(figures, { height: 300 });
  const tracePlot = ui.plot(figures, { height: 200, xLabel: 'time', xUnit: 'ms', yLabel: 'trace', yUnit: 'a.u.' });
  const weightPlot = ui.plot(figures, { height: 160, xLabel: 'time', xUnit: 's', yLabel: 'weight', yUnit: 'a.u.' });
  const windowPlot = ui.plot(figures, { height: 200, xLabel: 'delta t', xUnit: 'ms', yLabel: 'dw', yUnit: 'a.u.' });

  // Live model state (one dt per step). hist[i].t === i (stepped from t=0).
  let t = 0;
  let preT = 0, postT = 0, w = state.w0;
  const hist = []; // every step since start: {t, preT, postT, w, preS, postS, dw}
  let windowBase = null; // [[deltaT, unbounded dw], ...]
  let sweepDots = []; // [{dt, dw}] measured in sweep mode
  let ff = false; // fast-forwarding through the quiet gap

  function computeWindowBase() {
    const maxT = 60;
    windowBase = [];
    for (let d = -maxT; d <= maxT; d++) {
      windowBase.push([d, P.analyticDwAtOffset(d, { a_plus: state.a_plus, a_minus: state.a_minus, tau_s: state.tau_s, dt: DT })]);
    }
  }

  // In sweep mode the post spike of pairing j (pre at j*PERIOD) is at
  // j*PERIOD + sweepOffsetAt(j). Return the pre/post spikes at model time t and
  // the offset of the pairing whose SECOND spike (the one that reads the other
  // trace) lands at t, or null.
  function sweepSpikesAt(t) {
    const preS = t % PERIOD === 0 ? 1 : 0;
    let postS = 0, secondOffset = null;
    for (let j = Math.floor((t - 40) / PERIOD); j <= Math.floor((t + 40) / PERIOD); j++) {
      if (j < 0) continue;
      const off = P.sweepOffsetAt(j);
      if (j * PERIOD + off === t) postS = 1;
      if (j * PERIOD + Math.max(0, off) === t) secondOffset = off;
    }
    return { preS, postS, secondOffset };
  }

  function step() {
    let preS, postS, secondOffset = null;
    if (state.sweep) {
      const s = sweepSpikesAt(t);
      preS = s.preS; postS = s.postS; secondOffset = s.secondOffset;
    } else {
      const s = M.stdpPairingSpikes(t, { period: PERIOD, offset: state.offset });
      preS = s.pre; postS = s.post;
    }
    preT = M.stepTrace(preT, preS, { tau_s: state.tau_s, dt: DT });
    postT = M.stepTrace(postT, postS, { tau_s: state.tau_s, dt: DT });
    const dw = M.stdpDw({
      weights: [w], pre_spike: [preS], post_spike: [postS], pre_trace: [preT], post_trace: [postT],
      a_plus: state.a_plus, a_minus: state.a_minus, w_min: state.w_min, w_max: state.w_max,
      positive_bound: state.bound, negative_bound: state.bound,
    })[0];
    w += dw;
    hist.push({ t, preT, postT, w, preS, postS, dw });
    // In sweep mode the second spike's dw is the measured Δw for that offset.
    if (state.sweep && secondOffset !== null && Math.abs(dw) > 1e-6) sweepDots.push({ dt: secondOffset, dw });
    t += DT;
  }

  function reset() {
    t = 0; preT = 0; postT = 0; w = state.w0; hist.length = 0; sweepDots.length = 0;
  }

  // Advance the model to the model time that corresponds to real playback time
  // rt (ms). modelTimeFromReal is continuous and strictly increasing, so the
  // slow window and the fast-forwarded gap never skip or repeat a step.
  function advanceTo(rt) {
    const target = Math.floor(P.modelTimeFromReal(rt, { period: PERIOD }));
    while (t < target) step();
  }

  // The pairing timeline state for the hero at the current model time.
  function timeline() {
    const center = P.activePairingCenter(t, { period: PERIOD, windowMs: WIN });
    const j = center / PERIOD; // pairing index (pre at j*PERIOD)
    const off = state.sweep ? P.sweepOffsetAt(j) : state.offset;
    return P.pairingTimelineState(t, hist, { center, offset: off, windowMs: WIN });
  }

  // A two-line label in a light background box, top-left at (bx, by).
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
    const c4 = ui.color('c4'), c5 = ui.color('c5');
    const ink = ui.color('ink'), muted = ui.color('muted');
    ctx.clearRect(0, 0, W, H);
    const tl = timeline();
    if (!tl) return;
    const { preT: preSpikeT, postT: postSpikeT, dt, windowStart, windowEnd, readout } = tl;
    const span = windowEnd - windowStart;
    // left margin holds the neuron circles + synapse; the time axis starts after it
    const mL = 110, mR = 14;
    const sx = (tt) => mL + ((tt - windowStart) / span) * (W - mL - mR);
    const inWin = (tt) => tt >= windowStart && tt <= windowEnd;

    // lane geometry: line at y, trace band y+10 .. y+10+traceH
    const preY = 70, postY = 150, traceH = 40;
    const traceTop = (y) => y + 10, traceBot = (y) => y + 10 + traceH;
    // the read-out box position: top-right when wide, at the bottom of the hero
    // (below the axis) when narrow, where there is room for it
    const narrow = W < 500;
    const roBoxX = narrow ? mL : W - mR - 250;
    const roBoxY = narrow ? hero.height - 52 : 34;

    // --- cumulative readout (top); one line, smaller font when narrow ---
    const dwTotal = w - state.w0;
    const cumLabel = `w = ${P.fmt4(w)}   Δw since start = ${dwTotal >= 0 ? '+' : ''}${P.fmt4(dwTotal)}`;
    ctx.fillStyle = ink; ctx.font = narrow ? '11px system-ui, sans-serif' : '13px system-ui, sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(cumLabel, ui.fitText(ctx, cumLabel, mL, W, 'left'), 8);

    // --- fast-forward label while skipping the quiet gap ---
    if (ff) {
      ctx.fillStyle = muted; ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'right'; ctx.textBaseline = 'top';
      ctx.fillText('fast-forward ⏩', W - mR, 8);
    }

    // --- neuron circles + synapse in the left margin (out of the time axis) ---
    const cx = 40, r = 9;
    const sw = A.stdpSynapsePx(w, state.w_min, state.w_max);
    const wFrac = state.w_max > state.w_min ? (w - state.w_min) / (state.w_max - state.w_min) : 0.5;
    // synapse line between the circles: thickness + opacity follow w
    ctx.save();
    ctx.globalAlpha = 0.35 + 0.65 * Math.max(0, Math.min(1, wFrac));
    ctx.fillStyle = c3;
    ctx.fillRect(cx - sw / 2, preY, sw, postY - preY);
    ctx.restore();
    // circles
    for (const [y, color, name] of [[preY, c1, 'pre'], [postY, c2, 'post']]) {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(cx, y, r, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = ink; ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.fillText(name, cx + r + 5, y);
    }
    // "w = …" next to the synapse (4 s.f.)
    ctx.fillStyle = ink; ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(`w = ${P.fmt4(w)}`, cx, postY + r + 6);
    // the Δw pop next to the synapse (c5 potentiate, c4 depress)
    if (readout) {
      const popAge = t - readout.t;
      if (popAge < 40) {
        ctx.fillStyle = readout.dw >= 0 ? c5 : c4;
        ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        ctx.fillText(`${readout.dw >= 0 ? '+' : ''}${P.fmt4(readout.dw)}`, cx, preY - r - 4);
      }
    }

    // --- lanes + traces (real model values, up to the cursor) ---
    const i0 = Math.max(0, Math.ceil(windowStart));
    const i1 = Math.min(hist.length - 1, Math.floor(Math.min(windowEnd, t)));
    const lane = (y, color, traceKey) => {
      ctx.strokeStyle = muted; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(mL, y); ctx.lineTo(W - mR, y); ctx.stroke();
      if (i1 >= i0) {
        ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.85;
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) {
          const r = hist[i];
          const x = sx(r.t), yy = traceTop(y) + (1 - r[traceKey]) * traceH;
          i === i0 ? ctx.moveTo(x, yy) : ctx.lineTo(x, yy);
        }
        ctx.stroke(); ctx.globalAlpha = 1;
      }
    };
    lane(preY, c1, 'preT');
    lane(postY, c2, 'postT');

    // --- upcoming spikes (before the pair arrives): faint dashed ticks + a top
    // line naming what to expect ---
    const upcomingTick = (spikeT, y, color) => {
      if (spikeT <= t || !inWin(spikeT)) return;
      const x = sx(spikeT);
      ctx.save();
      ctx.setLineDash([3, 3]); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.5;
      ctx.beginPath(); ctx.moveTo(x, y - 16); ctx.lineTo(x, traceBot(y)); ctx.stroke();
      ctx.restore();
    };
    upcomingTick(preSpikeT, preY, c1);
    upcomingTick(postSpikeT, postY, c2);
    if (preSpikeT > t || postSpikeT > t) {
      const parts = [];
      if (preSpikeT > t) parts.push(`pre at ${preSpikeT} ms`);
      if (postSpikeT > t) parts.push(`post at ${postSpikeT} ms`);
      const upLabel = `next: ${parts.join(', ')}`;
      ctx.fillStyle = muted; ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText(upLabel, ui.fitText(ctx, upLabel, mL, W, 'left'), 26);
    }

    // --- spike ticks: the most visible thing on the lanes (full lane height, 3px) ---
    const tick = (y, color, fired) => {
      ctx.strokeStyle = color; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(sx(y === preY ? preSpikeT : postSpikeT), y - 16); ctx.lineTo(sx(y === preY ? preSpikeT : postSpikeT), traceBot(y)); ctx.stroke();
    };
    if (inWin(preSpikeT) && t >= preSpikeT) tick(preY, c1);
    if (inWin(postSpikeT) && t >= postSpikeT) tick(postY, c2);

    // --- Δt double-arrow between the two ticks, at the height between the lanes ---
    const ay = (traceBot(preY) + postY) / 2;
    if (inWin(preSpikeT) && inWin(postSpikeT) && preSpikeT !== postSpikeT) {
      const x0 = sx(Math.min(preSpikeT, postSpikeT)), x1 = sx(Math.max(preSpikeT, postSpikeT));
      ctx.strokeStyle = ink; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0, ay); ctx.lineTo(x1, ay); ctx.stroke();
      const dir = x1 > x0 ? 1 : -1;
      for (const [x, s] of [[x0, -dir], [x1, dir]]) {
        ctx.beginPath();
        ctx.moveTo(x, ay); ctx.lineTo(x + 5 * s, ay - 3); ctx.moveTo(x, ay); ctx.lineTo(x + 5 * s, ay + 3);
        ctx.stroke();
      }
    }
    // --- read-out: the second spike reads the OTHER trace ---
    const drawReadout = (ro, dim) => {
      if (!ro || !inWin(ro.t)) return;
      const rx = sx(ro.t);
      const ry = ro.kind === 'post' ? preY : postY; // dot on the OTHER trace
      const ryTrace = traceTop(ry) + (1 - ro.trace) * traceH;
      ctx.save();
      if (dim) ctx.globalAlpha = 0.45;
      ctx.setLineDash([4, 3]); ctx.strokeStyle = ink; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(rx, preY - 16); ctx.lineTo(rx, traceBot(postY)); ctx.stroke();
      ctx.restore();
      ctx.save();
      if (dim) ctx.globalAlpha = 0.45;
      ctx.fillStyle = ro.kind === 'post' ? c1 : c2;
      ctx.beginPath(); ctx.arc(rx, ryTrace, 4, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      let l1, l2;
      if (ro.kind === 'post') {
        l1 = `post spike reads pre_trace = ${P.fmt4(ro.trace)}`;
        l2 = `Δw = a+·${P.fmt4(ro.trace)} = ${ro.dw >= 0 ? '+' : ''}${P.fmt4(ro.dw)}`;
      } else if (ro.kind === 'pre') {
        l1 = `pre spike reads post_trace = ${P.fmt4(ro.trace)}`;
        l2 = `Δw = −a−·${P.fmt4(ro.trace)} = ${P.fmt4(ro.dw)}`;
      } else {
        l1 = 'pre and post fire together';
        l2 = `Δw = ${ro.dw >= 0 ? '+' : ''}${P.fmt4(ro.dw)}`;
      }
      // fixed panel; the dot + dashed line point to it
      labelBox(roBoxX, roBoxY, [l1, l2], ink, dim, muted);
    };
    // the previous pairing's readout, dimmed, until the current update arrives
    // (its dot is out of the window, so it is shown as a fixed box, not at a dot)
    if (!readout) {
      const j = preSpikeT / PERIOD;
      const prevCenter = preSpikeT - PERIOD;
      const prevOff = state.sweep ? P.sweepOffsetAt(j - 1) : state.offset;
      const prevRo = P.readoutAt(hist, prevCenter + Math.max(0, prevOff));
      if (prevRo) {
        let l1, l2;
        if (prevRo.kind === 'post') {
          l1 = `post spike read pre_trace = ${P.fmt4(prevRo.trace)}`;
          l2 = `Δw = a+·${P.fmt4(prevRo.trace)} = ${prevRo.dw >= 0 ? '+' : ''}${P.fmt4(prevRo.dw)}`;
        } else if (prevRo.kind === 'pre') {
          l1 = `pre spike read post_trace = ${P.fmt4(prevRo.trace)}`;
          l2 = `Δw = −a−·${P.fmt4(prevRo.trace)} = ${P.fmt4(prevRo.dw)}`;
        } else {
          l1 = 'pre and post fired together';
          l2 = `Δw = ${prevRo.dw >= 0 ? '+' : ''}${P.fmt4(prevRo.dw)}`;
        }
        labelBox(roBoxX, roBoxY, [l1, l2], ink, true, muted);
      }
    }
    if (readout) drawReadout(readout, false);

    // Δt label in a light box, fully above the arrow (box bottom >= 4 px above
    // the arrow line). Drawn after the read-out so it sits on top of the dashed
    // line; horizontally clamped inside the plot.
    const dtLabel = `Δt = t_post − t_pre = ${dt >= 0 ? '+' : ''}${dt} ms`;
    ctx.font = '12px system-ui, sans-serif';
    const dtW = ctx.measureText(dtLabel).width, dtPad = 5, dtH = 20;
    const arrowMid = (sx(preSpikeT) + sx(postSpikeT)) / 2;
    let dtCx = arrowMid;
    if (readout && inWin(readout.t)) {
      const lineX = sx(readout.t);
      if (Math.abs(lineX - arrowMid) < dtW / 2 + 6) dtCx = lineX - dtW / 2 - 10; // clear of the line
    }
    dtCx = Math.max(mL + dtW / 2 + dtPad, Math.min(W - mR - dtW / 2 - dtPad, dtCx));
    const dtBottom = ay - 4; // box bottom, 4 px above the arrow line
    const dtBy = dtBottom - dtH;
    ctx.fillStyle = ui.color('paper'); ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(dtCx - dtW / 2 - dtPad, dtBy, dtW + dtPad * 2, dtH, 4) : ctx.rect(dtCx - dtW / 2 - dtPad, dtBy, dtW + dtPad * 2, dtH);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(dtLabel, dtCx, dtBy + dtH / 2);

    // --- x-axis: model time in the window ---
    ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(mL, traceBot(postY) + 10); ctx.lineTo(W - mR, traceBot(postY) + 10); ctx.stroke();
    ctx.fillStyle = muted; ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let d = Math.ceil(windowStart / 20) * 20; d <= windowEnd; d += 20) {
      if (!inWin(d)) continue;
      ctx.beginPath(); ctx.moveTo(sx(d), traceBot(postY) + 10); ctx.lineTo(sx(d), traceBot(postY) + 14); ctx.stroke();
      ctx.fillText(String(d), sx(d), traceBot(postY) + 16);
    }
    ctx.fillText('time (ms)', ui.fitText(ctx, 'time (ms)', (mL + W - mR) / 2, W, 'center'), traceBot(postY) + 34);
  }

  function drawPlots() {
    if (!hist.length) return;
    const ring = hist.slice(-state.window);
    const xs = ring.map((r) => r.t);
    // traces only (0..1); the weight has its own plot below so the traces read clearly
    tracePlot.draw([
      { x: xs, y: ring.map((r) => r.preT), label: 'pre_trace', color: 'c1' },
      { x: xs, y: ring.map((r) => r.postT), label: 'post_trace', color: 'c2' },
    ], { xRange: [t - state.window, t], yRange: [0, 1] });
    const b = (M.BOUNDS[state.bound] || M.noBound)(w, state.w_min, state.w_max);
    const winSeries = [{ x: windowBase.map((p) => p[0]), y: windowBase.map((p) => p[1] * b), label: 'STDP window', color: 'c1' }];
    if (state.sweep && sweepDots.length) {
      winSeries.push({ x: sweepDots.map((d) => d.dt), y: sweepDots.map((d) => d.dw), label: 'measured Δw', color: 'c5', style: 'dots' });
    }
    windowPlot.draw(winSeries, { xRange: [-60, 60], hlines: [{ y: 0, label: '0' }] });
    // whole-run weight on its own axis, with w0 and the (nominal) bounds
    const runX = hist.map((r) => r.t / 1000);
    const runY = hist.map((r) => r.w);
    let rMin = Math.min(state.w0, state.w_min, ...runY), rMax = Math.max(state.w0, state.w_max, ...runY);
    const rPad = Math.max(0.002, (rMax - rMin) * 0.15);
    const boundLabel = state.bound === 'no_bound' ? ' (nominal)' : '';
    weightPlot.draw([{ x: runX, y: runY, label: 'weight', color: 'c3' }], { xRange: [0, Math.max(0.5, t / 1000)], yRange: [rMin - rPad, rMax + rPad], hlines: [{ y: state.w0, label: 'w0' }, { y: state.w_min, label: 'w_min' + boundLabel }, { y: state.w_max, label: 'w_max' + boundLabel }] });
  }

  function onFrame(rt) {
    ff = P.playbackPhase(rt, { period: PERIOD }) === 'gap';
    advanceTo(rt);
    drawHero();
    drawPlots();
    const tl = timeline();
    hero.narration(tl ? P.pairingNarration(tl) : 'waiting for the next pairing');
  }

  const sec = ui.section(controls, 'STDP rule');
  const cAPlus = ui.slider(sec, { key: 'a_plus', label: 'a_plus', unit: 'a.u.', min: 0, max: 0.05, step: 0.001, value: state.a_plus, onInput: (v) => { state.a_plus = v; computeWindowBase(); } });
  const cAMinus = ui.slider(sec, { key: 'a_minus', label: 'a_minus', unit: 'a.u.', min: 0, max: 0.05, step: 0.0005, value: state.a_minus, onInput: (v) => { state.a_minus = v; computeWindowBase(); } });
  const cTau = ui.slider(sec, { key: 'tau_s', label: 'tau_s', unit: 'ms', min: 1, max: 50, step: 1, value: state.tau_s, onInput: (v) => { state.tau_s = v; computeWindowBase(); } });
  const cW0 = ui.slider(sec, { key: 'w0', label: 'w0 (initial weight)', unit: 'a.u.', min: 0, max: 1, step: 0.05, value: state.w0, onInput: (v) => { state.w0 = v; liveHandle && liveHandle.reset(); } });
  const cOffset = ui.slider(sec, { key: 'offset', label: 'post offset (t_post − t_pre)', unit: 'ms', min: -40, max: 40, step: 5, value: state.offset, onInput: (v) => { state.offset = v; } });
  const cWindow = ui.slider(sec, { key: 'window', label: 'rolling window', unit: 'ms', min: 20, max: 120, step: 10, value: state.window, onInput: (v) => { state.window = v; } });
  const cBound = ui.select(sec, { key: 'bound', label: 'bound', value: state.bound, options: [{ value: 'no_bound', label: 'no_bound' }, { value: 'hard_bound', label: 'hard_bound' }, { value: 'soft_bound', label: 'soft_bound' }], onInput: (v) => { state.bound = v; } });
  const cSweep = ui.toggle(sec, { key: 'sweep', label: 'Sweep Δt (−40…+40 ms, 5 ms steps)', value: state.sweep, onInput: (v) => { state.sweep = v; liveHandle && liveHandle.reset(); } });

  // A URL hash (e.g. #offset=-10&sweep=1) is applied to the controls above via
  // control.set, which updates the display but not the plate's state. Sync
  // state from the controls so the model matches the restored values, then
  // restart the run.
  state.a_plus = cAPlus.get(); state.a_minus = cAMinus.get(); state.tau_s = cTau.get();
  state.w0 = cW0.get(); state.offset = cOffset.get(); state.window = cWindow.get();
  state.bound = cBound.get(); state.sweep = cSweep.get();
  computeWindowBase();
  reset();
  for (let i = 0; i < PRE_ROLL / DT; i++) step();
  onFrame(0);

  let liveHandle = null;
  // The live runner's own clock is REAL playback time (modelPerSecond = 1000,
  // dt = 1 ms -> one no-op step per real ms). onFrame maps that real time to
  // model time with the slow-window / fast-gap schedule and steps the model.
  liveHandle = ui.live(controls, {
    dt: DT, unit: 'ms', modelPerSecond: 1000, windowSize: state.window,
    step: () => {}, reset, onFrame,
    readoutFn: (rt) => `t = ${Math.floor(P.modelTimeFromReal(rt, { period: PERIOD }))} ms`,
  });

  hero.onResize(onFrame);
  ui.onTheme(onFrame);

  ui.note(notes, `STDP changes a synapse weight depending on the timing of pre- and post-synaptic spikes. If the pre neuron fires just before the post neuron (causal pairing) the weight is potentiated; if the post fires first (anti-causal) it is depressed. The hero is a pairing timeline: the top lane is the pre neuron, the bottom lane the post neuron, over a ±60 ms window around the current pairing. Each spike is a tick; the curve under each lane is that neuron's real trace; the double-arrow is Δt = t_post − t_pre. At the second spike of the pair the rule reads the OTHER neuron's trace (the dot) and changes the weight by the labelled amount; the bar between the lanes is the synapse (thickness and opacity follow w).`);
  ui.equation(notes, `<var>dw</var> = <var>a</var><sub>+</sub>·<var>pre_trace</var>·<var>post_spike</var> − <var>a</var><sub>−</sub>·<var>pre_spike</var>·<var>post_trace</var>`);
  ui.note(notes, `The traces decay with time constant tau_s (ms); the weight is dimensionless (a.u.). The window curve simulates single spike pairs to show dw versus the timing offset. With <b>Sweep Δt</b> on, each pairing uses the next offset from −40 to +40 ms in 5 ms steps and the measured Δw is added as a dot, so the window is built from measurements (the classic Bi & Poo 1998 experiment). ML analogy: this is like a Hebbian "fire together, wire together" update, but gated by precise timing. The analogy breaks because classical Hebbian learning uses rates, not spike timing, and has no depression term.`);
  ui.note(notes, `CoNeX's SimpleSTDP takes a_plus and a_minus as required arguments (no defaults), so this plate chooses them. The default a_minus = 1.05 * a_plus follows the classic asymmetric window of Song, Miller & Abbott (2000, Nat. Neurosci. 3:919), where depression slightly exceeds potentiation (A-/A+ = 1.05). The default bound is <b>no_bound</b>: CoNeX does not clamp the weight, so w_min/w_max are only <i>nominal</i> (the weight can leave [0, 1]); switch the bound to hard_bound or soft_bound to actually confine it.`);
  ui.code(notes, () => `import torch
from pymonntorch import NeuronGroup, SynapseGroup, Network
from conex.behaviors.neurons import NeuronAxon
from conex.behaviors.synapses import (SynapseInit, WeightInitializer, SimpleDendriticInput,
    PreSpikeCatcher, PostSpikeCatcher, PreTrace, PostTrace, SimpleSTDP)
from conex.behaviors.network import TimeResolution

net = Network(synapse_mode="SxD")
net.add_behavior(0, TimeResolution(dt=1.0))
pre = NeuronGroup(size=1, net=net, tag="pre", behavior=[NeuronAxon()])
post = NeuronGroup(size=1, net=net, tag="post", behavior=[NeuronAxon()])
SynapseGroup(net=net, src=pre, dst=post, tag="Proximal", behavior=[
    SynapseInit(), WeightInitializer(mode=${state.w0}), SimpleDendriticInput(current_coef=1),
    PreSpikeCatcher(), PostSpikeCatcher(), PreTrace(tau_s=${state.tau_s}), PostTrace(tau_s=${state.tau_s}),
    SimpleSTDP(a_plus=${state.a_plus}, a_minus=${state.a_minus}, w_min=${state.w_min}, w_max=${state.w_max},
               positive_bound="${state.bound}", negative_bound="${state.bound}")])
net.initialize(info=False)
syn = net.SynapseGroups[0]
for t in range(20):  # one causal pairing: pre at t=0, post at t=${state.offset}
    pre.spikes = torch.tensor([1 if t == 0 else 0], dtype=torch.bool)
    post.spikes = torch.tensor([1 if t == ${state.offset} else 0], dtype=torch.bool)
    net.simulate_iteration()
print("weight after one causal pairing:", float(syn.weights.item()))`);
  return { destroy() { if (liveHandle) liveHandle.pause(); } };
}
