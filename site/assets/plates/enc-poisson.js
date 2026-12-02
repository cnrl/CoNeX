// Plate: Poisson & latency encoding of a 16x16 grayscale pattern.
// Live mode (AMENDMENT 4): the encoder window is revealed step by step.
// Hero: the input image on the left, a "spikes so far" grid on the right.
// Every real spike flashes its own pixel (coral glow, decaying) and the
// right grid accumulates the pattern, so the spikes are always on the pattern.
import * as M from '../js/models/plasticity.js';
import * as A from '../js/anim.js';

export const meta = {
  id: 'enc-poisson',
  title: 'Poisson & latency encoding',
  conex: ['SimplePoisson', 'Poisson', 'Intensity2Latency'],
  source: 'conex/helpers/transforms/encoders.py',
};

// A digit-like "7" stroke on a 16x16 grid, values in [0,1]. Procedural, no data.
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

// A 16x16 grid geometry: {x0, y0, cell, side} inside a width x height canvas.
function centerGeom(width, height) {
  const side = Math.min(width, height) * 0.95;
  const cell = side / 16;
  return { x0: (width - side) / 2, y0: (height - side) / 2, cell, side };
}

// A 16x16 grid geometry spanning the horizontal band [xFrac0, xFrac1] of the
// canvas, centred vertically. Used so the two hero grids share a size.
function bandGeom(width, height, xFrac0, xFrac1) {
  const side = Math.min((xFrac1 - xFrac0) * width, height * 0.8);
  const cell = side / 16;
  const x0 = xFrac0 * width + ((xFrac1 - xFrac0) * width - side) / 2;
  return { x0, y0: (height - side) / 2, cell, side };
}

function drawGridAt(ctx, values, geom, min, max, color) {
  ctx.fillStyle = color;
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      const v = values[r * 16 + c];
      const a = max > min ? (v - min) / (max - min) : 0;
      ctx.globalAlpha = Math.max(0, Math.min(1, a));
      ctx.fillRect(geom.x0 + c * geom.cell, geom.y0 + r * geom.cell, geom.cell, geom.cell);
    }
  }
  ctx.globalAlpha = 1;
}

// A vertical colour bar to the right of a grid, with the range's min/max.
function drawColorBar(ctx, geom, topLabel, botLabel, color) {
  const bw = 8;
  const bx = geom.x0 + geom.side + 10;
  const by = geom.y0, bh = geom.side;
  const c2 = color('c2');
  const grad = typeof ctx.createLinearGradient === 'function' ? ctx.createLinearGradient(0, by + bh, 0, by) : null;
  if (grad && typeof grad.addColorStop === 'function') {
    grad.addColorStop(0, color('paper')); grad.addColorStop(1, c2); ctx.fillStyle = grad;
  } else ctx.fillStyle = c2;
  ctx.globalAlpha = 1;
  ctx.fillRect(bx, by, bw, bh);
  ctx.strokeStyle = color('ink'); ctx.lineWidth = 1; ctx.strokeRect(bx, by, bw, bh);
  ctx.fillStyle = color('muted'); ctx.font = '9px ui-monospace, monospace';
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  ctx.fillText(topLabel, bx + bw + 2, by);
  ctx.fillText(botLabel, bx + bw + 2, by + bh);
}

const fmt = (x) => Number(x.toPrecision(4));

export function mount(root, ui) {
  const { controls, figures, notes } = ui.layout(root);
  const img = pattern16();
  const N = 256;
  const FLASH_MS = 150; // real-time ms a pixel's coral flash lasts

  ui.tryThis(figures, 'Try this: switch encoder to Intensity2Latency and watch bright pixels spike sooner.');

  const hero = ui.hero(figures, { height: 300 });
  const rasterFigIndex = figures.children.length;
  const raster = ui.raster(figures, { height: 220, xLabel: 'time', xUnit: 'steps' });
  const rasterFig = figures.children[rasterFigIndex]; // the <figure> ui.raster just appended
  const inCanvas = ui.canvas(figures, { height: 220 });
  const countCanvas = ui.canvas(figures, { height: 220 });

  const addCaption = (el, text) => {
    if (!el || typeof el.appendChild !== 'function') return null;
    const cap = document.createElement('figcaption');
    cap.textContent = text;
    el.appendChild(cap);
    return cap;
  };
  addCaption(rasterFig, 'row = pixel (r*16 + c)');
  addCaption(inCanvas.canvas.parentElement, '1. Input intensity (0-1)');
  const reconCap = addCaption(countCanvas.canvas.parentElement, '2. Accumulated spike count (last window)');

  const state = { time_window: 30, ratio: 5 / 30, seed: 42, encoder: 'simple', threshold: 0.01 };
  let data = null; // { spikes, T, maxCount, firstSpike }
  let t = 0;
  const flashMs = new Array(N).fill(-Infinity); // real time each pixel last spiked

  const nowMs = () => (typeof performance !== 'undefined' && performance.now) ? performance.now() : 0;

  const setReconCaption = () => {
    if (!reconCap) return;
    reconCap.textContent = state.encoder === 'i2l'
      ? '2. First-spike time (brighter = earlier = brighter pixel)'
      : '2. Accumulated spike count (last window)';
  };

  function encode() {
    const T = state.time_window;
    const r = state.ratio;
    const s = state.seed;
    let spikes;
    if (state.encoder === 'i2l') spikes = M.intensity2Latency(img, { time_window: T, threshold: state.threshold });
    else if (state.encoder === 'poisson') spikes = M.poisson(img, { time_window: T, ratio: r, seed: s });
    else spikes = M.simplePoisson(img, { time_window: T, ratio: r, seed: s });
    const counts = M.spikeCounts(spikes, N, T);
    const firstSpike = M.firstSpikeTimes(spikes, N, T);
    let maxCount = 1;
    for (const c of counts) maxCount = Math.max(maxCount, c);
    data = { spikes, T, maxCount, firstSpike };
  }

  // The window is treated as periodic so the live reveal scrolls without a jump.
  function spikeAt(tt, i) {
    const s = ((tt % data.T) + data.T) % data.T;
    return data.spikes[s * N + i];
  }

  function step() {
    const now = nowMs();
    for (let i = 0; i < N; i++) if (spikeAt(t, i)) flashMs[i] = now;
    t += 1;
  }

  function reset() {
    t = 0;
    flashMs.fill(-Infinity);
  }

  function renderInput() {
    const ctx = inCanvas.ctx;
    ctx.clearRect(0, 0, inCanvas.width, inCanvas.height);
    drawGridAt(ctx, img, centerGeom(inCanvas.width, inCanvas.height), 0, 1, ui.color('c1'));
  }

  function drawHero() {
    const ctx = hero.ctx, W = hero.width, H = hero.height;
    const c1 = ui.color('c1'), c2 = ui.color('c2'), ink = ui.color('ink');
    ctx.clearRect(0, 0, W, H);
    const T = data.T;
    const now = nowMs();

    const L = bandGeom(W, H, 0.05, 0.40);
    const R = bandGeom(W, H, 0.50, 0.85);

    // input image (left)
    drawGridAt(ctx, img, L, 0, 1, c1);

    // coral flash on the exact pixel that spiked (decays over FLASH_MS)
    for (let i = 0; i < N; i++) {
      const f = M.flashIntensity(now, flashMs[i], FLASH_MS);
      if (f <= 0) continue;
      const [r, c] = M.pixelRC(i, 16);
      ctx.save();
      ctx.shadowColor = c2; ctx.shadowBlur = 8;
      ctx.globalAlpha = f;
      ctx.fillStyle = c2;
      ctx.fillRect(L.x0 + c * L.cell, L.y0 + r * L.cell, L.cell, L.cell);
      ctx.restore();
    }
    ctx.globalAlpha = 1;

    // "spikes so far" (right): builds up the pattern over the run
    const mode = state.encoder === 'i2l' ? 'latency' : 'count';
    const acc = M.accumulatedMap(data.spikes, N, T, t, mode);
    drawGridAt(ctx, acc, R, 0, mode === 'latency' ? 1 : data.maxCount, c2);
    drawColorBar(ctx, R, mode === 'latency' ? '0' : String(data.maxCount), mode === 'latency' ? String(T) : '0', ui.color);

    ctx.fillStyle = ink; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText('input image', L.x0 + 8 * L.cell, H * 0.95);
    ctx.fillText('spikes so far', R.x0 + 8 * R.cell, H * 0.95);
  }

  function drawCount() {
    const T = data.T;
    let values, lo, hi;
    if (state.encoder === 'i2l') {
      // Latency code: the count is uniform (every pixel spikes once), so the
      // pattern lives in the first-spike time. Map earlier -> brighter.
      values = data.firstSpike.map((f) => (f >= T ? 0 : (T - f) / T));
      lo = 0; hi = 1;
    } else {
      const counts = new Array(N).fill(0);
      for (let tt = Math.max(0, t - T); tt < t; tt++) {
        for (let i = 0; i < N; i++) if (spikeAt(tt, i)) counts[i]++;
      }
      values = counts; lo = 0; hi = data.maxCount;
    }
    const ctx = countCanvas.ctx;
    ctx.clearRect(0, 0, countCanvas.width, countCanvas.height);
    drawGridAt(ctx, values, centerGeom(countCanvas.width, countCanvas.height), lo, hi, ui.color('c2'));
    drawColorBar(ctx, centerGeom(countCanvas.width, countCanvas.height),
      state.encoder === 'i2l' ? '0' : String(hi), state.encoder === 'i2l' ? String(T) : '0', ui.color);
  }

  function onFrame() {
    drawHero();
    drawCount();
    const ticks = [];
    for (let tt = Math.max(0, t - data.T); tt < t; tt++) {
      for (let i = 0; i < N; i++) if (spikeAt(tt, i)) ticks.push([tt, i]);
    }
    raster.draw(ticks, N, data.T, { xRange: [t - data.T, t] });
    hero.narration(A.encNarration(state.encoder));
  }

  encode();
  setReconCaption();
  renderInput();
  // fill the window once so the figures are not empty before the first frame
  for (let i = 0; i < data.T; i++) step();
  flashMs.fill(-Infinity); // no flash burst on the first frame
  onFrame();

  const sec = ui.section(controls, 'Encoder');
  ui.slider(sec, { key: 'time_window', label: 'time_window', unit: 'steps', min: 10, max: 100, step: 1, value: 30, onInput: (v) => { state.time_window = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  ui.slider(sec, { key: 'ratio', label: 'ratio', unit: 'a.u.', min: 0.05, max: 1.0, step: 0.05, value: 5 / 30, onInput: (v) => { state.ratio = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  ui.number(sec, { key: 'seed', label: 'seed', unit: '', value: 42, onInput: (v) => { state.seed = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  ui.slider(sec, { key: 'threshold', label: 'threshold', unit: 'a.u.', min: 0, max: 0.2, step: 0.01, value: 0.01, onInput: (v) => { state.threshold = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  ui.select(sec, {
    key: 'encoder', label: 'encoder', value: 'simple',
    options: [
      { value: 'simple', label: 'SimplePoisson' },
      { value: 'poisson', label: 'Poisson' },
      { value: 'i2l', label: 'Intensity2Latency' },
    ],
    onInput: (v) => { state.encoder = v; encode(); setReconCaption(); reset(); liveHandle && liveHandle.reset(); },
  });

  let liveHandle = null;
  liveHandle = ui.live(controls, {
    dt: 1, unit: 'steps', modelPerSecond: 12, windowSize: data.T,
    step, reset, onFrame,
  });

  if (typeof inCanvas.onResize === 'function') inCanvas.onResize(renderInput);
  if (typeof countCanvas.onResize === 'function') countCanvas.onResize(() => { drawCount(); });
  hero.onResize(onFrame);
  ui.onTheme(() => { renderInput(); onFrame(); });

  ui.note(notes, `A grayscale image (values 0-1) is turned into a spike train. <b>SimplePoisson</b> and <b>Poisson</b> are rate codes: a pixel with intensity <var>i</var> spikes at rate <var>i</var>·ratio, so brighter pixels fire more often. <b>Intensity2Latency</b> is a latency code: brighter pixels spike <i>sooner</i>, and the first spike carries the value. In the retina, ganglion cells encode light intensity both by firing rate and by response latency. The hero shows the input image on the left; every real spike flashes its own pixel, and the "spikes so far" grid on the right accumulates the pattern.`);
  ui.equation(notes, `<var>spike</var>(<var>t</var>) ~ Bernoulli(<var>i</var> · ratio) &nbsp;for SimplePoisson; &nbsp; intervals ~ Poisson(1 / (<var>i</var> · ratio)) &nbsp;for Poisson.`);
  ui.note(notes, `The ratio is dimensionless (a.u.); time is in simulation steps. Note the <b>Poisson</b> encoder (the BindsNET method) samples the inter-spike <i>intervals</i> from a discrete Poisson distribution with mean 1/(<var>i</var>·ratio) steps (a zero interval becomes 1), then cumsums them to spike times. This is not the textbook Poisson process, whose intervals are exponential (continuous) or geometric (discrete); it is a BindsNET/CoNeX heuristic. ML analogy: this is like turning a continuous feature vector into a stochastic binary code. The analogy breaks because real neurons have refractory periods and adaptation that a per-step Bernoulli does not model.`);
  ui.note(notes, `<b>Intensity2Latency</b> takes a <var>threshold</var>: pixels below it never spike. With <var>threshold</var> = 0 (the library default) black pixels are <i>not</i> silenced: they spike at the last step of the window. The default here is 0.01, so black pixels stay silent and the pattern reads cleanly.`);
  ui.code(notes, () => {
    const cls = state.encoder === 'i2l' ? 'Intensity2Latency' : state.encoder === 'poisson' ? 'Poisson' : 'SimplePoisson';
    const args = state.encoder === 'i2l'
      ? `time_window=${state.time_window}, threshold=${fmt(state.threshold)}`
      : `time_window=${state.time_window}, ratio=${fmt(state.ratio)}`;
    return `import torch
from conex.helpers.transforms.encoders import ${cls}
img = torch.rand(16, 16)  # 16x16, values in [0, 1]
spikes = ${cls}(${args})(img)`;
  });
  return { destroy() { if (liveHandle) liveHandle.pause(); } };
}
