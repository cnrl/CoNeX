// Plate: Poisson & latency encoding of a 16x16 grayscale pattern.
// Live mode: the encoder is re-run for each window with a fresh random draw
// (seed + window index, as calling the encoder again would be), so the raster
// is a continuous stream rather than a repeated copy, and the "spikes so far"
// grid accumulates the pattern over time (the "7" sharpens as it converges).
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

  ui.tryThis(figures, 'Try this: switch encoder to Intensity2Latency and watch bright pixels spike sooner. Or leave it on a rate code and watch the "7" get sharper as more windows accumulate.');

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
  const reconCap = addCaption(countCanvas.canvas.parentElement, '2. Current window (fresh draw)');

  const state = { time_window: 30, ratio: 5 / 30, seed: 42, encoder: 'simple', threshold: 0.01 };
  let T = state.time_window;
  let t = 0;
  const flashMs = new Array(N).fill(-Infinity); // real time each pixel last spiked
  const accCount = new Array(N).fill(0);        // total spikes per pixel so far (rate codes)
  const accLatency = new Array(N).fill(0);      // first-spike value per pixel (latency)
  let maxAccCount = 1;
  const winCache = new Map();                   // window index -> spikes (fresh draw)

  const nowMs = () => (typeof performance !== 'undefined' && performance.now) ? performance.now() : 0;

  const setReconCaption = () => {
    if (!reconCap) return;
    reconCap.textContent = state.encoder === 'i2l'
      ? '2. Current window: first-spike time (brighter = earlier)'
      : '2. Current window (fresh draw)';
  };

  // The k-th window: a fresh encode. Rate codes use seed + k so each window is
  // an independent draw (as calling the encoder again would be); i2l is
  // deterministic, so every window is identical.
  function windowSpikes(k) {
    if (winCache.has(k)) return winCache.get(k);
    let spikes;
    if (state.encoder === 'i2l') spikes = M.intensity2Latency(img, { time_window: T, threshold: state.threshold });
    else if (state.encoder === 'poisson') spikes = M.poisson(img, { time_window: T, ratio: state.ratio, seed: state.seed + k });
    else spikes = M.simplePoisson(img, { time_window: T, ratio: state.ratio, seed: state.seed + k });
    winCache.set(k, spikes);
    return spikes;
  }

  function encode() {
    T = state.time_window;
    winCache.clear();
  }

  function reset() {
    t = 0;
    flashMs.fill(-Infinity);
    accCount.fill(0);
    accLatency.fill(0);
    maxAccCount = 1;
    winCache.clear();
  }

  function step() {
    const now = nowMs();
    const k = Math.floor(t / T);
    const local = t % T;
    const sp = windowSpikes(k);
    for (let i = 0; i < N; i++) {
      if (sp[local * N + i]) {
        flashMs[i] = now;
        if (state.encoder === 'i2l') {
          if (accLatency[i] === 0) accLatency[i] = 1 - local / T; // first spike only
        } else {
          accCount[i]++;
          if (accCount[i] > maxAccCount) maxAccCount = accCount[i];
        }
      }
    }
    t += 1;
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

    // "spikes so far" (right): accumulated across windows, so the "7" sharpens
    // as the per-pixel counts converge to their true rates.
    const isLat = state.encoder === 'i2l';
    const acc = isLat ? accLatency : accCount;
    const hi = isLat ? 1 : maxAccCount;
    drawGridAt(ctx, acc, R, 0, hi, c2);
    drawColorBar(ctx, R, isLat ? '0' : String(Math.round(hi)), isLat ? String(T) : '0', ui.color);

    ctx.fillStyle = ink; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText('input image', L.x0 + 8 * L.cell, H * 0.95);
    ctx.fillText('spikes so far', R.x0 + 8 * R.cell, H * 0.95);
  }

  function drawCount() {
    // the current window (a fresh draw), full
    const k = Math.floor(t / T);
    const sp = windowSpikes(k);
    const isLat = state.encoder === 'i2l';
    let values, lo, hi;
    if (isLat) {
      const first = M.firstSpikeTimes(sp, N, T);
      values = first.map((f) => (f >= T ? 0 : (T - f) / T));
      lo = 0; hi = 1;
    } else {
      const counts = M.spikeCounts(sp, N, T);
      values = counts; lo = 0; hi = Math.max(1, ...counts);
    }
    const ctx = countCanvas.ctx;
    ctx.clearRect(0, 0, countCanvas.width, countCanvas.height);
    const g = centerGeom(countCanvas.width, countCanvas.height);
    drawGridAt(ctx, values, g, lo, hi, ui.color('c2'));
    drawColorBar(ctx, g, isLat ? '0' : String(hi), isLat ? String(T) : '0', ui.color);
  }

  function onFrame() {
    drawHero();
    drawCount();
    // the raster shows the current window (a fresh draw), revealed up to now
    const k = Math.floor(t / T);
    const local = t % T;
    const sp = windowSpikes(k);
    const ticks = [];
    for (let s = 0; s < local; s++) for (let i = 0; i < N; i++) if (sp[s * N + i]) ticks.push([s, i]);
    raster.draw(ticks, N, T, { xRange: [0, T] });
    hero.narration(A.encNarration(state.encoder));
  }

  encode();
  setReconCaption();
  renderInput();
  // fill one window so the figures are not empty before the first frame
  for (let i = 0; i < T; i++) step();
  flashMs.fill(-Infinity); // no flash burst on the first frame
  onFrame();

  const sec = ui.section(controls, 'Encoder');
  // time_window applies to every encoder; ratio/seed only to the rate codes,
  // threshold only to Intensity2Latency. Show each encoder's own sliders.
  ui.slider(sec, { key: 'time_window', label: 'time_window', unit: 'steps', min: 10, max: 100, step: 1, value: 30, onInput: (v) => { state.time_window = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  const rateBox = document.createElement('div');
  const latBox = document.createElement('div');
  sec.appendChild(rateBox); sec.appendChild(latBox);
  ui.slider(rateBox, { key: 'ratio', label: 'ratio', unit: 'a.u.', min: 0.05, max: 1.0, step: 0.05, value: 5 / 30, onInput: (v) => { state.ratio = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  ui.number(rateBox, { key: 'seed', label: 'seed', unit: '', value: 42, onInput: (v) => { state.seed = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  ui.slider(latBox, { key: 'threshold', label: 'threshold', unit: 'a.u.', min: 0, max: 0.2, step: 0.01, value: 0.01, onInput: (v) => { state.threshold = v; encode(); reset(); liveHandle && liveHandle.reset(); } });
  const syncControls = () => {
    const isLat = state.encoder === 'i2l';
    rateBox.style.display = isLat ? 'none' : '';
    latBox.style.display = isLat ? '' : 'none';
  };
  syncControls();
  ui.select(sec, {
    key: 'encoder', label: 'encoder', value: 'simple',
    options: [
      { value: 'simple', label: 'SimplePoisson' },
      { value: 'poisson', label: 'Poisson' },
      { value: 'i2l', label: 'Intensity2Latency' },
    ],
    onInput: (v) => { state.encoder = v; encode(); setReconCaption(); syncControls(); reset(); liveHandle && liveHandle.reset(); },
  });

  let liveHandle = null;
  liveHandle = ui.live(controls, {
    dt: 1, unit: 'steps', modelPerSecond: 12, windowSize: T,
    step, reset, onFrame,
  });

  if (typeof inCanvas.onResize === 'function') inCanvas.onResize(renderInput);
  if (typeof countCanvas.onResize === 'function') countCanvas.onResize(() => { drawCount(); });
  hero.onResize(onFrame);
  ui.onTheme(() => { renderInput(); onFrame(); });

  ui.note(notes, `A grayscale image (values 0-1) is turned into a spike train. <b>SimplePoisson</b> and <b>Poisson</b> are rate codes: a pixel with intensity <var>i</var> fires at a rate set by <var>i</var>·ratio, so brighter pixels fire more often. <b>Intensity2Latency</b> is a latency code: brighter pixels spike <i>sooner</i>, and the first spike carries the value. In the retina, ganglion cells encode light intensity both by firing rate and by response latency. Each window of time_window steps is a <b>fresh random draw</b> (seed + window index), so the raster is a continuous stream and the "spikes so far" grid on the right accumulates the pattern — the "7" sharpens as the per-pixel counts converge.`);
  ui.equation(notes, `<var>spike</var>(<var>t</var>) ~ Bernoulli(<var>i</var> · ratio) &nbsp;for SimplePoisson; &nbsp; intervals ~ Poisson(1 / (<var>i</var> · ratio)) &nbsp;for Poisson.`);
  ui.note(notes, `The ratio is dimensionless (a.u.); time is in simulation steps. Note the <b>Poisson</b> encoder (the BindsNET method) samples the inter-spike <i>intervals</i> from a discrete Poisson distribution with mean 1/(<var>i</var>·ratio) steps (a zero interval becomes 1), then cumsums them to spike times. Because a zero interval is bumped to 1, the realised rate is <i>below</i> <var>i</var>·ratio for large rates: at <var>i</var>·ratio = 1 the mean interval is 1 + P(0) = 1.37 steps, i.e. a rate of about 0.73, not 1. This is not the textbook Poisson process, whose intervals are exponential (continuous) or geometric (discrete); it is a BindsNET/CoNeX heuristic. ML analogy: this is like turning a continuous feature vector into a stochastic binary code. The analogy breaks because real neurons have refractory periods and adaptation that a per-step Bernoulli does not model.`);
  ui.note(notes, `<b>Intensity2Latency</b> takes a <var>threshold</var>: pixels below it never spike. With <var>threshold</var> = 0 (the library default) black pixels are <i>not</i> silenced: they spike at the last step of the window. The default here is 0.01, so black pixels stay silent and the pattern reads cleanly. With the default <var>lower_trim</var>, CoNeX rescales the intensities so the dimmest non-silent pixel spikes last: the dimmest part of the "7" (the 0.6 stroke) is mapped to the lightest colour in "spikes so far", which is why it looks faint even though it is present.`);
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
