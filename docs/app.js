import { Adam, DATASETS, Net, SGD, argmax, gradientCheck, mulberry32, split } from './nn.js';
import { evidence, loadModel, toGrid } from './digits.js';
import {
  $,
  $$,
  clamp,
  css,
  h,
  lineChart,
  mix,
  onResize,
  onSeen,
  onTheme,
  s,
  sharp,
  stage,
  still,
  tip,
  load as fetchData,
} from './viz.js';
import { animate, spring } from './motion.js';

const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
const certainty = (v) => (v > 0.9995 ? 'More than 99.9%' : v > 0.99 ? pct(v) : pct(v, 0));
const paper = { r: 255, g: 255, b: 255 };
const inkBlue = { r: 15, g: 31, b: 58 };

// ═══ 1. the reader: the project's trained digits network ═══════
const [info, weights] = await Promise.all([
  fetchData('data/digits.json'),
  fetchData('data/digits-model.bin', 'arrayBuffer'),
]);
const reader = loadModel(weights, info.sizes);
const imageOf = (i) => Float64Array.from(info.images[i], (c) => parseInt(c, 17) / 16);
const odds = Array.from({ length: 10 }, (_, d) => {
  const bar = h('i');
  const val = h('span', {}, '');
  const li = h('li', {}, h('b', {}, String(d)), h('div', { class: 'bar' }, bar), val);
  $('#odds').append(li);
  return { li, bar, val };
});
let shown = { x: new Float64Array(64), p: null, k: -1 };

function read(x, note, truth = null) {
  const blank = !x.some((v) => v > 0);
  const p = blank ? null : Float64Array.from(reader.forward(x));
  const k = p ? argmax(p) : -1;
  shown = { x, p, k };
  odds.forEach((o, d) => {
    const v = p ? p[d] : 0;
    animate(
      o.bar,
      { transform: `scaleX(${v.toFixed(4)})` },
      still() ? { duration: 0 } : { duration: 0.35, ease: 'easeOut' },
    );
    o.val.textContent = p ? (v > 0.9995 ? '>99.9%' : v >= 0.0005 ? pct(v) : '0%') : '';
    o.li.classList.toggle('top', d === k);
  });
  if (blank) {
    $('#call').textContent = 'Waiting for a drawing';
    $('#why').textContent = '';
    $('#seenNote').textContent = 'What the network receives: 64 numbers.';
  } else {
    const second = argmax(p.map((v, d) => (d === k ? -1 : v)));
    const sure = p[k];
    $('#call').textContent =
      truth !== null && truth !== k
        ? `It says ${k}. It was a ${truth}.`
        : sure > 0.9
          ? `That’s a ${k}`
          : sure > 0.6
            ? `Probably a ${k}`
            : `Torn between ${k} and ${second}`;
    $('#why').textContent =
      truth !== null && truth !== k
        ? `${certainty(sure)} sure, and wrong. This is one of the ${info.wrong.length} digits it misreads in the held-out ${info.labels.length}.`
        : `${certainty(sure)} sure${p[second] > 0.005 ? `, with ${second} next at ${pct(p[second], p[second] < 0.01 ? 1 : 0)}` : ''}. In the small picture, blue marks the strokes that argued for ${k} and orange the ones against.`;
    $('#seenNote').textContent = note || 'What the network receives: 64 numbers.';
  }
  paintSeen();
  brain.wake();
}
function paintSeen() {
  const c = $('#seen').getContext('2d');
  const { x, k } = shown;
  c.fillStyle = '#fff';
  c.fillRect(0, 0, 128, 128);
  if (k < 0) return;
  const e = evidence(reader, x, k);
  const top = Math.max(...e.map(Math.abs), 1e-9);
  reader.forward(x);
  for (let i = 0; i < 64; i++) {
    const push = Math.min(1, Math.abs(e[i]) / top) ** 0.7;
    const tint = mix(inkBlue, e[i] >= 0 ? { r: 37, g: 125, b: 224 } : { r: 244, g: 114, b: 48 }, push);
    const q = mix(paper, tint, x[i]);
    c.fillStyle = `rgb(${q.r} ${q.g} ${q.b})`;
    c.fillRect((i % 8) * 16, (i >> 3) * 16, 16, 16);
  }
}

// drawing
const pad = $('#pad');
const pen = pad.getContext('2d');
let strokes = [];
let live = null;
function ink() {
  pen.clearRect(0, 0, 280, 280);
  Object.assign(pen, { lineWidth: 20, lineCap: 'round', lineJoin: 'round', strokeStyle: '#0f1f3a' });
  for (const q of strokes) {
    pen.beginPath();
    q.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)));
    if (q.length === 1) pen.lineTo(q[0][0] + 0.1, q[0][1]);
    pen.stroke();
  }
  $('#padBox').classList.toggle('used', strokes.length > 0);
}
const spot = (e) => {
  const r = pad.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * 280, ((e.clientY - r.top) / r.height) * 280];
};
const readPad = () =>
  read(
    toGrid(strokes).map((v) => v / 16),
    'Your drawing at 8 by 8, as the network receives it.',
  );
let fromSet = false;
let touched = false;
pad.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  touched = true;
  if (fromSet) {
    strokes = [];
    fromSet = false;
  }
  pad.setPointerCapture(e.pointerId);
  live = [spot(e)];
  strokes.push(live);
  ink();
  readPad();
});
pad.addEventListener('pointermove', (e) => {
  if (!live) return;
  for (const q of e.getCoalescedEvents?.() || [e]) live.push(spot(q));
  ink();
  readPad();
});
for (const t of ['pointerup', 'pointercancel'])
  pad.addEventListener(t, () => {
    live = null;
  });
$('#clearPad').addEventListener('click', () => {
  touched = true;
  strokes = [];
  fromSet = false;
  ink();
  read(new Float64Array(64));
});
function showDigit(i) {
  touched = true;
  fromSet = true;
  strokes = [];
  ink();
  $('#padBox').classList.add('used');
  const x = imageOf(i);
  pen.imageSmoothingEnabled = false;
  for (let j = 0; j < 64; j++) {
    const q = mix(paper, inkBlue, x[j]);
    pen.fillStyle = `rgb(${q.r} ${q.g} ${q.b})`;
    pen.fillRect((j % 8) * 35, (j >> 3) * 35, 35, 35);
  }
  read(x, `Digit ${i + 1} of the ${info.labels.length} held out of training.`, Number(info.labels[i]));
}
let turn = 0;
let wrongTurn = 0;
$('#realDigit').addEventListener('click', () => {
  do turn = (turn + 47) % info.labels.length;
  while (info.wrong.includes(turn));
  showDigit(turn);
});
$('#wrongDigit').addEventListener('click', () => showDigit(info.wrong[wrongTurn++ % info.wrong.length]));

// the network as four sheets of glass; a cell stands out of its sheet as far as its neuron fires
const brain = stage(
  $('#brain'),
  ({ THREE, root, colour, label }) => {
    const ink3 = colour('--w-ink');
    const rest = colour('--w-bg-2');
    const blue = colour('--c1');
    const orange = colour('--c2');
    const sheets = [
      { n: 64, cols: 8, x: -6.7, cell: 0.4 },
      { n: 128, cols: 8, x: -2.8, cell: 0.31 },
      { n: 64, cols: 8, x: 1.3, cell: 0.36 },
      { n: 10, cols: 1, x: 4.4, cell: 0.46 },
    ];
    const box = new THREE.BoxGeometry(1, 1, 1);
    const m4 = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const at = new THREE.Vector3();
    const size = new THREE.Vector3();
    const tone = new THREE.Color();
    for (const l of sheets) {
      const rows = l.n / l.cols;
      l.mesh = new THREE.InstancedMesh(box, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 }), l.n);
      l.spot = Array.from(
        { length: l.n },
        (_, i) =>
          new THREE.Vector3(
            l.x,
            ((rows - 1) / 2 - Math.floor(i / l.cols)) * l.cell,
            ((l.cols - 1) / 2 - (i % l.cols)) * -l.cell,
          ),
      );
      l.now = new Float32Array(l.n);
      l.to = new Float32Array(l.n);
      root.add(l.mesh);
    }
    const tags = Array.from({ length: 10 }, (_, d) => {
      const v = sheets[3].spot[d];
      return label(String(d)).set(v.x + 0.6, v.y, v.z);
    });
    label('64 pixels', 'soft').set(-6.7, -2.1, 0);
    label('128 neurons', 'soft').set(-2.8, 2.95, 0);
    label('64 neurons', 'soft').set(1.3, -2, 0);
    label('answer', 'soft').set(4.4, -2.85, 0);
    const PER = 70;
    const wires = new THREE.BufferGeometry();
    const pos = new Float32Array(PER * 3 * 6);
    const col = new Float32Array(PER * 3 * 8);
    wires.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    wires.setAttribute('color', new THREE.BufferAttribute(col, 4));
    root.add(
      new THREE.LineSegments(
        wires,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }),
      ),
    );
    let last = null;
    let sweep = 1;
    let best = [];
    const aim = () => {
      last = shown;
      sweep = 0;
      const a = shown.p ? reader.a : null;
      if (a) reader.forward(shown.x);
      sheets.forEach((l, j) => {
        const top = a && j < 3 ? Math.max(...a[j], 1e-9) : 1;
        for (let i = 0; i < l.n; i++) l.to[i] = a ? a[j][i] / top : 0;
      });
      best = [];
      if (a)
        for (let j = 0; j < 3; j++) {
          const m = info.sizes[j + 1];
          const W = reader.W[j];
          const all = [];
          for (let i = 0; i < info.sizes[j]; i++)
            if (a[j][i] > 0)
              for (let k = 0; k < m; k++)
                if (j < 2 ? a[j + 1][k] > 0 : k === shown.k) all.push([a[j][i] * W[i * m + k], i, k]);
          all.sort((p, r) => Math.abs(r[0]) - Math.abs(p[0]));
          best.push(all.slice(0, PER));
        }
    };
    return (t, dt) => {
      if (last !== shown) aim();
      sweep = Math.min(4, sweep + (still() ? 9 : dt * 5));
      let moving = sweep < 4;
      sheets.forEach((l, j) => {
        const ease = still() ? 1 : clamp((sweep - j * 0.7) * 0.25, 0, 0.3);
        for (let i = 0; i < l.n; i++) {
          l.now[i] += (l.to[i] - l.now[i]) * ease;
          if (Math.abs(l.to[i] - l.now[i]) > 0.004) moving = true;
          const v = l.now[i];
          const deep = 0.07 + v * (j === 3 ? 1.1 : 0.8);
          at.copy(l.spot[i]);
          at.x += j === 3 ? 0 : deep / 2;
          size.set(deep, l.cell * 0.86, l.cell * 0.86);
          m4.compose(at, q, size);
          l.mesh.setMatrixAt(i, m4);
          l.mesh.setColorAt(i, tone.copy(rest).lerp(j === 0 ? ink3 : blue, 0.06 + v * 0.94));
        }
        l.mesh.instanceMatrix.needsUpdate = true;
        l.mesh.instanceColor.needsUpdate = true;
      });
      pos.fill(0);
      col.fill(0);
      best.forEach((set, j) => {
        const reach = clamp(sweep - j * 0.7, 0, 1);
        const top = Math.abs(set[0]?.[0] || 1);
        set.forEach(([w, i, k], n) => {
          const a = sheets[j].spot[i];
          const b = sheets[j + 1].spot[k];
          const o = (j * PER + n) * 6;
          const c = (j * PER + n) * 8;
          const p = w > 0 ? blue : orange;
          const alpha = Math.abs(w / top) * 0.75;
          pos.set(
            [
              a.x + 0.3,
              a.y,
              a.z,
              a.x + 0.3 + (b.x - a.x - 0.3) * reach,
              a.y + (b.y - a.y) * reach,
              a.z + (b.z - a.z) * reach,
            ],
            o,
          );
          col.set([p.r, p.g, p.b, alpha, p.r, p.g, p.b, alpha], c);
        });
      });
      wires.attributes.position.needsUpdate = wires.attributes.color.needsUpdate = true;
      wires.computeBoundingSphere();
      tags.forEach((g, d) => g.el.classList.toggle('win', d === shown.k));
      return moving;
    };
  },
  { distance: 13.6, yaw: 0.62, pitch: 0.2, sway: 0.08, fov: 36 },
);
read(new Float64Array(64));
// an opening move, unless the visitor is already drawing: the network reads a digit it has never seen
onSeen(
  $('#padBox'),
  () =>
    setTimeout(() => {
      if (!touched) {
        showDigit(5);
        touched = false;
      }
    }, 500),
  '-80px',
);

// ═══ 2. the bench: train a small network ═══════════════════════
const RATES = [0.001, 0.003, 0.005, 0.01, 0.03, 0.1, 0.3];
const NAMES = { spirals: 'Spirals', circles: 'Ring', moons: 'Moons', xor: 'Corners', own: 'Your points' };
const bench = {
  kind: 'spirals',
  mode: '3d',
  paint: 1,
  own: { X: [], y: [] },
  running: false,
  epoch: 0,
  log: [],
  net: null,
  data: null,
  version: 0,
};
const val = (id) => Number($(id).value);
function deal() {
  const rng = mulberry32(11);
  const src = bench.kind === 'own' ? bench.own : DATASETS[bench.kind](rng, 260, val('#noise') / 100);
  bench.data = bench.kind === 'own' && src.X.length < 8 ? { train: src, test: { X: [], y: [] } } : split(src, rng);
}
function fresh(keep = false) {
  if (!keep) deal();
  const hidden = Array.from({ length: val('#layers') }, () => val('#units'));
  bench.net = new Net([2, ...hidden, 2], { activation: $('#act').value, seed: 7 });
  const lr = RATES[val('#rate')];
  bench.opt = $('#opt').value === 'adam' ? new Adam(lr) : new SGD(lr, 0.9);
  bench.rng = mulberry32(3);
  bench.epoch = 0;
  bench.log = [];
  bench.version++;
  note();
  redraw(true);
  proof();
}
function note() {
  const { net, data } = bench;
  const r = {
    e: bench.epoch,
    loss: net.loss(data.train.X, data.train.y),
    held: data.test.X.length ? net.loss(data.test.X, data.test.y) : NaN,
    acc: net.accuracy(data.train.X, data.train.y),
    test: data.test.X.length ? net.accuracy(data.test.X, data.test.y) : NaN,
  };
  bench.log.push(r);
  return r;
}
function learn() {
  if (!bench.data.train.X.length) return;
  bench.net.epoch(bench.data.train.X, bench.data.train.y, bench.opt, bench.rng, 16);
  bench.epoch++;
  bench.version++;
  note();
}
const LIMIT = 600;
let lastTable = 0;
function loop(now) {
  if (!bench.running) return;
  const until = performance.now() + 9;
  let n = 0;
  do {
    learn();
    n++;
  } while (n < 2 && performance.now() < until);
  if (bench.epoch >= LIMIT || !Number.isFinite(bench.log.at(-1).loss)) setRunning(false);
  redraw(now - lastTable > 160 || !bench.running);
  if (now - lastTable > 160) lastTable = now;
  requestAnimationFrame(loop);
}
function setRunning(on) {
  bench.running = on;
  $('#run').textContent = on ? 'Pause' : bench.epoch ? 'Keep training' : 'Train';
  if (on) requestAnimationFrame(loop);
  else redraw(true);
}
const lossChart = lineChart($('#lossChart'), {
  series: [
    { name: 'Training points', color: 'var(--c1)', y: [1] },
    { name: 'Held back', color: 'var(--c2)', y: [1] },
  ],
  height: 170,
  x: { label: 'Passes over the data', name: 'Pass', whole: true },
  y: { fmt: (v) => v.toFixed(2), zero: true },
  label: 'Loss for each pass over the data, on the training points and on the points held back',
});
function redraw(all) {
  if (!bench.net) return;
  const r = bench.log.at(-1);
  if (bench.mode === '3d') sheet.wake();
  else flat();
  if (!all) return;
  $('#score').replaceChildren(
    ...[
      ['Pass', String(bench.epoch)],
      ['Weights', String(bench.net.params)],
      ['Right, training', pct(r.acc, 0)],
      ['Right, held back', Number.isFinite(r.test) ? pct(r.test, 0) : 'none yet'],
    ].map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, v))),
  );
  const step = Math.max(1, Math.ceil(bench.log.length / 240));
  const pick = bench.log.filter((_, i) => i % step === 0 || i === bench.log.length - 1);
  lossChart.update({
    series: [
      { name: 'Training points', color: 'var(--c1)', x: pick.map((q) => q.e), y: pick.map((q) => q.loss) },
      ...(Number.isFinite(r.held)
        ? [{ name: 'Held back', color: 'var(--c2)', x: pick.map((q) => q.e), y: pick.map((q) => q.held) }]
        : []),
    ],
  });
  $('#insight').textContent = remark(r);
  wires();
}
function remark(r) {
  const L = val('#layers');
  if (bench.kind === 'own' && bench.own.X.length < 8)
    return 'Add at least 8 points of both colours from above, then train.';
  if (!Number.isFinite(r.loss))
    return 'The loss blew up. The learning rate is too high for this network, so turn it down and start over.';
  if (!bench.epoch)
    return L
      ? 'Untrained, the sheet is an accident of its random starting weights. Press Train and watch it bend.'
      : 'With no hidden layer the sheet can only tilt. Train it and see how far a straight cut gets.';
  if (!L && bench.epoch > 30)
    return r.acc < 0.9
      ? `Stuck at ${pct(r.acc, 0)}. With no hidden layer the network can only make a straight cut, and this problem doesn’t have one. Add a layer.`
      : 'A straight cut happens to be enough here.';
  if (r.acc - r.test > 0.09 && bench.epoch > 60)
    return `It gets ${pct(r.acc, 0)} of the points it trained on but ${pct(r.test, 0)} of the ones held back. That gap is overfitting: it is learning the noise.`;
  if (r.test > 0.95)
    return `Solved in ${bench.log.find((q) => q.test > 0.95).e} passes. It never saw the held-back points and still gets ${pct(r.test, 0)} of them right.`;
  const back = bench.log.at(-26);
  if (back && Math.abs(back.loss - r.loss) < 0.002 && r.acc < 0.92)
    return `Progress has stalled at ${pct(r.acc, 0)}. Try more neurons, another layer, or a different learning rate.`;
  return `The loss has gone from ${bench.log[0].loss.toFixed(2)} to ${r.loss.toFixed(2)}, and ${pct(r.test, 0)} of the held-back points are right so far.`;
}

const N = 46;
const SPAN = 1.25;
const heat = new Float32Array(N * N);
let heatVersion = -1;
function sample() {
  if (heatVersion === bench.version) return heat;
  heatVersion = bench.version;
  for (let j = 0; j < N; j++)
    for (let i = 0; i < N; i++)
      heat[j * N + i] = bench.net.forward([((i / (N - 1)) * 2 - 1) * SPAN, ((j / (N - 1)) * 2 - 1) * SPAN])[1];
  return heat;
}
const dye = (v, a, b, mid) => (v < 0.5 ? mix(a, mid, v * 2) : mix(mid, b, v * 2 - 1));
const sheet = stage(
  $('#sheet'),
  ({ THREE, root, colour, label }) => {
    const c = { a: colour('--c1'), b: colour('--c2'), mid: colour('--w-bg-2') };
    const S = 3;
    const HI = 1.5;
    const g = new THREE.PlaneGeometry(S * 2, S * 2, N - 1, N - 1);
    g.rotateX(-Math.PI / 2);
    const p = g.attributes.position;
    const col = new Float32Array(N * N * 3);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    root.add(
      new THREE.Mesh(
        g,
        new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.7, metalness: 0 }),
      ),
    );
    const frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(S * 2, HI * 2, S * 2)),
      new THREE.LineBasicMaterial({ color: colour('--w-dim'), transparent: true, opacity: 0.35 }),
    );
    root.add(frame);
    label('rise to meet orange').set(0, HI + 0.35, -S);
    label('dip to meet blue').set(0, -HI - 0.35, S);
    const ball = new THREE.SphereGeometry(0.075, 14, 10);
    let dots = null;
    let forData = null;
    const now = new Float32Array(N * N).fill(0.5);
    const tone = new THREE.Color();
    const place = () => {
      dots?.forEach((d) => {
        root.remove(d);
        d.material.dispose();
      });
      forData = bench.data;
      dots = [];
      for (const [set, held] of [
        [bench.data.train, false],
        [bench.data.test, true],
      ])
        for (const k of [0, 1]) {
          const ids = [...set.y.keys()].filter((i) => set.y[i] === k);
          const m = new THREE.InstancedMesh(
            ball,
            new THREE.MeshStandardMaterial({
              color: k ? c.b : c.a,
              roughness: 0.4,
              transparent: held,
              opacity: held ? 0.4 : 1,
            }),
            Math.max(1, ids.length),
          );
          const t = new THREE.Matrix4();
          m.count = ids.length;
          ids.forEach((i, n) =>
            m.setMatrixAt(n, t.makeTranslation((set.X[i][0] / SPAN) * S, k ? HI : -HI, (-set.X[i][1] / SPAN) * S)),
          );
          dots.push(m);
          root.add(m);
        }
    };
    root.scale.setScalar(0.92);
    return () => {
      if (!bench.net) return false;
      if (forData !== bench.data) place();
      const to = sample();
      const ease = still() ? 1 : 0.35;
      let moving = false;
      for (let j = 0; j < N; j++)
        for (let i = 0; i < N; i++) {
          const v = (N - 1 - j) * N + i;
          const at = j * N + i;
          now[at] += (to[v] - now[at]) * ease;
          if (Math.abs(to[v] - now[at]) > 0.003) moving = true;
          p.setY(at, (now[at] * 2 - 1) * HI * 0.96);
          const q = dye(now[at], c.a, c.b, c.mid);
          tone.setRGB(q.r, q.g, q.b);
          tone.toArray(col, at * 3);
        }
      p.needsUpdate = g.attributes.color.needsUpdate = true;
      g.computeVertexNormals();
      return moving;
    };
  },
  { distance: 11.5, yaw: 0.6, pitch: 0.5, sway: 0.16, fov: 36, minPitch: 0.02 },
);

function flat() {
  const el = $('#flat');
  if (el.hidden) return;
  const w = el.clientWidth;
  const k = el.clientHeight;
  const c = sharp(el, w, k);
  const a = css('--c1');
  const b = css('--c2');
  const mid = css('--w-bg-2');
  const to = sample();
  const img = new ImageData(N, N);
  to.forEach((v, i) => {
    const q = dye(v, a, b, mid);
    const at = ((N - 1 - Math.floor(i / N)) * N + (i % N)) * 4;
    img.data.set([mix(q, mid, 0.35).r, mix(q, mid, 0.35).g, mix(q, mid, 0.35).b, 255], at);
  });
  const small = new OffscreenCanvas(N, N);
  small.getContext('2d').putImageData(img, 0, 0);
  c.imageSmoothingQuality = 'high';
  c.drawImage(small, 0, 0, w, k);
  for (const [set, held] of [
    [bench.data.test, true],
    [bench.data.train, false],
  ])
    set.X.forEach(([x, y], i) => {
      c.beginPath();
      c.arc(((x / SPAN + 1) / 2) * w, ((1 - y / SPAN) / 2) * k, held ? 4 : 4.6, 0, 7);
      c.fillStyle = set.y[i] ? b : a;
      if (held) {
        c.fillStyle = mid;
        c.fill();
        c.strokeStyle = set.y[i] ? b : a;
        c.lineWidth = 2;
        c.stroke();
      } else {
        c.fill();
        c.strokeStyle = css('--w-panel');
        c.lineWidth = 1.5;
        c.stroke();
      }
    });
}
$('#flat').addEventListener('click', (e) => {
  const r = e.target.getBoundingClientRect();
  const pt = [(((e.clientX - r.left) / r.width) * 2 - 1) * SPAN, (1 - ((e.clientY - r.top) / r.height) * 2) * SPAN];
  if (bench.kind !== 'own') {
    bench.own = { X: [], y: [] };
    choose('own');
  }
  bench.own.X.push(pt);
  bench.own.y.push(bench.paint);
  deal();
  bench.version++;
  note();
  redraw(true);
});
function setMode(m) {
  bench.mode = m;
  $$('#viewMode button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === m)));
  $('#sheet').hidden = m !== '3d';
  $('#flat').hidden = m === '3d';
  $('#paint').hidden = m === '3d';
  redraw(false);
}
$('#viewMode').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (b) setMode(b.dataset.v);
});
$('#paint').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  if (b.dataset.c === 'x') {
    bench.own = { X: [], y: [] };
    choose('own');
    return;
  }
  bench.paint = Number(b.dataset.c);
  $$('#paint [data-c]').forEach((q) => q.dataset.c !== 'x' && q.setAttribute('aria-pressed', String(q === b)));
});
Object.entries(NAMES).forEach(([k, name]) =>
  $('#dataset').append(
    h(
      'button',
      {
        type: 'button',
        'data-k': k,
        onclick: () => {
          if (k === 'own') setMode('flat');
          choose(k);
        },
      },
      name,
    ),
  ),
);
function choose(k) {
  bench.kind = k;
  setRunning(false);
  $$('#dataset button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.k === k)));
  fresh();
}
for (const [id, show] of [
  ['layers', String],
  ['units', String],
  ['noise', (v) => `${v}%`],
  ['rate', (v) => String(RATES[v])],
])
  $(`#${id}`).addEventListener('input', (e) => {
    $(`#${id}V`).textContent = show(e.target.value);
    const was = bench.running;
    bench.running = false;
    fresh(id !== 'noise');
    setRunning(was);
  });
for (const id of ['act', 'opt'])
  $(`#${id}`).addEventListener('change', () => {
    const was = bench.running;
    bench.running = false;
    fresh(true);
    setRunning(was);
  });
$('#run').addEventListener('click', () => {
  if (bench.epoch >= LIMIT && !bench.running) fresh(true);
  setRunning(!bench.running);
});
$('#step').addEventListener('click', () => {
  setRunning(false);
  learn();
  setRunning(false);
});
$('#again').addEventListener('click', () => {
  setRunning(false);
  fresh(true);
  setRunning(false);
});

// every neuron as a small map, wired with its weights
let hits = [];
function wires() {
  const el = $('#wires');
  const { net } = bench;
  const L = net.sizes.length;
  const cell = 44;
  const gap = 9;
  const most = Math.max(...net.sizes);
  const W = Math.max(el.parentElement.clientWidth, L * 120);
  const H = most * (cell + gap) + 26;
  el.style.width = `${W}px`;
  el.style.height = `${H}px`;
  const c = sharp(el, W, H);
  const a = css('--c1');
  const b = css('--c2');
  const mid = css('--w-bg-2');
  const text = css('--w-dim');
  const M = 15;
  const X = (l) => 24 + (l / (L - 1)) * (W - cell - 48);
  const Y = (l, i) => (H - 22 - net.sizes[l] * (cell + gap) + gap) / 2 + i * (cell + gap) + 20;
  const maps = net.sizes.map((n) => Array.from({ length: n }, () => new Float32Array(M * M)));
  for (let j = 0; j < M; j++)
    for (let i = 0; i < M; i++) {
      net.forward([((i / (M - 1)) * 2 - 1) * SPAN, (1 - (j / (M - 1)) * 2) * SPAN]);
      net.a.forEach((v, l) =>
        v.forEach((q, n) => {
          maps[l][n][j * M + i] = q;
        }),
      );
    }
  for (let l = 0; l < L - 1; l++) {
    const w = net.W[l];
    const top = Math.max(...w.map(Math.abs), 1e-9);
    for (let i = 0; i < net.sizes[l]; i++)
      for (let k = 0; k < net.sizes[l + 1]; k++) {
        const v = w[i * net.sizes[l + 1] + k];
        const y0 = Y(l, i) + cell / 2;
        const y1 = Y(l + 1, k) + cell / 2;
        const x0 = X(l) + cell;
        const x1 = X(l + 1);
        const m = (x0 + x1) / 2;
        c.beginPath();
        c.moveTo(x0, y0);
        c.bezierCurveTo(m, y0, m, y1, x1, y1);
        const tone = v > 0 ? b : a;
        const s1 = Math.abs(v) / top;
        c.strokeStyle = `rgb(${tone.r} ${tone.g} ${tone.b} / ${0.08 + s1 * 0.72})`;
        c.lineWidth = 0.6 + s1 * 3.4;
        c.stroke();
      }
  }
  const tile = new OffscreenCanvas(M, M);
  const t = tile.getContext('2d');
  hits = [];
  c.font = `500 12.5px ${getComputedStyle(document.body).fontFamily}`;
  c.textAlign = 'center';
  maps.forEach((row, l) => {
    c.fillStyle = `${text}`;
    c.fillText(
      l === 0 ? 'Position' : l === L - 1 ? 'Answer' : `Layer ${l}`,
      X(l) + cell / 2,
      Math.max(12, Y(l, 0) - 8),
    );
    row.forEach((map, n) => {
      const img = new ImageData(M, M);
      const top = Math.max(...map.map(Math.abs), 1e-9);
      map.forEach((v, i) => {
        const u = l === L - 1 ? v * 2 - 1 : v / top;
        const q = u > 0 ? mix(mid, l === L - 1 && !n ? a : b, u) : mix(mid, l === L - 1 && !n ? b : a, -u);
        img.data.set([q.r, q.g, q.b, 255], i * 4);
      });
      t.putImageData(img, 0, 0);
      c.drawImage(tile, X(l), Y(l, n), cell, cell);
      c.strokeStyle = `rgb(${text.r} ${text.g} ${text.b} / .5)`;
      c.lineWidth = 1;
      c.strokeRect(X(l), Y(l, n), cell, cell);
      hits.push({ x: X(l), y: Y(l, n), l, n });
    });
  });
}
$('#wires').addEventListener('pointermove', (e) => {
  const r = e.target.getBoundingClientRect();
  const x = e.clientX - r.left;
  const y = e.clientY - r.top;
  const q = hits.find((k) => x > k.x && x < k.x + 44 && y > k.y && y < k.y + 44);
  if (!q) return tip.hide();
  const { net } = bench;
  const m = net.sizes[q.l];
  const into = q.l
    ? Array.from({ length: net.sizes[q.l - 1] }, (_, i) => [net.W[q.l - 1][i * m + q.n], i])
        .sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]))
        .slice(0, 3)
    : [];
  tip.show(
    e.clientX,
    e.clientY,
    q.l === 0
      ? q.n
        ? 'Up and down'
        : 'Left and right'
      : q.l === net.sizes.length - 1
        ? q.n
          ? 'Orange'
          : 'Blue'
        : `Layer ${q.l}, neuron ${q.n + 1}`,
    q.l
      ? [
          ...into.map(([w, i]) => ({
            color: w > 0 ? 'var(--c2)' : 'var(--c1)',
            value: w.toFixed(2),
            label: q.l === 1 ? (i ? 'from up and down' : 'from left and right') : `from neuron ${i + 1}`,
          })),
          { value: net.b[q.l - 1][q.n].toFixed(2), label: 'bias' },
        ]
      : [],
  );
});
$('#wires').addEventListener('pointerleave', () => tip.hide());

// ═══ 3. the gradient check ═════════════════════════════════════
let bug = '';
function proof() {
  const { net, data } = bench;
  if (!data.train.X.length) return;
  const copy = new Net(net.sizes, { activation: net.activation, seed: 7 });
  const idx = [...data.train.X.keys()].slice(0, 16);
  copy.bug = bug;
  const { rows, worst } = gradientCheck(copy, data.train.X, data.train.y, idx);
  const good = worst < 1e-5;
  const off = rows.filter((r) => r.error > 1e-5).length;
  const shownWorst =
    worst === 0
      ? 'less than a rounding error'
      : worst
          .toExponential(1)
          .replace('e-', ' × 10⁻')
          .replace(/⁻(\d+)$/, (_, d) => `⁻${[...d].map((q) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[q]).join('')}`)
          .replace('e+0', '');
  $('#proofLine').replaceChildren(
    good ? `All ${rows.length} slopes agree.` : `${off} of ${rows.length} slopes are wrong.`,
    h(
      'span',
      {},
      good
        ? `The worst relative gap is ${shownWorst}. The check passes below 1 × 10⁻⁵.`
        : bug === 'slope'
          ? off
            ? 'Skipping the activation’s slope in the chain rule leaves the last layer right and everything before it wrong.'
            : ''
          : 'Every slope is 16 times too steep, the size of the batch. It would still learn, just badly, which is what makes this bug easy to miss.',
    ),
  );
  if (bug === 'slope' && good)
    $('#proofLine').lastChild.textContent =
      'With no hidden layer there is no activation to forget, so nothing broke. Add a layer above.';
  const box = $('#scatter');
  const S = 380;
  const m = 34;
  const top = Math.max(...rows.flatMap((r) => [Math.abs(r.analytic), Math.abs(r.numeric)]), 1e-6);
  const at = (v) => m + ((v / top + 1) / 2) * (S - m * 2);
  const g = s('svg', {
    viewBox: `0 0 ${S} ${S}`,
    role: 'img',
    'aria-label': good
      ? 'Every dot sits on the diagonal: backprop agrees with measurement'
      : 'Dots scattered away from the diagonal: backprop disagrees with measurement',
  });
  g.append(
    s('rect', { x: m, y: m, width: S - m * 2, height: S - m * 2, fill: 'none', style: 'stroke:var(--w-line)' }),
    s('line', { x1: m, y1: S - m, x2: S - m, y2: m, style: 'stroke:var(--w-dim);stroke-dasharray:4 5' }),
    s('text', { x: S / 2, y: S - 10, 'text-anchor': 'middle' }, 'What backprop says'),
    s(
      'text',
      { x: 14, y: S / 2, 'text-anchor': 'middle', transform: `rotate(-90 14 ${S / 2})` },
      'What the loss really does',
    ),
  );
  rows.forEach((r) => {
    const wrong = r.error > 1e-5;
    const dot = s('circle', {
      cx: at(r.analytic),
      cy: S - at(r.numeric),
      r: 5,
      style: `fill:var(${wrong ? '--c2' : '--c1'});stroke:var(--w-panel);stroke-width:1.5`,
    });
    dot.addEventListener('pointerenter', (e) =>
      tip.show(e.clientX, e.clientY, `Layer ${r.layer + 1} ${r.kind}`, [
        { value: r.analytic.toFixed(6), label: 'backprop' },
        { value: r.numeric.toFixed(6), label: 'measured' },
      ]),
    );
    dot.addEventListener('pointerleave', () => tip.hide());
    g.append(dot);
  });
  box.replaceChildren(g);
}
$('#bug').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  bug = b.dataset.b;
  $$('#bug button').forEach((q) => q.setAttribute('aria-pressed', String(q === b)));
  proof();
  if (!still())
    animate(
      $$('#scatter circle'),
      { transform: ['scale(.2)', 'scale(1)'] },
      { type: spring, bounce: 0.3, duration: 0.5 },
    );
});

// ═══ 4. results on the held-out digits ═════════════════════════
const total = info.labels.length;
$('#resultsLead').textContent =
  `${total} digits were set aside before training. The network reads ${total - info.wrong.length} of them correctly, ${pct(info.test_accuracy)}. These are all ${info.wrong.length} it gets wrong, and most would make a person hesitate too.`;
const most = Math.max(...info.confusion.flat());
function thumb(i) {
  const c = h('canvas', { width: 8, height: 8 });
  const d = c.getContext('2d');
  const x = imageOf(i);
  const img = d.createImageData(8, 8);
  x.forEach((v, j) => {
    const q = mix(paper, inkBlue, v);
    img.data.set([q.r, q.g, q.b, 255], j * 4);
  });
  d.putImageData(img, 0, 0);
  const t = info.labels[i];
  const g = info.guesses[i];
  return h(
    'button',
    {
      type: 'button',
      'aria-label': `A ${t} read as ${g}. Open it in the reader.`,
      onclick: () => {
        showDigit(i);
        $('#draw').scrollIntoView({ behavior: still() ? 'auto' : 'smooth' });
      },
    },
    c,
    h('span', {}, t === g ? `${t}` : `${t} read as ${g}`),
  );
}
function pick(t, g, btn) {
  $$('#matrix button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
  const ids =
    t === null
      ? info.wrong
      : [...info.labels].flatMap((l, i) => (l === String(t) && info.guesses[i] === String(g) ? [i] : []));
  $('#pickedH').textContent =
    t === null
      ? `All ${ids.length} mistakes`
      : ids.length
        ? t === g
          ? `${ids.length} digits, all read as ${g} correctly`
          : `${ids.length} of the ${t}s read as ${g}`
        : `No ${t} was read as ${g}`;
  $('#thumbs').replaceChildren(...ids.map(thumb));
}
$('#matrix').append(
  h('span', {}, ''),
  ...Array.from({ length: 10 }, (_, d) => h('span', {}, String(d))),
  ...info.confusion.flatMap((row, t) => [
    h('span', {}, String(t)),
    ...row.map((n, g) => {
      const b = h(
        'button',
        {
          type: 'button',
          class: n ? (t === g ? 'hit' : 'miss') : '',
          style: { '--v': 0.35 + 0.65 * (n / most) },
          'aria-label': `${n} digits that were ${t} and read as ${g}`,
          'aria-pressed': 'false',
          onclick: () => pick(t, g, b),
        },
        n ? String(n) : '0',
      );
      return b;
    }),
  ]),
);
pick(null);
lineChart($('#curve'), {
  height: 210,
  x: { label: 'Passes over the 1,437 training digits', name: 'Pass', whole: true },
  y: { fmt: (v) => v.toFixed(2), zero: true },
  series: [
    {
      name: 'SGD with momentum',
      color: 'var(--c1)',
      x: info.curves.sgd.val_loss.map((_, i) => i + 1),
      y: info.curves.sgd.val_loss,
    },
    {
      name: 'Adam',
      color: 'var(--c2)',
      x: info.curves.adam.val_loss.map((_, i) => i + 1),
      y: info.curves.adam.val_loss,
    },
  ],
  table: true,
  label: 'Loss on held-out digits over 30 passes, SGD beside Adam',
});

choose('spirals');
onResize($('#wires').parentElement, wires);
onResize($('.surface'), () => redraw(false));
onTheme(() => {
  paintSeen();
  redraw(true);
});
onSeen(
  $('#sheet'),
  () => {
    if (!still() && !bench.epoch) setRunning(true);
  },
  '-120px',
);
