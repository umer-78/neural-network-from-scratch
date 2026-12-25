// The browser half of nnscratch: the same layers, loss and optimisers as src/nnscratch, on typed arrays.
// Dense -> activation -> ... -> Dense -> softmax, cross-entropy whose gradient at the last layer is p - y,
// gradients averaged over the batch. No library underneath. tests/web checks it against the Python package.

export function mulberry32(a) {
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gaussian(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

// each activation: its value, and its slope written in terms of the input z and the output a
export const ACTIVATIONS = {
  relu: { f: (z) => (z > 0 ? z : 0), d: (z) => (z > 0 ? 1 : 0) },
  tanh: { f: Math.tanh, d: (z, a) => 1 - a * a },
  sigmoid: { f: (z) => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z)))), d: (z, a) => a * (1 - a) },
};

export class Net {
  constructor(sizes, { activation = 'relu', seed = 0 } = {}) {
    if (sizes.length < 2) throw new Error('a network needs an input and an output size');
    this.sizes = sizes.slice();
    this.activation = activation;
    this.act = ACTIVATIONS[activation];
    if (!this.act) throw new Error(`unknown activation ${activation}`);
    const rng = mulberry32(seed + 1);
    this.W = [];
    this.b = [];
    this.dW = [];
    this.db = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const [n, m] = [sizes[l], sizes[l + 1]];
      const scale = Math.sqrt((activation === 'relu' ? 2 : 1) / n); // He for ReLU, Xavier for tanh and sigmoid
      this.W.push(Float64Array.from({ length: n * m }, () => gaussian(rng) * scale));
      this.b.push(new Float64Array(m));
      this.dW.push(new Float64Array(n * m));
      this.db.push(new Float64Array(m));
    }
    this.z = sizes.slice(1).map((m) => new Float64Array(m));
    this.a = sizes.map((m) => new Float64Array(m));
    this.delta = sizes.map((m) => new Float64Array(m));
  }

  get depth() {
    return this.W.length;
  }
  get params() {
    return this.W.reduce((s, w) => s + w.length, 0) + this.b.reduce((s, b) => s + b.length, 0);
  }

  // one sample; returns the class probabilities (a view that the next call overwrites)
  forward(x) {
    this.a[0].set(x);
    for (let l = 0; l < this.depth; l++) {
      const inp = this.a[l];
      const W = this.W[l];
      const b = this.b[l];
      const z = this.z[l];
      const out = this.a[l + 1];
      const m = out.length;
      z.set(b);
      for (let i = 0; i < inp.length; i++) {
        const v = inp[i];
        if (v) for (let j = 0, k = i * m; j < m; j++, k++) z[j] += v * W[k];
      }
      if (l < this.depth - 1) for (let j = 0; j < m; j++) out[j] = this.act.f(z[j]);
      else {
        let top = -Infinity;
        let sum = 0;
        for (const v of z) if (v > top) top = v;
        for (let j = 0; j < m; j++) sum += out[j] = Math.exp(z[j] - top);
        for (let j = 0; j < m; j++) out[j] /= sum;
      }
    }
    return this.a[this.depth];
  }

  // chain rule, last layer first. `delta[depth]` must hold dL/dz of the output; adds into dW and db,
  // and leaves dL/dx in delta[0]
  backward() {
    for (let l = this.depth - 1; l >= 0; l--) {
      const inp = this.a[l];
      const d = this.delta[l + 1];
      const W = this.W[l];
      const dW = this.dW[l];
      const db = this.db[l];
      const back = this.delta[l];
      const m = d.length;
      for (let j = 0; j < m; j++) db[j] += d[j];
      for (let i = 0; i < inp.length; i++) {
        let s = 0;
        for (let j = 0, k = i * m; j < m; j++, k++) {
          dW[k] += inp[i] * d[j];
          s += W[k] * d[j];
        }
        back[i] = l > 0 && this.bug !== 'slope' ? s * this.act.d(this.z[l - 1][i], inp[i]) : s;
      }
    }
  }

  // average loss over the samples `idx`, with the averaged gradients left in dW and db
  gradients(X, y, idx) {
    for (const g of [...this.dW, ...this.db]) g.fill(0);
    let loss = 0;
    for (const s of idx) {
      const p = this.forward(X[s]);
      const d = this.delta[this.depth];
      loss -= Math.log(Math.max(p[y[s]], 1e-12));
      for (let j = 0; j < p.length; j++) d[j] = p[j] - (j === y[s] ? 1 : 0);
      this.backward();
    }
    const n = this.bug === 'average' ? 1 : idx.length;
    for (const g of [...this.dW, ...this.db]) for (let i = 0; i < g.length; i++) g[i] /= n;
    return loss / idx.length;
  }

  loss(X, y, idx = X.keys()) {
    let sum = 0;
    let n = 0;
    for (const s of idx) {
      sum -= Math.log(Math.max(this.forward(X[s])[y[s]], 1e-12));
      n++;
    }
    return n ? sum / n : 0;
  }
  accuracy(X, y) {
    let hit = 0;
    X.forEach((x, i) => {
      if (argmax(this.forward(x)) === y[i]) hit++;
    });
    return X.length ? hit / X.length : 0;
  }
  epoch(X, y, optimiser, rng, batch = 16) {
    const order = shuffle(X.length, rng);
    let total = 0;
    let steps = 0;
    for (let s = 0; s < order.length; s += batch) {
      total += this.gradients(X, y, order.slice(s, s + batch));
      optimiser.step(this);
      steps++;
    }
    return total / Math.max(1, steps);
  }
}

const tensors = (net) =>
  net.W.flatMap((w, l) => [
    [w, net.dW[l]],
    [net.b[l], net.db[l]],
  ]);

export class SGD {
  constructor(lr = 0.1, momentum = 0.9) {
    this.lr = lr;
    this.momentum = momentum;
    this.v = null;
  }
  step(net) {
    const all = tensors(net);
    this.v ??= all.map(([p]) => new Float64Array(p.length));
    all.forEach(([p, g], t) => {
      const v = this.v[t];
      for (let i = 0; i < p.length; i++) p[i] += v[i] = this.momentum * v[i] - this.lr * g[i];
    });
  }
}
export class Adam {
  constructor(lr = 0.01, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
    Object.assign(this, { lr, b1, b2, eps, t: 0, m: null, v: null });
  }
  step(net) {
    const all = tensors(net);
    const { lr, b1, b2, eps } = this;
    this.m ??= all.map(([p]) => new Float64Array(p.length));
    this.v ??= all.map(([p]) => new Float64Array(p.length));
    this.t++;
    const c1 = 1 - b1 ** this.t;
    const c2 = 1 - b2 ** this.t;
    all.forEach(([p, g], t) => {
      const m = this.m[t];
      const v = this.v[t];
      for (let i = 0; i < p.length; i++) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
      }
    });
  }
}

export function argmax(a) {
  let k = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i;
  return k;
}
export function shuffle(n, rng) {
  const o = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [o[i], o[j]] = [o[j], o[i]];
  }
  return o;
}

// Central differences, as in gradcheck.py: nudge one weight both ways, see how the loss moves, and
// compare with what backprop said. Returns one row per parameter plus the worst relative error.
export function gradientCheck(net, X, y, idx, eps = 1e-6) {
  net.gradients(X, y, idx);
  const analytic = tensors(net).map(([, g]) => g.slice());
  const rows = [];
  let worst = 0;
  tensors(net).forEach(([p], t) => {
    for (let i = 0; i < p.length; i++) {
      const was = p[i];
      p[i] = was + eps;
      const up = net.loss(X, y, idx);
      p[i] = was - eps;
      const down = net.loss(X, y, idx);
      p[i] = was;
      const numeric = (up - down) / (2 * eps);
      const a = analytic[t][i];
      // the loss is only good to about 1e-16, so the measured slope is only good to about 1e-9
      const gap = Math.abs(a - numeric);
      const error = gap < 1e-9 ? 0 : gap / Math.max(Math.abs(a) + Math.abs(numeric), 1e-12);
      if (error > worst) worst = error;
      rows.push({ layer: t >> 1, kind: t % 2 ? 'bias' : 'weight', analytic: a, numeric, error });
    }
  });
  return { rows, worst };
}

// 2-D toy problems, all inside roughly [-1, 1]
export const DATASETS = {
  xor: (rng, n, noise) =>
    many(n, () => {
      const x = rng() * 2 - 1;
      const y = rng() * 2 - 1;
      const label = x * y > 0 ? 1 : 0;
      return [x + gaussian(rng) * noise * 0.4, y + gaussian(rng) * noise * 0.4, label];
    }),
  circles: (rng, n, noise) =>
    many(n, (i) => {
      const label = i % 2;
      const r = label ? 0.32 * Math.sqrt(rng()) : 0.68 + rng() * 0.24;
      const t = rng() * 2 * Math.PI;
      return [Math.cos(t) * r + gaussian(rng) * noise * 0.5, Math.sin(t) * r + gaussian(rng) * noise * 0.5, label];
    }),
  moons: (rng, n, noise) =>
    many(n, (i) => {
      const label = i % 2;
      const t = Math.PI * rng();
      const [x, y] = label ? [1 - Math.cos(t), 0.5 - Math.sin(t)] : [Math.cos(t), Math.sin(t)];
      return [(x - 0.5) / 1.6 + gaussian(rng) * noise * 0.5, (y - 0.25) / 1.1 + gaussian(rng) * noise * 0.5, label];
    }),
  spirals: (rng, n, noise) =>
    many(n, (i) => {
      const label = i % 2;
      const u = Math.sqrt(rng());
      const t = u * 1.55 * 2 * Math.PI + label * Math.PI;
      return [
        Math.cos(t) * u * 0.95 + gaussian(rng) * noise * 0.3,
        Math.sin(t) * u * 0.95 + gaussian(rng) * noise * 0.3,
        label,
      ];
    }),
};
function many(n, f) {
  const X = [];
  const y = [];
  for (let i = 0; i < n; i++) {
    const [a, b, c] = f(i);
    X.push([a, b]);
    y.push(c);
  }
  return { X, y };
}
// three quarters to learn from, a quarter held back to score with
export function split({ X, y }, rng, share = 0.75) {
  const o = shuffle(X.length, rng);
  const cut = Math.round(X.length * share);
  const pick = (ids) => ({ X: ids.map((i) => X[i]), y: ids.map((i) => y[i]) });
  return { train: pick(o.slice(0, cut)), test: pick(o.slice(cut)) };
}
