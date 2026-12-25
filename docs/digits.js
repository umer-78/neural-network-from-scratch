// The trained digits network (models/digits.npz, exported by tools/export_demo.py) and the steps that
// turn a drawing into the 8x8 image it was trained on.
import { Net } from './nn.js';

export function loadModel(buffer, sizes) {
  const all = new Float32Array(buffer);
  const net = new Net(sizes);
  let at = 0;
  for (let l = 0; l < net.depth; l++)
    for (const p of [net.W[l], net.b[l]]) {
      p.set(all.subarray(at, at + p.length));
      at += p.length;
    }
  if (at !== all.length) throw new Error(`the weights file holds ${all.length} numbers, the network needs ${at}`);
  return net;
}

// The UCI images are 32x32 black-and-white bitmaps cut into 4x4 blocks, each pixel of the 8x8 image being
// the number of inked dots in its block (0 to 16). A drawing goes the same way: scale the strokes to the
// full height, centre them, ink a 32x32 bitmap, count the blocks.
export function toGrid(strokes, pen = 5.4) {
  const pts = strokes.flat();
  const grid = new Float64Array(64);
  if (!pts.length) return grid;
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  const w = x1 - x0;
  const h = y1 - y0;
  const room = 32 - pen;
  const k = Math.min(room / Math.max(h, 1e-6), (25 - pen) / Math.max(w, 1e-6));
  const scale = Math.max(w, h) < 1e-6 ? 0 : k;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const r2 = (pen / 2) ** 2;
  const at = ([x, y]) => [16 + (x - cx) * scale, 16 + (y - cy) * scale];
  const ink = new Uint8Array(1024);
  for (const s of strokes) {
    const p = s.map(at);
    for (let i = 0; i < p.length; i++) {
      const [ax, ay] = p[Math.max(0, i - 1)];
      const [bx, by] = p[i];
      const dx = bx - ax;
      const dy = by - ay;
      const len = dx * dx + dy * dy;
      const lo = (a, b) => Math.max(0, Math.floor(Math.min(a, b) - pen));
      const hi = (a, b) => Math.min(31, Math.ceil(Math.max(a, b) + pen));
      for (let y = lo(ay, by); y <= hi(ay, by); y++)
        for (let x = lo(ax, bx); x <= hi(ax, bx); x++) {
          const px = x + 0.5 - ax;
          const py = y + 0.5 - ay;
          const u = len ? Math.max(0, Math.min(1, (px * dx + py * dy) / len)) : 0;
          if ((px - u * dx) ** 2 + (py - u * dy) ** 2 <= r2) ink[y * 32 + x] = 1;
        }
    }
  }
  for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) if (ink[y * 32 + x]) grid[(y >> 2) * 8 + (x >> 2)]++;
  return grid;
}

// Which pixels argued for class k: the gradient of that class's score, carried back to the input by the
// same backward pass training uses, times the pixel.
export function evidence(net, x, k) {
  net.forward(x);
  const d = net.delta[net.depth];
  d.fill(0);
  d[k] = 1;
  const keep = [net.dW, net.db];
  net.dW = net.dW.map((g) => new Float64Array(g.length));
  net.db = net.db.map((g) => new Float64Array(g.length));
  net.backward();
  [net.dW, net.db] = keep;
  return Float64Array.from(net.delta[0], (g, i) => g * x[i]);
}
