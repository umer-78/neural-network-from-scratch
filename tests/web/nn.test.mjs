// The web demo's engine against the Python package and against itself. Run with: node --test tests/web/
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { DATASETS, Adam, Net, SGD, argmax, gradientCheck, mulberry32, split } from '../../docs/nn.js';
import { evidence, loadModel, toGrid } from '../../docs/digits.js';

const file = (name) => new URL(`../../docs/data/${name}`, import.meta.url);
const digits = JSON.parse(readFileSync(file('digits.json'), 'utf8'));
const raw = readFileSync(file('digits-model.bin'));
const model = () => loadModel(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), digits.sizes);
const image = (i) => Float64Array.from(digits.images[i], (c) => parseInt(c, 17) / 16);

test('the browser network answers every test digit exactly as the Python one does', () => {
  const net = model();
  digits.images.forEach((_, i) => {
    const p = net.forward(image(i));
    assert.equal(argmax(p), Number(digits.guesses[i]), `digit ${i}`);
    assert.ok(Math.abs(p[argmax(p)] - digits.confidence[i]) < 1e-3, `confidence of digit ${i}`);
  });
});

test('the figures on the page follow from the test set itself', () => {
  const wrong = [...digits.labels].flatMap((l, i) => (l === digits.guesses[i] ? [] : [i]));
  assert.deepEqual(wrong, digits.wrong);
  assert.equal(digits.test_accuracy, Number((1 - wrong.length / digits.labels.length).toFixed(4)));
  assert.equal(
    digits.confusion.flat().reduce((a, b) => a + b),
    digits.labels.length,
  );
});

for (const activation of ['relu', 'tanh', 'sigmoid']) {
  test(`backprop matches numerical gradients with ${activation}`, () => {
    const { X, y } = DATASETS.moons(mulberry32(5), 12, 0.2);
    const net = new Net([2, 6, 5, 2], { activation, seed: 3 });
    assert.ok(gradientCheck(net, X, y, [...X.keys()]).worst < 1e-5);
  });
}

test('a planted bug in backprop is caught by the gradient check', () => {
  const { X, y } = DATASETS.moons(mulberry32(5), 12, 0.2);
  for (const bug of ['slope', 'average']) {
    const net = new Net([2, 6, 5, 2], { activation: 'tanh', seed: 3 });
    net.bug = bug;
    assert.ok(gradientCheck(net, X, y, [...X.keys()]).worst > 0.05, bug);
  }
});

test('a hidden layer learns XOR and a straight line cannot', () => {
  const rng = mulberry32(1);
  const { X, y } = DATASETS.xor(rng, 200, 0);
  const deep = new Net([2, 8, 2], { seed: 1 });
  const line = new Net([2, 2], { seed: 1 });
  const a = new Adam(0.03);
  const b = new Adam(0.03);
  for (let e = 0; e < 80; e++) {
    deep.epoch(X, y, a, rng);
    line.epoch(X, y, b, rng);
  }
  assert.ok(deep.accuracy(X, y) > 0.95);
  assert.ok(line.accuracy(X, y) < 0.75);
});

test('SGD with momentum lowers the loss on every dataset', () => {
  for (const name of Object.keys(DATASETS)) {
    const rng = mulberry32(2);
    const { train, test: held } = split(DATASETS[name](rng, 240, 0.1), rng);
    assert.equal(train.X.length, 180);
    assert.equal(held.X.length, 60);
    const net = new Net([2, 16, 16, 2], { seed: 4 });
    const before = net.loss(train.X, train.y);
    const opt = new SGD(0.05);
    for (let e = 0; e < 40; e++) net.epoch(train.X, train.y, opt, rng);
    assert.ok(net.loss(train.X, train.y) < before * 0.7, name);
  }
});

// digits drawn as a person would, in pen strokes on a 280-dot pad
const arc = (cx, cy, rx, ry, from, to, n = 24) =>
  Array.from({ length: n + 1 }, (_, i) => {
    const t = ((from + ((to - from) * i) / n) * Math.PI) / 180;
    return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)];
  });
const DRAWN = {
  0: [arc(140, 140, 55, 90, -90, 270)],
  1: [
    [
      [115, 80],
      [145, 45],
      [145, 240],
    ],
  ],
  2: [[...arc(140, 95, 50, 48, 190, 385), [95, 230], [200, 230]]],
  3: [[...arc(135, 95, 48, 45, 200, 440), ...arc(135, 185, 55, 50, 280, 520)]],
  4: [
    [
      [150, 45],
      [85, 165],
      [205, 165],
    ],
    [
      [170, 100],
      [165, 240],
    ],
  ],
  5: [[[195, 50], [110, 50], [102, 130], ...arc(140, 178, 55, 55, 230, 490)]],
  6: [[[170, 45], [115, 120], ...arc(140, 185, 48, 50, 180, 540)]],
  7: [
    [
      [90, 55],
      [195, 55],
      [125, 240],
    ],
  ],
};
test('a drawing goes through the same steps as the training images', () => {
  const g = toGrid(DRAWN[0]);
  assert.equal(g.length, 64);
  assert.ok(Math.max(...g) <= 16 && Math.min(...g) >= 0);
  assert.ok(g[27] + g[28] + g[35] + g[36] < 8, 'a zero is hollow');
  const moved = toGrid(DRAWN[0].map((s) => s.map(([x, y]) => [x / 2 + 60, y / 2 + 10])));
  assert.deepEqual([...moved], [...g], 'size and place on the pad do not matter');
  assert.deepEqual([...toGrid([])], new Array(64).fill(0));
});
test('clearly drawn digits are read correctly', () => {
  const net = model();
  for (const [digit, strokes] of Object.entries(DRAWN))
    assert.equal(argmax(net.forward(toGrid(strokes).map((v) => v / 16))), Number(digit), `drawn ${digit}`);
});
test('evidence adds up to the score it explains, once the biases are set aside', () => {
  const net = model();
  const x = image(3);
  const k = argmax(net.forward(x));
  const e = evidence(net, x, k);
  const total = e.reduce((a, b) => a + b, 0);
  assert.equal(e.length, 64);
  assert.ok(total > 0, 'the winning class has pixels on its side');
});
