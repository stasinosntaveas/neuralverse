import { describe, expect, it } from 'vitest';
import { ACTIVATIONS, ACTIVATION_NAMES } from './activations';
import { makeDataset, split } from './datasets';
import { lossValue, Network } from './mlp';
import { Trainer, decisionGrid } from './trainer';

describe('activations', () => {
  it.each(ACTIVATION_NAMES)('%s derivative matches finite differences', (name) => {
    const a = ACTIVATIONS[name];
    for (const z of [-2.3, -0.7, 0.4, 1.9]) {
      const h = 1e-5;
      const num = (a.f(z + h) - a.f(z - h)) / (2 * h);
      expect(a.df(z)).toBeCloseTo(num, 4);
    }
  });
});

describe('Network', () => {
  it('computes z = Wa + b by hand for a tiny network', () => {
    const net = new Network(2, [{ size: 1, activation: 'linear' }]);
    net.layers[0].W.set([0.5, -2]);
    net.layers[0].b.set([0.25]);
    expect(net.predict([2, 1])[0]).toBeCloseTo(0.5 * 2 - 2 * 1 + 0.25);
  });

  it.each(['bce', 'mse'] as const)('backprop gradients match numerical gradients (%s)', (loss) => {
    const net = new Network(3, [
      { size: 4, activation: 'tanh' },
      { size: 3, activation: 'gelu' },
      { size: 1, activation: 'sigmoid' },
    ], 3);
    const x = [0.3, -0.8, 0.5];
    const y = 1;
    net.zeroGrad();
    net.backward(net.forward(x), [y], loss);
    const analytic = net.params().flatMap((p) => Array.from(p.grad));
    const theta = net.getFlat();
    const h = 1e-6;
    theta.forEach((_, k) => {
      const plus = Float64Array.from(theta);
      plus[k] += h;
      net.setFlat(plus);
      const lp = lossValue(net.predict(x)[0], y, loss);
      const minus = Float64Array.from(theta);
      minus[k] -= h;
      net.setFlat(minus);
      const lm = lossValue(net.predict(x)[0], y, loss);
      expect(analytic[k]).toBeCloseTo((lp - lm) / (2 * h), 5);
    });
  });

  it('ablating a neuron zeroes its activation and its gradient flow', () => {
    const net = new Network(2, [
      { size: 3, activation: 'relu' },
      { size: 1, activation: 'sigmoid' },
    ]);
    net.layers[0].ablated[1] = 1;
    const tr = net.forward([0.4, 0.9]);
    expect(tr.a[1][1]).toBe(0);
    net.zeroGrad();
    const { delta } = net.backward(tr, [1], 'bce');
    expect(delta[0][1]).toBe(0);
    expect(net.layers[0].dW[2]).toBe(0);
    expect(net.layers[0].dW[3]).toBe(0);
  });

  it('round-trips parameters through flat vectors and clones independently', () => {
    const net = new Network(2, [{ size: 3, activation: 'relu' }, { size: 1, activation: 'sigmoid' }]);
    const flat = net.getFlat();
    expect(flat.length).toBe(net.numParams());
    const c = net.clone();
    c.layers[0].W[0] += 1;
    expect(net.layers[0].W[0]).not.toBe(c.layers[0].W[0]);
    net.setFlat(flat);
    expect(Array.from(net.getFlat())).toEqual(Array.from(flat));
  });
});

describe('Trainer', () => {
  it('learns XOR to high accuracy with Adam', () => {
    const data = makeDataset('xor', 300, 0, 1);
    const { train, test } = split(data, 0.2);
    const net = new Network(2, [
      { size: 8, activation: 'tanh' },
      { size: 1, activation: 'sigmoid' },
    ], 2);
    const t = new Trainer(net, train, test, { loss: 'bce', optimizer: { name: 'adam', lr: 0.03 }, batchSize: 16, l2: 0, features: ['x', 'y'] });
    const before = t.evaluate('train').loss;
    for (let i = 0; i < 1500; i++) t.trainStep();
    const after = t.evaluate('test');
    expect(after.loss).toBeLessThan(before);
    expect(after.acc).toBeGreaterThan(0.93);
    expect(t.snapshots.length).toBeGreaterThan(2);
    expect(t.lastUpdate.some((v) => v !== 0)).toBe(true);
  });

  it('L2 regularisation shrinks the weight norm', () => {
    const data = makeDataset('gaussians', 200, 0.1, 5);
    const run = (l2: number) => {
      const net = new Network(2, [{ size: 6, activation: 'relu' }, { size: 1, activation: 'sigmoid' }], 9);
      const t = new Trainer(net, data, [], { loss: 'bce', optimizer: { name: 'sgd', lr: 0.3 }, batchSize: 20, l2, features: ['x', 'y'] });
      for (let i = 0; i < 600; i++) t.trainStep();
      return net.layers.reduce((s, l) => s + l.W.reduce((a, w) => a + w * w, 0), 0);
    };
    expect(run(0.05)).toBeLessThan(run(0));
  });

  it('produces a decision grid of probabilities', () => {
    const net = new Network(2, [{ size: 4, activation: 'relu' }, { size: 1, activation: 'sigmoid' }]);
    const g = decisionGrid(net, ['x', 'y'], 16);
    expect(g.length).toBe(256);
    expect(g.every((v) => v > 0 && v < 1)).toBe(true);
  });
});

describe('datasets', () => {
  it('are deterministic, balanced and inside [-1, 1]²', () => {
    for (const name of ['circles', 'xor', 'spiral', 'moons', 'gaussians', 'checker'] as const) {
      const a = makeDataset(name, 200, 0.05, 7);
      const b = makeDataset(name, 200, 0.05, 7);
      expect(a).toEqual(b);
      expect(a.every((p) => Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1)).toBe(true);
      const ones = a.filter((p) => p.label === 1).length;
      expect(ones).toBeGreaterThan(60);
      expect(ones).toBeLessThan(140);
    }
  });
});
