import { describe, expect, it } from 'vitest';
import { classifyPath, networkLandscape, optimizePath, projectOnto, sampleSurface, SURFACES, SURFACE_NAMES } from './landscapes';
import { makeDataset } from './datasets';
import { Network } from './mlp';
import { Optimizer, type OptimizerName } from './optimizers';
import { Trainer } from './trainer';

describe('surfaces', () => {
  it.each(SURFACE_NAMES)('%s analytic gradient matches finite differences', (name) => {
    const s = SURFACES[name];
    for (const [x, y] of [[0.3, -0.4], [1.1, 0.7], [-0.9, 1.3]]) {
      const h = 1e-6;
      const [gx, gy] = s.grad(x, y);
      expect(gx).toBeCloseTo((s.f(x + h, y) - s.f(x - h, y)) / (2 * h), 3);
      expect(gy).toBeCloseTo((s.f(x, y + h) - s.f(x, y - h)) / (2 * h), 3);
    }
  });

  it('known minima have (near-)zero gradient', () => {
    for (const s of Object.values(SURFACES)) for (const [x, y] of s.minima) expect(Math.hypot(...s.grad(x, y))).toBeLessThan(1e-3);
  });

  it('samples a grid with finite heights', () => {
    const g = sampleSurface(SURFACES.rosenbrock, 20);
    expect(g.heights.length).toBe(400);
    expect(g.max).toBeGreaterThan(g.min);
  });
});

describe('optimizers', () => {
  it.each(['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adagrad'] as OptimizerName[])('%s minimises a convex bowl', (name) => {
    const lr = name === 'adagrad' ? 0.5 : name === 'sgd' || name === 'momentum' || name === 'nesterov' ? 0.05 : 0.05;
    const path = optimizePath(SURFACES.bowl, { name, lr }, 800);
    const last = path[path.length - 1];
    expect(Math.hypot(last.x, last.y)).toBeLessThan(0.05);
  });

  it('SGD on x² diverges when η > 1 and oscillates when 0.5 < η < 1', () => {
    expect(classifyPath(optimizePath(SURFACES.bowl, { name: 'sgd', lr: 1.05 }, 300), SURFACES.bowl)).toBe('diverged');
    const osc = optimizePath(SURFACES.bowl, { name: 'sgd', lr: 0.97 }, 40);
    expect(classifyPath(osc, SURFACES.bowl)).toBe('oscillating');
    expect(classifyPath(optimizePath(SURFACES.bowl, { name: 'sgd', lr: 0.1 }, 300), SURFACES.bowl)).toBe('converged');
  });

  it('momentum beats SGD on the ill-conditioned ravine', () => {
    const steps = 150;
    const sgd = optimizePath(SURFACES.ravine, { name: 'sgd', lr: 0.1 }, steps).at(-1)!;
    const mom = optimizePath(SURFACES.ravine, { name: 'momentum', lr: 0.1, beta1: 0.9 }, steps).at(-1)!;
    expect(mom.f).toBeLessThan(sgd.f);
  });

  it('Adam’s first step has magnitude ≈ lr in every coordinate (bias correction)', () => {
    const p = { value: new Float64Array([1, 1]), grad: new Float64Array([100, 0.001]) };
    new Optimizer({ name: 'adam', lr: 0.1 }).step([p]);
    expect(1 - p.value[0]).toBeCloseTo(0.1, 5);
    expect(1 - p.value[1]).toBeCloseTo(0.1, 3);
  });
});

describe('network loss landscape', () => {
  it('slices the real loss around the current weights, centred at the current loss', () => {
    const data = makeDataset('circles', 80, 0.05, 2);
    const net = new Network(2, [{ size: 4, activation: 'tanh' }, { size: 1, activation: 'sigmoid' }]);
    const t = new Trainer(net, data, [], { loss: 'bce', optimizer: { name: 'adam', lr: 0.05 }, batchSize: 16, l2: 0, features: ['x', 'y'] });
    for (let i = 0; i < 100; i++) t.trainStep();
    const n = 9;
    const L = networkLandscape(net, (p, probe) => t.lossAt(p, probe), n, 1);
    const centre = L.heights[Math.floor(n / 2) * n + Math.floor(n / 2)];
    expect(centre).toBeCloseTo(t.evaluate('train').loss, 4);
    const [a, b] = projectOnto(L.center, L.center, L.d1, L.d2);
    expect(a).toBeCloseTo(0);
    expect(b).toBeCloseTo(0);
    const moved = L.center.map((v, k) => v + 0.3 * L.d1[k] - 0.2 * L.d2[k]);
    const [a2, b2] = projectOnto(moved, L.center, L.d1, L.d2);
    expect(a2).toBeCloseTo(0.3);
    expect(b2).toBeCloseTo(-0.2);
  });
});
