import { describe, expect, it } from 'vitest';
import { ablationEffect, exportExperiment, inputAttribution, outputSensitivity, parseExperiment } from './analysis';
import { Network } from './mlp';

const net = new Network(2, [
  { size: 3, activation: 'tanh' },
  { size: 1, activation: 'sigmoid' },
], 8);

describe('analysis', () => {
  it('output sensitivity matches finite differences on biases', () => {
    const x = [0.3, -0.6];
    const s = outputSensitivity(net, net.forward(x));
    const h = 1e-6;
    for (let j = 0; j < 3; j++) {
      const b = net.layers[0].b[j];
      net.layers[0].b[j] = b + h;
      const p = net.predict(x)[0];
      net.layers[0].b[j] = b - h;
      const m = net.predict(x)[0];
      net.layers[0].b[j] = b;
      expect(s[0][j]).toBeCloseTo((p - m) / (2 * h), 6);
    }
  });

  it('gradient × input attributions have one entry per feature', () => {
    const a = inputAttribution(net, net.forward([0.5, 0.5]));
    expect(a.length).toBe(2);
  });

  it('ablation effect does not mutate the original network', () => {
    const r = ablationEffect(net, [0.2, 0.1], 0, 1);
    expect(net.layers[0].ablated[1]).toBe(0);
    expect(r.after).not.toBe(r.before);
  });

  it('round-trips experiment files and rejects malformed ones', () => {
    const text = exportExperiment({ dataset: 'xor', noise: 0, features: ['x', 'y'], layers: [{ size: 3, activation: 'tanh' }, { size: 1, activation: 'sigmoid' }], loss: 'bce', optimizer: 'adam', lr: 0.03, batchSize: 10, l2: 0, seed: 8, params: Array.from(net.getFlat()) });
    expect(parseExperiment(text).dataset).toBe('xor');
    expect(() => parseExperiment('{')).toThrow('Not valid JSON');
    expect(() => parseExperiment('{"format":"x"}')).toThrow('Not a NeuralVerse');
    const bad = JSON.parse(text);
    bad.params = [1, 2, 3];
    expect(() => parseExperiment(JSON.stringify(bad))).toThrow('Weights do not match');
  });
});
