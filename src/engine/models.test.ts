import { describe, expect, it } from 'vitest';
import { makeCorpus, tokenize } from './corpus';
import { makeShapesDataset, TinyCNN, convolve, CONV, argmax } from './cnn';
import { logDensity, makeSchedule, MIXTURES, meanNearestDistance, sampleForward, sampleReverse, score } from './diffusion';
import { analogy, learnEmbeddings, nearest, project3d, vectorOf } from './embeddings';
import { add, cosine, layerNormRows, mat, matmul, pca, softmaxRows, symmetricEigen, transpose } from './linalg';
import { defaultWorld, envStep, QLearner, valueIteration } from './rl';
import { positionalEncoding, TinyTransformer } from './transformer';
import { Rng } from './rng';

describe('linalg', () => {
  it('multiplies, transposes and normalises', () => {
    const a = mat(2, 3, [1, 2, 3, 4, 5, 6]);
    const b = mat(3, 2, [7, 8, 9, 10, 11, 12]);
    expect(Array.from(matmul(a, b).data)).toEqual([58, 64, 139, 154]);
    expect(Array.from(transpose(a).data)).toEqual([1, 4, 2, 5, 3, 6]);
    const s = softmaxRows(mat(1, 3, [1, 2, -Infinity]));
    expect(s.data[2]).toBe(0);
    expect(s.data[0] + s.data[1]).toBeCloseTo(1);
    const ln = layerNormRows(a, new Float64Array(3).fill(1), new Float64Array(3));
    expect(ln.data[0] + ln.data[1] + ln.data[2]).toBeCloseTo(0);
  });

  it('eigendecomposes a symmetric matrix', () => {
    const A = mat(3, 3, [4, 1, 0, 1, 3, 1, 0, 1, 2]);
    const { values, vectors } = symmetricEigen(A);
    for (let c = 0; c < 3; c++) {
      const v = [0, 1, 2].map((r) => vectors.data[r * 3 + c]);
      const Av = [0, 1, 2].map((r) => A.data[r * 3] * v[0] + A.data[r * 3 + 1] * v[1] + A.data[r * 3 + 2] * v[2]);
      Av.forEach((x, i) => expect(x).toBeCloseTo(values[c] * v[i], 8));
    }
    expect(values[0]).toBeGreaterThanOrEqual(values[1]);
  });

  it('PCA finds the dominant direction', () => {
    const rng = new Rng(1);
    const X = mat(200, 2);
    for (let i = 0; i < 200; i++) {
      const t = rng.normal() * 3;
      X.data[2 * i] = t + rng.normal() * 0.1;
      X.data[2 * i + 1] = t + rng.normal() * 0.1;
    }
    const { components, explained } = pca(X, 2);
    expect(explained[0]).toBeGreaterThan(0.99);
    expect(Math.abs(cosine([components.data[0], components.data[2]], [1, 1]))).toBeGreaterThan(0.99);
  });
});

describe('TinyTransformer', () => {
  const corpus = makeCorpus(120);
  const vocab = Array.from(new Set(corpus.flatMap(tokenize)));
  const model = new TinyTransformer(vocab);

  it('keeps every intermediate tensor with the right shapes', () => {
    const tr = model.run('The cat sat on the mat because it was tired.');
    const T = tr.tokens.length;
    expect(tr.tokens).toEqual(['the', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired', '.']);
    expect(tr.blocks).toHaveLength(2);
    const h = tr.blocks[0].heads[0];
    expect(h.Q.rows).toBe(T);
    expect(h.Q.cols).toBe(model.dHead);
    expect(h.attn.rows).toBe(T);
    expect(tr.probs.cols).toBe(model.vocab.size);
    expect(Array.from(tr.x0.data)).toEqual(Array.from(add(tr.embed, tr.pos).data));
  });

  it('attention is causal and each row is a probability distribution', () => {
    const tr = model.run('the dog ran in the park .');
    for (const b of tr.blocks)
      for (const h of b.heads) {
        const T = h.attn.rows;
        for (let i = 0; i < T; i++) {
          let s = 0;
          for (let j = 0; j < T; j++) {
            s += h.attn.data[i * T + j];
            if (j > i) expect(h.attn.data[i * T + j]).toBe(0);
          }
          expect(s).toBeCloseTo(1, 10);
        }
      }
  });

  it('changing a later token never changes earlier positions (causality end-to-end)', () => {
    const a = model.run('the cat sat on the mat');
    const b = model.run('the cat sat on the bed');
    const V = a.logits.cols;
    for (let k = 0; k < 5 * V; k++) expect(a.logits.data[k]).toBeCloseTo(b.logits.data[k], 12);
  });

  it('positional encodings are bounded sinusoids', () => {
    const pe = positionalEncoding(10, 8);
    expect(pe.data[0]).toBe(0);
    expect(pe.data[1]).toBe(1);
    expect(pe.data.every((v) => Math.abs(v) <= 1)).toBe(true);
  });

  it('training the readout reduces next-token loss and learns corpus structure', () => {
    const m = new TinyTransformer(vocab);
    const losses = m.trainReadout(corpus, 60, 0.05);
    expect(losses.at(-1)!).toBeLessThan(losses[0] * 0.6);
    const top = m.predictNext('the cat sat on the', 8).map((p) => p.token);
    expect(top.some((t) => ['mat', 'chair', 'bed', 'floor', 'table'].includes(t))).toBe(true);
  });
});

describe('TinyCNN', () => {
  it('convolve matches a manual computation', () => {
    const img = Float64Array.from({ length: 16 }, (_, i) => i);
    const k = Float64Array.from([0, 0, 0, 0, 1, 0, 0, 0, 0]);
    expect(Array.from(convolve(img, 4, k))).toEqual([5, 6, 9, 10]);
  });

  it('backprop matches numerical gradients for kernels and dense weights', () => {
    const cnn = new TinyCNN(3, 2);
    const [img] = makeShapesDataset(1, 5);
    const y = img.label;
    const lossOf = () => -Math.log(cnn.forward(img.pixels).probs[y]);
    const tr = cnn.forward(img.pixels);
    const d = Float64Array.from(tr.probs);
    d[y] -= 1;
    const g = cnn.backward(tr, d);
    const h = 1e-6;
    for (const t of [0, 4, 8]) {
      const orig = cnn.kernels[1][t];
      cnn.kernels[1][t] = orig + h;
      const lp = lossOf();
      cnn.kernels[1][t] = orig - h;
      const lm = lossOf();
      cnn.kernels[1][t] = orig;
      expect(g.gK[1][t]).toBeCloseTo((lp - lm) / (2 * h), 5);
    }
    for (const k of [0, 50, 100]) {
      const orig = cnn.W[k];
      cnn.W[k] = orig + h;
      const lp = lossOf();
      cnn.W[k] = orig - h;
      const lm = lossOf();
      cnn.W[k] = orig;
      expect(g.gW[k]).toBeCloseTo((lp - lm) / (2 * h), 5);
    }
  });

  it('learns to classify synthetic shapes and yields a Grad-CAM map', () => {
    const train = makeShapesDataset(240, 1);
    const test = makeShapesDataset(80, 99);
    const cnn = new TinyCNN(6, 4);
    const rng = new Rng(2);
    for (let e = 0; e < 12; e++) cnn.trainEpoch(train, 0.05, 16, rng);
    const acc = test.filter((im) => argmax(cnn.forward(im.pixels).probs) === im.label).length / test.length;
    expect(acc).toBeGreaterThan(0.8);
    const cam = cnn.gradCam(cnn.forward(test[0].pixels), test[0].label);
    expect(cam.length).toBe(CONV * CONV);
    expect(Math.max(...cam)).toBeLessThanOrEqual(1);
  });
});

describe('diffusion', () => {
  const mix = MIXTURES.ring.make();

  it('schedules decay ᾱ from 1 toward 0', () => {
    for (const s of ['linear', 'cosine'] as const) {
      const { alphaBar } = makeSchedule(s, 100);
      expect(alphaBar[0]).toBe(1);
      expect(alphaBar[100]).toBeLessThan(0.01);
      for (let t = 1; t <= 100; t++) expect(alphaBar[t]).toBeLessThan(alphaBar[t - 1]);
    }
  });

  it('the score equals the gradient of the log-density', () => {
    const h = 1e-5;
    for (const ab of [0.9, 0.3, 0.02]) {
      const [sx, sy] = score(mix, 0.7, -0.4, ab);
      expect(sx).toBeCloseTo((logDensity(mix, 0.7 + h, -0.4, ab) - logDensity(mix, 0.7 - h, -0.4, ab)) / (2 * h), 4);
      expect(sy).toBeCloseTo((logDensity(mix, 0.7, -0.4 + h, ab) - logDensity(mix, 0.7, -0.4 - h, ab)) / (2 * h), 4);
    }
  });

  it.each(['ddpm', 'ddim'] as const)('%s reverse process turns noise into data', (method) => {
    const run = sampleReverse(mix, 300, 100, 'cosine', method, 4);
    expect(meanNearestDistance(mix, run.frames[100])).toBeGreaterThan(0.4);
    expect(meanNearestDistance(mix, run.frames[0])).toBeLessThan(0.2);
  });

  it('the forward process destroys structure', () => {
    const run = sampleForward(mix, 300, 100, 'linear');
    expect(meanNearestDistance(mix, run.frames[0])).toBeLessThan(0.2);
    expect(meanNearestDistance(mix, run.frames[100])).toBeGreaterThan(0.4);
  });
});

describe('reinforcement learning', () => {
  it('environment handles walls, pits and the goal', () => {
    const w = defaultWorld();
    expect(envStep(w, w.start, 0).next).toBe(w.start); // bump into the top edge
    const goal = w.cells.indexOf('goal');
    expect(envStep(w, goal - w.w, 2)).toEqual({ next: goal, reward: 10, done: true });
  });

  it('Q-learning discovers a path to the goal that agrees with value iteration', () => {
    const w = defaultWorld();
    const q = new QLearner(w, { alpha: 0.5, gamma: 0.95, epsilon: 0.2, maxSteps: 200 }, 7);
    for (let i = 0; i < 60000; i++) q.tick();
    const path = q.greedyPath();
    expect(w.cells[path.at(-1)!]).toBe('goal');
    const V = valueIteration(w, 0.95);
    expect(q.maxQ(w.start)).toBeCloseTo(V[w.start], 0);
  });
});

describe('embeddings', () => {
  const space = learnEmbeddings(makeCorpus(400), 16);

  it('clusters words by meaning from co-occurrence alone', () => {
    const nn = nearest(space, vectorOf(space, 'cat')!, 6, ['cat']).map((r) => r.word);
    const animals = ['dog', 'bird', 'horse', 'mouse', 'rabbit'];
    expect(nn.filter((w) => animals.includes(w)).length).toBeGreaterThanOrEqual(3);
    const fnn = nearest(space, vectorOf(space, 'bread')!, 6, ['bread']).map((r) => r.word);
    expect(fnn.filter((w) => ['apple', 'cheese', 'soup', 'rice', 'cake'].includes(w)).length).toBeGreaterThanOrEqual(3);
  });

  it('solves king − man + woman ≈ queen and supports 3-D projection', () => {
    expect(analogy(space, 'king', 'man', 'woman', 3)!.map((r) => r.word)).toContain('queen');
    expect(analogy(space, 'nope', 'dog', 'king')).toBeNull();
    const { points, explained } = project3d(space);
    expect(points.rows).toBe(space.words.length);
    expect(points.cols).toBe(3);
    expect(explained[0]).toBeGreaterThan(0);
  });
});

describe('t-SNE', () => {
  it('keeps semantic neighbours together in 3-D', async () => {
    const { tsne } = await import('./embeddings');
    const space = learnEmbeddings(makeCorpus(400), 16);
    const Y = tsne(space.vectors, 3, 8, 400);
    const animals = ['dog', 'bird', 'horse', 'mouse', 'rabbit'];
    const i = space.words.indexOf('cat');
    const dist = (a: number, b: number) => Math.hypot(...Array.from(Y[a], (v, k) => v - Y[b][k]));
    const ranked = space.words.map((w, j) => ({ w, d: dist(i, j) })).filter((r) => r.w !== 'cat').sort((a, b) => a.d - b.d);
    expect(ranked.slice(0, 5).filter((r) => animals.includes(r.w)).length).toBeGreaterThanOrEqual(3);
  });
});
