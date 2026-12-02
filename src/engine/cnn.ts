import { Rng } from './rng';

/** The image classes in the synthetic shapes dataset. */
export const SHAPE_CLASSES = ['circle', 'square', 'triangle', 'cross'] as const;
export type ShapeClass = (typeof SHAPE_CLASSES)[number];

export const IMG = 16;

export interface Image {
  pixels: Float64Array; // IMG×IMG, values in [0, 1]
  label: number;
}

/** Rasterises a random shape outline with random position, size, stroke and noise. */
export function makeShape(label: number, rng: Rng, noise = 0.08): Image {
  const px = new Float64Array(IMG * IMG);
  const cx = IMG / 2 + rng.uniform(-2, 2);
  const cy = IMG / 2 + rng.uniform(-2, 2);
  const r = rng.uniform(3.5, 6);
  const w = rng.uniform(0.7, 1.3);
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      const dx = x + 0.5 - cx;
      const dy = y + 0.5 - cy;
      let d: number;
      switch (SHAPE_CLASSES[label]) {
        case 'circle':
          d = Math.abs(Math.hypot(dx, dy) - r);
          break;
        case 'square':
          d = Math.abs(Math.max(Math.abs(dx), Math.abs(dy)) - r * 0.85);
          break;
        case 'triangle': {
          // Distance to the edges of an upward-pointing triangle.
          const h = r * 1.6;
          const top: [number, number] = [0, -h * 0.6];
          const left: [number, number] = [-r, h * 0.4];
          const right: [number, number] = [r, h * 0.4];
          d = Math.min(segDist(dx, dy, top, left), segDist(dx, dy, left, right), segDist(dx, dy, right, top));
          break;
        }
        default: {
          const a = r * 0.9;
          d = Math.min(segDist(dx, dy, [-a, -a], [a, a]), segDist(dx, dy, [-a, a], [a, -a]));
        }
      }
      const v = Math.max(0, 1 - Math.max(0, d - w * 0.5) / 0.9);
      px[y * IMG + x] = Math.min(1, Math.max(0, v + rng.normal() * noise));
    }
  }
  return { pixels: px, label };
}

function segDist(px: number, py: number, a: [number, number], b: [number, number]): number {
  const vx = b[0] - a[0];
  const vy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((px - a[0]) * vx + (py - a[1]) * vy) / (vx * vx + vy * vy)));
  return Math.hypot(px - a[0] - t * vx, py - a[1] - t * vy);
}

export function makeShapesDataset(n: number, seed = 9): Image[] {
  const rng = new Rng(seed);
  return Array.from({ length: n }, (_, i) => makeShape(i % SHAPE_CLASSES.length, rng));
}

export interface CnnTrace {
  input: Float64Array;
  /** conv[k] is the (IMG−2)² pre-activation feature map of filter k. */
  conv: Float64Array[];
  relu: Float64Array[];
  /** pooled[k] is the 7×7 max-pooled map of filter k. */
  pooled: Float64Array[];
  /** Index into relu[k] of each pooled cell's argmax (for backprop). */
  poolIdx: Int32Array[];
  logits: Float64Array;
  probs: Float64Array;
}

export const CONV = IMG - 2; // 14
export const POOL = CONV / 2; // 7

/**
 * A small convolutional network: conv 3×3 (K filters, valid) → ReLU → 2×2 max-pool → dense → softmax.
 * Trained in the browser with hand-written backpropagation.
 */
export class TinyCNN {
  K: number;
  kernels: Float64Array[]; // K × 9
  kBias: Float64Array;
  W: Float64Array; // classes × (K·49)
  b: Float64Array;
  readonly classes = SHAPE_CLASSES.length;

  constructor(K = 6, seed = 4) {
    this.K = K;
    const rng = new Rng(seed);
    this.kernels = Array.from({ length: K }, () => Float64Array.from({ length: 9 }, () => rng.normal() * Math.sqrt(2 / 9)));
    this.kBias = new Float64Array(K);
    const feat = K * POOL * POOL;
    this.W = Float64Array.from({ length: this.classes * feat }, () => rng.normal() * Math.sqrt(1 / feat));
    this.b = new Float64Array(this.classes);
  }

  get featureSize(): number {
    return this.K * POOL * POOL;
  }

  forward(input: Float64Array): CnnTrace {
    const conv: Float64Array[] = [];
    const relu: Float64Array[] = [];
    const pooled: Float64Array[] = [];
    const poolIdx: Int32Array[] = [];
    for (let k = 0; k < this.K; k++) {
      const c = convolve(input, IMG, this.kernels[k], this.kBias[k]);
      const r = c.map((v) => (v > 0 ? v : 0));
      const p = new Float64Array(POOL * POOL);
      const pi = new Int32Array(POOL * POOL);
      for (let y = 0; y < POOL; y++) {
        for (let x = 0; x < POOL; x++) {
          let best = -Infinity;
          let bi = 0;
          for (let dy = 0; dy < 2; dy++)
            for (let dx = 0; dx < 2; dx++) {
              const idx = (2 * y + dy) * CONV + 2 * x + dx;
              if (r[idx] > best) {
                best = r[idx];
                bi = idx;
              }
            }
          p[y * POOL + x] = best;
          pi[y * POOL + x] = bi;
        }
      }
      conv.push(c);
      relu.push(r);
      pooled.push(p);
      poolIdx.push(pi);
    }
    const F = this.featureSize;
    const logits = new Float64Array(this.classes);
    for (let c = 0; c < this.classes; c++) {
      let s = this.b[c];
      for (let k = 0; k < this.K; k++) {
        const p = pooled[k];
        const off = c * F + k * POOL * POOL;
        for (let i = 0; i < POOL * POOL; i++) s += this.W[off + i] * p[i];
      }
      logits[c] = s;
    }
    const mx = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - mx));
    const sum = e.reduce((a, b) => a + b, 0);
    return { input, conv, relu, pooled, poolIdx, logits, probs: e.map((v) => v / sum) };
  }

  /**
   * Gradients of a scalar objective with respect to every parameter, given ∂obj/∂logits.
   * Also returns ∂obj/∂relu-maps (used by Grad-CAM).
   */
  backward(tr: CnnTrace, dLogits: Float64Array) {
    const F = this.featureSize;
    const gW = new Float64Array(this.W.length);
    const gb = Float64Array.from(dLogits);
    const dPooled = Array.from({ length: this.K }, () => new Float64Array(POOL * POOL));
    for (let c = 0; c < this.classes; c++) {
      const g = dLogits[c];
      for (let k = 0; k < this.K; k++) {
        const off = c * F + k * POOL * POOL;
        for (let i = 0; i < POOL * POOL; i++) {
          gW[off + i] += g * tr.pooled[k][i];
          dPooled[k][i] += g * this.W[off + i];
        }
      }
    }
    const dRelu = Array.from({ length: this.K }, () => new Float64Array(CONV * CONV));
    const gK = Array.from({ length: this.K }, () => new Float64Array(9));
    const gKb = new Float64Array(this.K);
    for (let k = 0; k < this.K; k++) {
      for (let i = 0; i < POOL * POOL; i++) dRelu[k][tr.poolIdx[k][i]] += dPooled[k][i];
      for (let y = 0; y < CONV; y++) {
        for (let x = 0; x < CONV; x++) {
          const idx = y * CONV + x;
          if (tr.conv[k][idx] <= 0) continue;
          const g = dRelu[k][idx];
          if (g === 0) continue;
          gKb[k] += g;
          for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) gK[k][ky * 3 + kx] += g * tr.input[(y + ky) * IMG + x + kx];
        }
      }
    }
    return { gW, gb, gK, gKb, dRelu };
  }

  /** One epoch of mini-batch SGD with softmax cross-entropy. Returns mean loss and accuracy (measured before each update). */
  trainEpoch(data: Image[], lr: number, batch = 16, rng = new Rng(1)): { loss: number; acc: number } {
    const order = rng.shuffle(data.map((_, i) => i));
    let loss = 0;
    let correct = 0;
    for (let s = 0; s < order.length; s += batch) {
      const idxs = order.slice(s, s + batch);
      const accW = new Float64Array(this.W.length);
      const accb = new Float64Array(this.classes);
      const accK = Array.from({ length: this.K }, () => new Float64Array(9));
      const accKb = new Float64Array(this.K);
      for (const i of idxs) {
        const tr = this.forward(data[i].pixels);
        const y = data[i].label;
        loss -= Math.log(tr.probs[y] + 1e-12);
        if (argmax(tr.probs) === y) correct++;
        const d = Float64Array.from(tr.probs);
        d[y] -= 1;
        const g = this.backward(tr, d);
        for (let k = 0; k < accW.length; k++) accW[k] += g.gW[k];
        for (let k = 0; k < this.classes; k++) accb[k] += g.gb[k];
        for (let k = 0; k < this.K; k++) {
          accKb[k] += g.gKb[k];
          for (let t = 0; t < 9; t++) accK[k][t] += g.gK[k][t];
        }
      }
      const sc = lr / idxs.length;
      for (let k = 0; k < accW.length; k++) this.W[k] -= sc * accW[k];
      for (let k = 0; k < this.classes; k++) this.b[k] -= sc * accb[k];
      for (let k = 0; k < this.K; k++) {
        this.kBias[k] -= sc * accKb[k];
        for (let t = 0; t < 9; t++) this.kernels[k][t] -= sc * accK[k][t];
      }
    }
    return { loss: loss / data.length, acc: correct / data.length };
  }

  /**
   * Grad-CAM (Selvaraju et al., 2017): weights each feature map by the spatially-averaged gradient
   * of the class score, sums, and applies ReLU. Returns a CONV×CONV map normalised to [0, 1].
   */
  gradCam(tr: CnnTrace, cls: number): Float64Array {
    const d = new Float64Array(this.classes);
    d[cls] = 1;
    const { dRelu } = this.backward(tr, d);
    const cam = new Float64Array(CONV * CONV);
    for (let k = 0; k < this.K; k++) {
      const alpha = dRelu[k].reduce((a, b) => a + b, 0) / (CONV * CONV);
      for (let i = 0; i < cam.length; i++) cam[i] += alpha * tr.relu[k][i];
    }
    let mx = 0;
    for (let i = 0; i < cam.length; i++) {
      cam[i] = Math.max(0, cam[i]);
      mx = Math.max(mx, cam[i]);
    }
    if (mx > 0) for (let i = 0; i < cam.length; i++) cam[i] /= mx;
    return cam;
  }
}

/** Valid 3×3 cross-correlation (what deep-learning libraries call “convolution”). */
export function convolve(input: Float64Array, size: number, kernel: Float64Array, bias = 0): Float64Array {
  const o = size - 2;
  const out = new Float64Array(o * o);
  for (let y = 0; y < o; y++) {
    for (let x = 0; x < o; x++) {
      let s = bias;
      for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) s += kernel[ky * 3 + kx] * input[(y + ky) * size + x + kx];
      out[y * o + x] = s;
    }
  }
  return out;
}

export function argmax(v: ArrayLike<number>): number {
  let bi = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[bi]) bi = i;
  return bi;
}

/** Classic hand-designed kernels for comparison with learned ones. */
export const CLASSIC_KERNELS: Record<string, number[]> = {
  'Sobel X': [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  'Sobel Y': [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  Laplacian: [0, 1, 0, 1, -4, 1, 0, 1, 0],
  'Box blur': [1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9],
  Sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
};
