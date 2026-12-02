import { Rng } from './rng';

export type DatasetName = 'circles' | 'xor' | 'spiral' | 'moons' | 'gaussians' | 'checker';

export interface Point2D {
  x: number;
  y: number;
  /** Class label, 0 or 1. */
  label: number;
}

export const DATASET_INFO: Record<DatasetName, { label: string; description: string }> = {
  circles: { label: 'Circles', description: 'One class inside a ring of the other. Not linearly separable.' },
  xor: { label: 'XOR', description: 'Opposite quadrants share a class. The classic problem a single neuron cannot solve.' },
  spiral: { label: 'Spiral', description: 'Two interleaved spirals. Needs depth and patience.' },
  moons: { label: 'Moons', description: 'Two interlocking half-circles.' },
  gaussians: { label: 'Gaussians', description: 'Two overlapping blobs. Nearly linearly separable.' },
  checker: { label: 'Checkerboard', description: 'A 4×4 checkerboard. Rewards wide, deep networks.' },
};

/** Generates a 2-D binary classification dataset in roughly [-1, 1]². */
export function makeDataset(name: DatasetName, n: number, noise: number, seed = 42): Point2D[] {
  const rng = new Rng(seed);
  const pts: Point2D[] = [];
  const jitter = () => rng.normal() * noise;
  for (let k = 0; k < n; k++) {
    const label = k % 2;
    let x = 0;
    let y = 0;
    switch (name) {
      case 'circles': {
        const r = label === 0 ? rng.uniform(0, 0.4) : rng.uniform(0.6, 0.95);
        const t = rng.uniform(0, 2 * Math.PI);
        x = r * Math.cos(t);
        y = r * Math.sin(t);
        break;
      }
      case 'xor': {
        x = rng.uniform(-0.95, 0.95);
        y = rng.uniform(-0.95, 0.95);
        const pad = 0.05;
        x += x > 0 ? pad : -pad;
        y += y > 0 ? pad : -pad;
        const l = x * y > 0 ? 0 : 1;
        pts.push({ x: clamp(x + jitter()), y: clamp(y + jitter()), label: l });
        continue;
      }
      case 'spiral': {
        const i = Math.floor(k / 2);
        const m = Math.ceil(n / 2);
        const r = (i / m) * 0.95;
        const t = 1.75 * (i / m) * 2 * Math.PI + label * Math.PI;
        x = r * Math.sin(t);
        y = r * Math.cos(t);
        break;
      }
      case 'moons': {
        const t = rng.uniform(0, Math.PI);
        if (label === 0) {
          x = Math.cos(t) * 0.6 - 0.25;
          y = Math.sin(t) * 0.6 - 0.15;
        } else {
          x = 0.6 - Math.cos(t) * 0.6 - 0.35 + 0.25;
          y = -Math.sin(t) * 0.6 + 0.3 - 0.15;
        }
        break;
      }
      case 'gaussians': {
        const c = label === 0 ? -0.4 : 0.4;
        x = c + rng.normal() * 0.25;
        y = c + rng.normal() * 0.25;
        break;
      }
      case 'checker': {
        x = rng.uniform(-0.98, 0.98);
        y = rng.uniform(-0.98, 0.98);
        const l = (Math.floor((x + 1) * 2) + Math.floor((y + 1) * 2)) % 2;
        pts.push({ x: clamp(x + jitter()), y: clamp(y + jitter()), label: l });
        continue;
      }
    }
    pts.push({ x: clamp(x + jitter()), y: clamp(y + jitter()), label });
  }
  return pts;
}

const clamp = (v: number) => Math.max(-1, Math.min(1, v));

export type FeatureName = 'x' | 'y' | 'x2' | 'y2' | 'xy' | 'sinx' | 'siny';

export const FEATURES: Record<FeatureName, { label: string; tex: string; f: (x: number, y: number) => number }> = {
  x: { label: 'x₁', tex: 'x_1', f: (x) => x },
  y: { label: 'x₂', tex: 'x_2', f: (_x, y) => y },
  x2: { label: 'x₁²', tex: 'x_1^2', f: (x) => x * x },
  y2: { label: 'x₂²', tex: 'x_2^2', f: (_x, y) => y * y },
  xy: { label: 'x₁x₂', tex: 'x_1x_2', f: (x, y) => x * y },
  sinx: { label: 'sin x₁', tex: '\\sin(\\pi x_1)', f: (x) => Math.sin(Math.PI * x) },
  siny: { label: 'sin x₂', tex: '\\sin(\\pi x_2)', f: (_x, y) => Math.sin(Math.PI * y) },
};
export const FEATURE_NAMES = Object.keys(FEATURES) as FeatureName[];

export function featurize(x: number, y: number, features: FeatureName[]): number[] {
  return features.map((f) => FEATURES[f].f(x, y));
}

/** Deterministic train/test split. */
export function split<T>(data: T[], testFraction: number, seed = 3): { train: T[]; test: T[] } {
  const idx = new Rng(seed).shuffle(data.map((_, i) => i));
  const nTest = Math.round(data.length * testFraction);
  return { test: idx.slice(0, nTest).map((i) => data[i]), train: idx.slice(nTest).map((i) => data[i]) };
}
