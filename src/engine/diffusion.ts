import { Rng } from './rng';

/** A 2-D Gaussian mixture: the "data distribution" the diffusion model learns to sample from. */
export interface Mixture {
  means: [number, number][];
  sigma: number;
  weights: number[];
}

export type MixtureName = 'ring' | 'grid' | 'smile' | 'spiral';

export const MIXTURES: Record<MixtureName, { label: string; make: () => Mixture }> = {
  ring: {
    label: 'Ring of 8',
    make: () => ({ means: Array.from({ length: 8 }, (_, k) => [1.6 * Math.cos((k * Math.PI) / 4), 1.6 * Math.sin((k * Math.PI) / 4)] as [number, number]), sigma: 0.12, weights: Array(8).fill(1 / 8) }),
  },
  grid: {
    label: '3×3 grid',
    make: () => {
      const means: [number, number][] = [];
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) means.push([i * 1.3, j * 1.3]);
      return { means, sigma: 0.12, weights: Array(9).fill(1 / 9) };
    },
  },
  smile: {
    label: 'Smiley',
    make: () => {
      const means: [number, number][] = [
        [-0.7, 0.8],
        [0.7, 0.8],
      ];
      for (let k = 0; k <= 10; k++) {
        const t = Math.PI * (1.15 + (0.7 * k) / 10);
        means.push([1.3 * Math.cos(t), 1.3 * Math.sin(t) + 0.2]);
      }
      return { means, sigma: 0.1, weights: Array(means.length).fill(1 / means.length) };
    },
  },
  spiral: {
    label: 'Spiral',
    make: () => {
      const means: [number, number][] = [];
      for (let k = 0; k < 24; k++) {
        const t = (k / 24) * 3.5 * Math.PI;
        const r = 0.25 + (k / 24) * 1.7;
        means.push([r * Math.cos(t), r * Math.sin(t)]);
      }
      return { means, sigma: 0.08, weights: Array(24).fill(1 / 24) };
    },
  },
};

export type ScheduleName = 'linear' | 'cosine';

/** Noise schedule: returns β_t and ᾱ_t = ∏(1 − β_s) for t = 1..T (index 0 is t = 0 with ᾱ = 1). */
export function makeSchedule(name: ScheduleName, T: number): { beta: Float64Array; alphaBar: Float64Array } {
  const beta = new Float64Array(T + 1);
  const alphaBar = new Float64Array(T + 1);
  alphaBar[0] = 1;
  if (name === 'linear') {
    const b0 = 1e-4 * (1000 / T);
    const b1 = 0.02 * (1000 / T);
    for (let t = 1; t <= T; t++) {
      beta[t] = Math.min(0.999, b0 + ((b1 - b0) * (t - 1)) / Math.max(1, T - 1));
      alphaBar[t] = alphaBar[t - 1] * (1 - beta[t]);
    }
  } else {
    // Nichol & Dhariwal (2021) cosine schedule.
    const s = 0.008;
    const f = (t: number) => Math.cos((((t / T) + s) / (1 + s)) * (Math.PI / 2)) ** 2;
    for (let t = 1; t <= T; t++) {
      alphaBar[t] = f(t) / f(0);
      beta[t] = Math.min(0.999, 1 - alphaBar[t] / alphaBar[t - 1]);
      alphaBar[t] = alphaBar[t - 1] * (1 - beta[t]);
    }
  }
  return { beta, alphaBar };
}

/**
 * The exact score ∇ₓ log q_t(x) of the noised mixture. Because noising a Gaussian mixture
 * yields another Gaussian mixture, the optimal denoiser is available in closed form — so the
 * reverse process here is the true probability-flow, not an approximation from a neural net.
 */
export function score(mix: Mixture, x: number, y: number, alphaBar: number): [number, number] {
  const sa = Math.sqrt(alphaBar);
  const v = alphaBar * mix.sigma ** 2 + (1 - alphaBar);
  let maxLog = -Infinity;
  const logs = mix.means.map(([mx, my], k) => {
    const l = Math.log(mix.weights[k]) - ((x - sa * mx) ** 2 + (y - sa * my) ** 2) / (2 * v);
    if (l > maxLog) maxLog = l;
    return l;
  });
  let z = 0;
  let sx = 0;
  let sy = 0;
  mix.means.forEach(([mx, my], k) => {
    const w = Math.exp(logs[k] - maxLog);
    z += w;
    sx += (w * -(x - sa * mx)) / v;
    sy += (w * -(y - sa * my)) / v;
  });
  return [sx / z, sy / z];
}

/** Log-density of the noised mixture at time t, for the background heatmap. */
export function logDensity(mix: Mixture, x: number, y: number, alphaBar: number): number {
  const sa = Math.sqrt(alphaBar);
  const v = alphaBar * mix.sigma ** 2 + (1 - alphaBar);
  let s = 0;
  mix.means.forEach(([mx, my], k) => {
    s += (mix.weights[k] * Math.exp(-((x - sa * mx) ** 2 + (y - sa * my) ** 2) / (2 * v))) / (2 * Math.PI * v);
  });
  return Math.log(s + 1e-300);
}

export interface DiffusionRun {
  /** frames[t] holds all particle positions at timestep t (t = T is pure noise, t = 0 is the sample). */
  frames: Float64Array[];
  T: number;
  alphaBar: Float64Array;
}

/**
 * Samples particles with the reverse process.
 *  - 'ddpm': stochastic ancestral sampling (Ho et al., 2020) using ε̂ = −√(1−ᾱ)·score.
 *  - 'ddim': deterministic DDIM (η = 0), which follows the probability-flow ODE.
 */
export function sampleReverse(mix: Mixture, n: number, T: number, schedule: ScheduleName, method: 'ddpm' | 'ddim', seed = 1): DiffusionRun {
  const rng = new Rng(seed);
  const { beta, alphaBar } = makeSchedule(schedule, T);
  const frames: Float64Array[] = new Array(T + 1);
  let cur = new Float64Array(2 * n);
  for (let i = 0; i < 2 * n; i++) cur[i] = rng.normal();
  frames[T] = cur;
  for (let t = T; t >= 1; t--) {
    const next = new Float64Array(2 * n);
    const ab = alphaBar[t];
    const abPrev = alphaBar[t - 1];
    for (let i = 0; i < n; i++) {
      const x = cur[2 * i];
      const y = cur[2 * i + 1];
      const [sx, sy] = score(mix, x, y, ab);
      const s1 = Math.sqrt(1 - ab);
      const ex = -s1 * sx;
      const ey = -s1 * sy;
      if (method === 'ddpm') {
        const a = 1 - beta[t];
        const coef = beta[t] / s1;
        let nx = (x - coef * ex) / Math.sqrt(a);
        let ny = (y - coef * ey) / Math.sqrt(a);
        if (t > 1) {
          const sigma = Math.sqrt(((1 - abPrev) / (1 - ab)) * beta[t]);
          nx += sigma * rng.normal();
          ny += sigma * rng.normal();
        }
        next[2 * i] = nx;
        next[2 * i + 1] = ny;
      } else {
        const x0x = (x - s1 * ex) / Math.sqrt(ab);
        const x0y = (y - s1 * ey) / Math.sqrt(ab);
        next[2 * i] = Math.sqrt(abPrev) * x0x + Math.sqrt(1 - abPrev) * ex;
        next[2 * i + 1] = Math.sqrt(abPrev) * x0y + Math.sqrt(1 - abPrev) * ey;
      }
    }
    frames[t - 1] = next;
    cur = next;
  }
  return { frames, T, alphaBar };
}

/** Forward (noising) process: q(x_t | x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I). */
export function sampleForward(mix: Mixture, n: number, T: number, schedule: ScheduleName, seed = 2): DiffusionRun {
  const rng = new Rng(seed);
  const { alphaBar } = makeSchedule(schedule, T);
  const x0 = sampleData(mix, n, rng);
  const eps = Float64Array.from({ length: 2 * n }, () => rng.normal());
  const frames: Float64Array[] = [];
  for (let t = 0; t <= T; t++) {
    const f = new Float64Array(2 * n);
    const a = Math.sqrt(alphaBar[t]);
    const s = Math.sqrt(1 - alphaBar[t]);
    for (let i = 0; i < 2 * n; i++) f[i] = a * x0[i] + s * eps[i];
    frames.push(f);
  }
  return { frames, T, alphaBar };
}

export function sampleData(mix: Mixture, n: number, rng: Rng): Float64Array {
  const out = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    let u = rng.next();
    let k = 0;
    while (k < mix.weights.length - 1 && u > mix.weights[k]) u -= mix.weights[k++];
    out[2 * i] = mix.means[k][0] + rng.normal() * mix.sigma;
    out[2 * i + 1] = mix.means[k][1] + rng.normal() * mix.sigma;
  }
  return out;
}

/** Mean distance from each particle to its nearest mixture mean — a simple sample-quality metric. */
export function meanNearestDistance(mix: Mixture, pts: Float64Array): number {
  let s = 0;
  const n = pts.length / 2;
  for (let i = 0; i < n; i++) {
    let best = Infinity;
    for (const [mx, my] of mix.means) best = Math.min(best, Math.hypot(pts[2 * i] - mx, pts[2 * i + 1] - my));
    s += best;
  }
  return s / n;
}
