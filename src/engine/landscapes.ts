import { Network } from './mlp';
import { Optimizer, type OptimizerConfig } from './optimizers';
import { Rng } from './rng';

export type SurfaceName = 'bowl' | 'ravine' | 'rosenbrock' | 'himmelblau' | 'rastrigin' | 'saddle' | 'beale';

export interface Surface {
  name: SurfaceName;
  label: string;
  tex: string;
  description: string;
  /** Domain is [-range, range]² (shifted by center). */
  range: number;
  center: [number, number];
  start: [number, number];
  /** Suggested default learning rate for SGD-family optimizers. */
  lr: number;
  /** Suggested default learning rate for adaptive optimizers (AdaGrad, RMSProp, Adam), whose steps are ≈ η per coordinate. */
  lrAdaptive: number;
  f: (x: number, y: number) => number;
  grad: (x: number, y: number) => [number, number];
  /** Display transform for the height axis (log for surfaces with huge dynamic range). */
  logScale?: boolean;
  minima: [number, number][];
}

export const SURFACES: Record<SurfaceName, Surface> = {
  bowl: {
    name: 'bowl',
    label: 'Convex bowl',
    tex: 'f(x,y)=x^2+y^2',
    description: 'A perfectly round bowl. Every optimizer finds the minimum; watch what too large a learning rate does (η > 1 diverges).',
    range: 2,
    center: [0, 0],
    start: [-1.7, 1.4],
    lr: 0.1,
    lrAdaptive: 0.1,
    f: (x, y) => x * x + y * y,
    grad: (x, y) => [2 * x, 2 * y],
    minima: [[0, 0]],
  },
  ravine: {
    name: 'ravine',
    label: 'Ill-conditioned ravine',
    tex: 'f(x,y)=0.1x^2+4y^2',
    description: 'Steep in one direction, flat in the other (condition number 40). SGD zig-zags; momentum and Adam glide.',
    range: 2,
    center: [0, 0],
    start: [-1.8, 0.9],
    lr: 0.1,
    lrAdaptive: 0.1,
    f: (x, y) => 0.1 * x * x + 4 * y * y,
    grad: (x, y) => [0.2 * x, 8 * y],
    minima: [[0, 0]],
  },
  rosenbrock: {
    name: 'rosenbrock',
    label: 'Rosenbrock valley',
    tex: 'f(x,y)=(1-x)^2+100(y-x^2)^2',
    description: 'A curved, narrow banana-shaped valley. Finding the valley is easy, following it to (1, 1) is hard.',
    range: 2,
    center: [0, 1],
    start: [-1.5, 2.5],
    lr: 0.001,
    lrAdaptive: 0.02,
    f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
    logScale: true,
    minima: [[1, 1]],
  },
  himmelblau: {
    name: 'himmelblau',
    label: 'Himmelblau (4 minima)',
    tex: 'f(x,y)=(x^2+y-11)^2+(x+y^2-7)^2',
    description: 'Four equally good minima. Where you start decides where you end up.',
    range: 5,
    center: [0, 0],
    start: [-0.3, -0.9],
    lr: 0.01,
    lrAdaptive: 0.1,
    f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
    grad: (x, y) => [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7), 2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)],
    logScale: true,
    minima: [
      [3, 2],
      [-2.805118, 3.131312],
      [-3.77931, -3.283186],
      [3.584428, -1.848126],
    ],
  },
  rastrigin: {
    name: 'rastrigin',
    label: 'Rastrigin (many local minima)',
    tex: 'f(x,y)=20+\\sum_{i}\\big[x_i^2-10\\cos(2\\pi x_i)\\big]',
    description: 'A grid of local minima. Plain gradient descent gets trapped; momentum can sometimes roll through.',
    range: 3,
    center: [0, 0],
    start: [2.3, -2.1],
    lr: 0.002,
    lrAdaptive: 0.05,
    f: (x, y) => 20 + x * x - 10 * Math.cos(2 * Math.PI * x) + y * y - 10 * Math.cos(2 * Math.PI * y),
    grad: (x, y) => [2 * x + 20 * Math.PI * Math.sin(2 * Math.PI * x), 2 * y + 20 * Math.PI * Math.sin(2 * Math.PI * y)],
    minima: [[0, 0]],
  },
  saddle: {
    name: 'saddle',
    label: 'Saddle point',
    tex: 'f(x,y)=x^2-y^2+0.1y^4',
    description: 'Starts almost exactly on a saddle. Gradient vanishes at the origin, so escaping depends on tiny asymmetries.',
    range: 3,
    center: [0, 0],
    start: [-2.5, 0.001],
    lr: 0.02,
    lrAdaptive: 0.05,
    f: (x, y) => x * x - y * y + 0.1 * y ** 4,
    grad: (x, y) => [2 * x, -2 * y + 0.4 * y ** 3],
    minima: [
      [0, Math.sqrt(5)],
      [0, -Math.sqrt(5)],
    ],
  },
  beale: {
    name: 'beale',
    label: 'Beale',
    tex: 'f=(1.5-x+xy)^2+(2.25-x+xy^2)^2+(2.625-x+xy^3)^2',
    description: 'Flat plateaus and sharp ridges. The minimum sits at (3, 0.5).',
    range: 4.5,
    center: [0, 0],
    start: [-1, 1.5],
    lr: 0.005,
    lrAdaptive: 0.05,
    f: (x, y) => (1.5 - x + x * y) ** 2 + (2.25 - x + x * y * y) ** 2 + (2.625 - x + x * y ** 3) ** 2,
    grad: (x, y) => {
      const a = 1.5 - x + x * y;
      const b = 2.25 - x + x * y * y;
      const c = 2.625 - x + x * y ** 3;
      return [2 * a * (y - 1) + 2 * b * (y * y - 1) + 2 * c * (y ** 3 - 1), 2 * a * x + 2 * b * 2 * x * y + 2 * c * 3 * x * y * y];
    },
    logScale: true,
    minima: [[3, 0.5]],
  },
};
export const SURFACE_NAMES = Object.keys(SURFACES) as SurfaceName[];

export interface TrajectoryPoint {
  x: number;
  y: number;
  f: number;
  gx: number;
  gy: number;
}

/**
 * Runs a real optimizer on a 2-D surface. The path is the actual sequence of iterates,
 * computed from analytic gradients — nothing is pre-recorded.
 */
export function optimizePath(surface: Surface, cfg: OptimizerConfig, steps: number, start = surface.start): TrajectoryPoint[] {
  const p = { value: Float64Array.from(start), grad: new Float64Array(2) };
  const opt = new Optimizer(cfg);
  const path: TrajectoryPoint[] = [];
  const limit = surface.range * 6;
  for (let s = 0; s <= steps; s++) {
    const [x, y] = p.value;
    const [gx, gy] = surface.grad(x, y);
    path.push({ x, y, f: surface.f(x, y), gx, gy });
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x - surface.center[0]) > limit || Math.abs(y - surface.center[1]) > limit) break;
    p.grad[0] = gx;
    p.grad[1] = gy;
    opt.step([p]);
  }
  return path;
}

export type PathOutcome = 'converged' | 'diverged' | 'oscillating' | 'running';

export function classifyPath(path: TrajectoryPoint[], surface: Surface): PathOutcome {
  const last = path[path.length - 1];
  if (!Number.isFinite(last.f) || Math.abs(last.x - surface.center[0]) > surface.range * 3 || Math.abs(last.y - surface.center[1]) > surface.range * 3) return 'diverged';
  const gnorm = Math.hypot(last.gx, last.gy);
  if (gnorm < 1e-3) return 'converged';
  const tail = path.slice(-20);
  if (tail.length >= 10) {
    let flips = 0;
    for (let i = 2; i < tail.length; i++) {
      const d1x = tail[i - 1].x - tail[i - 2].x;
      const d1y = tail[i - 1].y - tail[i - 2].y;
      const d2x = tail[i].x - tail[i - 1].x;
      const d2y = tail[i].y - tail[i - 1].y;
      if (d1x * d2x + d1y * d2y < 0) flips++;
    }
    if (flips > tail.length * 0.6) return 'oscillating';
  }
  return 'running';
}

/** Samples a surface on an n×n grid. Returns heights (optionally log-scaled) and the raw range. */
export function sampleSurface(surface: Surface, n: number): { heights: Float32Array; min: number; max: number } {
  const heights = new Float32Array(n * n);
  let min = Infinity;
  let max = -Infinity;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const x = surface.center[0] - surface.range + (2 * surface.range * c) / (n - 1);
      const y = surface.center[1] - surface.range + (2 * surface.range * r) / (n - 1);
      const v = displayHeight(surface, surface.f(x, y));
      heights[r * n + c] = v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  return { heights, min, max };
}

export function displayHeight(surface: Surface, f: number): number {
  return surface.logScale ? Math.log1p(Math.max(0, f)) : f;
}

/**
 * Random-direction loss-landscape slice around the current parameters (Li et al., 2018),
 * using per-neuron (filter) normalisation so the axes are comparable to the weights' scale.
 * L(α, β) = loss(θ + α·d₁ + β·d₂).
 */
export function networkLandscape(
  net: Network,
  lossAt: (params: Float64Array, probe: Network) => number,
  n: number,
  span: number,
  seed = 5,
): { heights: Float32Array; min: number; max: number; d1: Float64Array; d2: Float64Array; center: Float64Array } {
  const center = net.getFlat();
  const rng = new Rng(seed);
  const d1 = filterNormalizedDirection(net, rng);
  const d2 = filterNormalizedDirection(net, rng);
  const probe = net.clone();
  const heights = new Float32Array(n * n);
  const theta = new Float64Array(center.length);
  let min = Infinity;
  let max = -Infinity;
  for (let r = 0; r < n; r++) {
    const b = -span + (2 * span * r) / (n - 1);
    for (let c = 0; c < n; c++) {
      const a = -span + (2 * span * c) / (n - 1);
      for (let k = 0; k < theta.length; k++) theta[k] = center[k] + a * d1[k] + b * d2[k];
      const v = lossAt(theta, probe);
      heights[r * n + c] = v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  return { heights, min, max, d1, d2, center };
}

function filterNormalizedDirection(net: Network, rng: Rng): Float64Array {
  const d = new Float64Array(net.numParams());
  let o = 0;
  for (const l of net.layers) {
    for (let j = 0; j < l.outSize; j++) {
      let wn = 0;
      let dn = 0;
      const row = new Float64Array(l.inSize);
      for (let i = 0; i < l.inSize; i++) {
        row[i] = rng.normal();
        wn += l.W[j * l.inSize + i] ** 2;
        dn += row[i] ** 2;
      }
      const s = Math.sqrt(wn) / (Math.sqrt(dn) || 1);
      for (let i = 0; i < l.inSize; i++) d[o + j * l.inSize + i] = row[i] * s;
    }
    o += l.W.length;
    o += l.b.length; // biases are left unperturbed (direction = 0), as in the original paper
  }
  return d;
}

/** Projects a parameter vector onto the (d1, d2) plane around `center`. */
export function projectOnto(params: Float64Array, center: Float64Array, d1: Float64Array, d2: Float64Array): [number, number] {
  // Solve the 2×2 least-squares system for (α, β).
  let a11 = 0;
  let a12 = 0;
  let a22 = 0;
  let b1 = 0;
  let b2 = 0;
  for (let k = 0; k < params.length; k++) {
    const v = params[k] - center[k];
    a11 += d1[k] * d1[k];
    a12 += d1[k] * d2[k];
    a22 += d2[k] * d2[k];
    b1 += d1[k] * v;
    b2 += d2[k] * v;
  }
  const det = a11 * a22 - a12 * a12 || 1e-12;
  return [(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det];
}
