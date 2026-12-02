import { Rng } from './rng';

/** A dense row-major matrix. Small and explicit on purpose: every cell is inspectable. */
export interface Mat {
  rows: number;
  cols: number;
  data: Float64Array;
}

export function mat(rows: number, cols: number, data?: ArrayLike<number>): Mat {
  const m = { rows, cols, data: new Float64Array(rows * cols) };
  if (data) {
    if (data.length !== rows * cols) throw new Error('data length mismatch');
    m.data.set(data);
  }
  return m;
}

export const get = (m: Mat, r: number, c: number): number => m.data[r * m.cols + c];
export const set = (m: Mat, r: number, c: number, v: number): void => {
  m.data[r * m.cols + c] = v;
};

export function randn(rows: number, cols: number, std: number, rng: Rng): Mat {
  const m = mat(rows, cols);
  for (let k = 0; k < m.data.length; k++) m.data[k] = rng.normal() * std;
  return m;
}

export function matmul(a: Mat, b: Mat): Mat {
  if (a.cols !== b.rows) throw new Error(`matmul shape mismatch ${a.rows}×${a.cols} · ${b.rows}×${b.cols}`);
  const out = mat(a.rows, b.cols);
  for (let i = 0; i < a.rows; i++) {
    for (let k = 0; k < a.cols; k++) {
      const v = a.data[i * a.cols + k];
      if (v === 0) continue;
      const bo = k * b.cols;
      const oo = i * b.cols;
      for (let j = 0; j < b.cols; j++) out.data[oo + j] += v * b.data[bo + j];
    }
  }
  return out;
}

export function transpose(a: Mat): Mat {
  const out = mat(a.cols, a.rows);
  for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) out.data[j * a.rows + i] = a.data[i * a.cols + j];
  return out;
}

export function add(a: Mat, b: Mat): Mat {
  if (a.rows !== b.rows || a.cols !== b.cols) throw new Error('add shape mismatch');
  const out = mat(a.rows, a.cols);
  for (let k = 0; k < out.data.length; k++) out.data[k] = a.data[k] + b.data[k];
  return out;
}

/** Adds a bias row-vector to every row. */
export function addRow(a: Mat, bias: Float64Array): Mat {
  const out = mat(a.rows, a.cols, a.data);
  for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] += bias[j];
  return out;
}

export function map(a: Mat, f: (v: number) => number): Mat {
  const out = mat(a.rows, a.cols);
  for (let k = 0; k < a.data.length; k++) out.data[k] = f(a.data[k]);
  return out;
}

export function scale(a: Mat, s: number): Mat {
  return map(a, (v) => v * s);
}

/** Numerically stable softmax applied to each row. -Infinity entries get probability 0. */
export function softmaxRows(a: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++) {
    let mx = -Infinity;
    for (let j = 0; j < a.cols; j++) mx = Math.max(mx, a.data[i * a.cols + j]);
    let s = 0;
    for (let j = 0; j < a.cols; j++) {
      const e = Math.exp(a.data[i * a.cols + j] - mx);
      out.data[i * a.cols + j] = e;
      s += e;
    }
    for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] /= s;
  }
  return out;
}

export function softmax(v: ArrayLike<number>): Float64Array {
  const m = softmaxRows(mat(1, v.length, v));
  return m.data;
}

/** Layer normalisation over each row: (x − μ)/√(σ² + ε) · γ + β. */
export function layerNormRows(a: Mat, gamma: Float64Array, beta: Float64Array, eps = 1e-5): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++) {
    let mu = 0;
    for (let j = 0; j < a.cols; j++) mu += a.data[i * a.cols + j];
    mu /= a.cols;
    let v = 0;
    for (let j = 0; j < a.cols; j++) v += (a.data[i * a.cols + j] - mu) ** 2;
    v /= a.cols;
    const inv = 1 / Math.sqrt(v + eps);
    for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] = (a.data[i * a.cols + j] - mu) * inv * gamma[j] + beta[j];
  }
  return out;
}

export function row(a: Mat, r: number): Float64Array {
  return a.data.slice(r * a.cols, (r + 1) * a.cols);
}

/** Horizontally concatenates matrices with the same number of rows. */
export function hconcat(parts: Mat[]): Mat {
  const rows = parts[0].rows;
  const cols = parts.reduce((s, p) => s + p.cols, 0);
  const out = mat(rows, cols);
  let off = 0;
  for (const p of parts) {
    for (let i = 0; i < rows; i++) for (let j = 0; j < p.cols; j++) out.data[i * cols + off + j] = p.data[i * p.cols + j];
    off += p.cols;
  }
  return out;
}

export function sliceCols(a: Mat, start: number, end: number): Mat {
  const out = mat(a.rows, end - start);
  for (let i = 0; i < a.rows; i++) for (let j = start; j < end; j++) out.data[i * out.cols + j - start] = a.data[i * a.cols + j];
  return out;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k] * b[k];
  return s;
}

export function norm(a: ArrayLike<number>): number {
  return Math.sqrt(dot(a, a));
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const d = norm(a) * norm(b);
  return d === 0 ? 0 : dot(a, b) / d;
}

/**
 * Eigen-decomposition of a symmetric matrix with the cyclic Jacobi method.
 * Returns eigenvalues in descending order and the matching eigenvectors as columns.
 */
export function symmetricEigen(a: Mat, maxSweeps = 100): { values: Float64Array; vectors: Mat } {
  const n = a.rows;
  if (a.cols !== n) throw new Error('matrix must be square');
  const A = Float64Array.from(a.data);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k * n + p];
          const akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p * n + k];
          const aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k * n + p];
          const vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j * n + j] - A[i * n + i]);
  const values = new Float64Array(n);
  const vectors = mat(n, n);
  order.forEach((src, dst) => {
    values[dst] = A[src * n + src];
    for (let k = 0; k < n; k++) vectors.data[k * n + dst] = V[k * n + src];
  });
  return { values, vectors };
}

/** Principal component analysis. Returns the projected data (rows × k) and explained variance ratios. */
export function pca(x: Mat, k: number): { projected: Mat; components: Mat; explained: Float64Array; mean: Float64Array } {
  const mean = new Float64Array(x.cols);
  for (let i = 0; i < x.rows; i++) for (let j = 0; j < x.cols; j++) mean[j] += x.data[i * x.cols + j] / x.rows;
  const centered = mat(x.rows, x.cols);
  for (let i = 0; i < x.rows; i++) for (let j = 0; j < x.cols; j++) centered.data[i * x.cols + j] = x.data[i * x.cols + j] - mean[j];
  const cov = scale(matmul(transpose(centered), centered), 1 / Math.max(1, x.rows - 1));
  const { values, vectors } = symmetricEigen(cov);
  const comps = sliceCols(vectors, 0, k);
  // Deterministic sign: make the largest-magnitude loading of each component positive.
  for (let c = 0; c < k; c++) {
    let best = 0;
    for (let r = 0; r < comps.rows; r++) if (Math.abs(comps.data[r * k + c]) > Math.abs(best)) best = comps.data[r * k + c];
    if (best < 0) for (let r = 0; r < comps.rows; r++) comps.data[r * k + c] *= -1;
  }
  const total = values.reduce((s, v) => s + Math.max(0, v), 0) || 1;
  const explained = new Float64Array(k);
  for (let c = 0; c < k; c++) explained[c] = Math.max(0, values[c]) / total;
  return { projected: matmul(centered, comps), components: comps, explained, mean };
}
