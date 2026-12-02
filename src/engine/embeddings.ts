import { categoryOf, tokenize, type Category } from './corpus';
import { cosine, mat, pca, symmetricEigen, matmul, transpose, type Mat } from './linalg';

export interface WordSpace {
  words: string[];
  vectors: Float64Array[];
  dim: number;
  categories: (Category | null)[];
}

const STOP = new Set(['the', 'a', '.', 'in', 'on', 'and', 'it', 'was', 'to', 'some', 'because', 'at', 'with', 'from']);

/**
 * Learns word vectors from co-occurrence statistics: positive pointwise mutual information (PPMI)
 * over a ±window context, factorised with a truncated eigendecomposition (equivalent to SVD of the
 * symmetric PPMI matrix). This is the classic count-based route to embeddings (Levy & Goldberg, 2014).
 */
export function learnEmbeddings(sentences: string[], dim = 16, window = 2): WordSpace {
  // Stop-words are removed before windowing, so a ±2 window spans content words only.
  const docs = sentences.map((s) => tokenize(s).filter((w) => !STOP.has(w)));
  const vocab = Array.from(new Set(docs.flat())).sort();
  const index = new Map(vocab.map((w, i) => [w, i]));
  const V = vocab.length;
  const C = new Float64Array(V * V);
  for (const toks of docs) {
    toks.forEach((w, i) => {
      const wi = index.get(w);
      if (wi === undefined) return;
      for (let j = Math.max(0, i - window); j <= Math.min(toks.length - 1, i + window); j++) {
        if (j === i) continue;
        const ci = index.get(toks[j]);
        if (ci !== undefined) C[wi * V + ci] += 1 / Math.abs(i - j);
      }
    });
  }
  const rowSum = new Float64Array(V);
  const colSum = new Float64Array(V);
  let total = 0;
  for (let i = 0; i < V; i++)
    for (let j = 0; j < V; j++) {
      rowSum[i] += C[i * V + j];
      colSum[j] += C[i * V + j];
      total += C[i * V + j];
    }
  const P = mat(V, V);
  for (let i = 0; i < V; i++)
    for (let j = 0; j < V; j++) {
      const c = C[i * V + j];
      if (c > 0) P.data[i * V + j] = Math.max(0, Math.log((c * total) / (rowSum[i] * colSum[j] ** 0.75 * total ** 0.25)));
    }
  // Truncated SVD via eigendecomposition of P·Pᵀ: U·√Λ gives the word vectors.
  const { values, vectors } = symmetricEigen(matmul(P, transpose(P)));
  const k = Math.min(dim, V);
  const vecs: Float64Array[] = vocab.map((_, i) => {
    const v = new Float64Array(k);
    for (let c = 0; c < k; c++) v[c] = vectors.data[i * V + c] * Math.pow(Math.max(0, values[c]), 0.25);
    return v;
  });
  return { words: vocab, vectors: vecs, dim: k, categories: vocab.map(categoryOf) };
}

export function nearest(space: WordSpace, query: Float64Array, k: number, exclude: string[] = []): { word: string; sim: number }[] {
  return space.words
    .map((w, i) => ({ word: w, sim: cosine(query, space.vectors[i]) }))
    .filter((r) => !exclude.includes(r.word))
    .sort((a, b) => b.sim - a.sim)
    .slice(0, k);
}

export function vectorOf(space: WordSpace, word: string): Float64Array | null {
  const i = space.words.indexOf(word);
  return i < 0 ? null : space.vectors[i];
}

/** Solves a − b + c ≈ ? by vector arithmetic and cosine nearest-neighbour search. */
export function analogy(space: WordSpace, a: string, b: string, c: string, k = 5): { word: string; sim: number }[] | null {
  const va = vectorOf(space, a);
  const vb = vectorOf(space, b);
  const vc = vectorOf(space, c);
  if (!va || !vb || !vc) return null;
  const q = va.map((v, i) => v - vb[i] + vc[i]);
  return nearest(space, q, k, [a, b, c]);
}

/** Projects the word vectors to 3-D with PCA. */
export function project3d(space: WordSpace): { points: Mat; explained: Float64Array } {
  const X = mat(space.words.length, space.dim);
  space.vectors.forEach((v, i) => X.data.set(v, i * space.dim));
  const { projected, explained } = pca(X, 3);
  return { points: projected, explained };
}

/**
 * Exact t-SNE (van der Maaten & Hinton, 2008) into `dims` dimensions. Fine for the few hundred
 * points used here; perplexity-calibrated Gaussian affinities, Student-t low-dimensional kernel,
 * early exaggeration and momentum gradient descent.
 */
export function tsne(input: Float64Array[], dims = 3, perplexity = 8, iters = 600, seed = 1, normalize = true): Float64Array[] {
  // With normalisation, squared Euclidean distance = 2 − 2·cos, so neighbourhoods follow cosine similarity.
  const X = normalize ? input.map((v) => v.map((x) => x / (Math.hypot(...v) || 1))) : input;
  const n = X.length;
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      for (let k = 0; k < X[i].length; k++) s += (X[i][k] - X[j][k]) ** 2;
      D[i * n + j] = D[j * n + i] = s;
    }
  // Binary-search a precision per point to match the target perplexity.
  const P = new Float64Array(n * n);
  const target = Math.log(perplexity);
  for (let i = 0; i < n; i++) {
    let beta = 1;
    let lo = -Infinity;
    let hi = Infinity;
    for (let it = 0; it < 60; it++) {
      let sum = 0;
      let hsum = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const p = Math.exp(-D[i * n + j] * beta);
        P[i * n + j] = p;
        sum += p;
        hsum += D[i * n + j] * p;
      }
      const H = Math.log(sum || 1e-300) + (beta * hsum) / (sum || 1e-300);
      for (let j = 0; j < n; j++) P[i * n + j] /= sum || 1;
      if (Math.abs(H - target) < 1e-5) break;
      if (H > target) {
        lo = beta;
        beta = hi === Infinity ? beta * 2 : (beta + hi) / 2;
      } else {
        hi = beta;
        beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2;
      }
    }
  }
  const Psym = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Psym[i * n + j] = Math.max(1e-12, (P[i * n + j] + P[j * n + i]) / (2 * n));
  let seedState = seed;
  const rand = () => {
    seedState = (seedState * 16807) % 2147483647;
    return seedState / 2147483647 - 0.5;
  };
  const Y = Array.from({ length: n }, () => Float64Array.from({ length: dims }, () => rand() * 1e-2));
  const vel = Array.from({ length: n }, () => new Float64Array(dims));
  const Q = new Float64Array(n * n);
  const lr = 100;
  for (let it = 0; it < iters; it++) {
    const exag = it < 100 ? 4 : 1;
    const mom = it < 150 ? 0.5 : 0.8;
    let qsum = 0;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        let d = 0;
        for (let k = 0; k < dims; k++) d += (Y[i][k] - Y[j][k]) ** 2;
        const q = 1 / (1 + d);
        Q[i * n + j] = Q[j * n + i] = q;
        qsum += 2 * q;
      }
    // Compute every gradient before moving any point, so the update stays symmetric (no drift).
    const grads = Y.map((yi, i) => {
      const g = new Float64Array(dims);
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const q = Q[i * n + j];
        const m = (exag * Psym[i * n + j] - q / qsum) * q;
        for (let k = 0; k < dims; k++) g[k] += 4 * m * (yi[k] - Y[j][k]);
      }
      return g;
    });
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < dims; k++) {
        vel[i][k] = mom * vel[i][k] - lr * grads[i][k];
        Y[i][k] += vel[i][k];
      }
    }
  }
  // Centre the result.
  const mean = new Float64Array(dims);
  for (const y of Y) for (let k = 0; k < dims; k++) mean[k] += y[k] / n;
  for (const y of Y) for (let k = 0; k < dims; k++) y[k] -= mean[k];
  return Y;
}
