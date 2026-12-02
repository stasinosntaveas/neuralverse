import { ACTIVATIONS } from './activations';
import { tokenize } from './corpus';
import {
  add,
  addRow,
  hconcat,
  layerNormRows,
  map,
  mat,
  matmul,
  randn,
  scale,
  softmaxRows,
  transpose,
  type Mat,
} from './linalg';
import { Rng } from './rng';

export interface TransformerConfig {
  dModel: number;
  nHeads: number;
  nLayers: number;
  dFF: number;
  maxLen: number;
  seed: number;
}

export const DEFAULT_TRANSFORMER: TransformerConfig = { dModel: 32, nHeads: 4, nLayers: 2, dFF: 64, maxLen: 48, seed: 17 };

export interface Block {
  ln1g: Float64Array;
  ln1b: Float64Array;
  Wq: Mat[];
  Wk: Mat[];
  Wv: Mat[];
  Wo: Mat;
  ln2g: Float64Array;
  ln2b: Float64Array;
  W1: Mat;
  b1: Float64Array;
  W2: Mat;
  b2: Float64Array;
}

export interface HeadTrace {
  Q: Mat;
  K: Mat;
  V: Mat;
  /** Scaled, causally-masked scores QKᵀ/√d (masked entries are -Infinity). */
  scores: Mat;
  /** Softmax of the scores: row i is how much token i attends to each earlier token. */
  attn: Mat;
  out: Mat;
}

export interface BlockTrace {
  input: Mat;
  ln1: Mat;
  heads: HeadTrace[];
  concat: Mat;
  attnOut: Mat;
  resid1: Mat;
  ln2: Mat;
  ffnPre: Mat;
  ffnAct: Mat;
  ffnOut: Mat;
  resid2: Mat;
}

export interface TransformerTrace {
  tokens: string[];
  ids: number[];
  embed: Mat;
  pos: Mat;
  x0: Mat;
  blocks: BlockTrace[];
  final: Mat;
  logits: Mat;
  probs: Mat;
}

export class Vocab {
  readonly words: string[];
  private index = new Map<string, number>();
  constructor(words: string[]) {
    this.words = ['<unk>', ...Array.from(new Set(words)).sort()];
    this.words.forEach((w, i) => this.index.set(w, i));
  }
  id(w: string): number {
    return this.index.get(w) ?? 0;
  }
  get size(): number {
    return this.words.length;
  }
}

/** Sinusoidal positional encoding (Vaswani et al., 2017). */
export function positionalEncoding(T: number, d: number): Mat {
  const pe = mat(T, d);
  for (let p = 0; p < T; p++) {
    for (let i = 0; i < d; i += 2) {
      const freq = 1 / Math.pow(10000, i / d);
      pe.data[p * d + i] = Math.sin(p * freq);
      if (i + 1 < d) pe.data[p * d + i + 1] = Math.cos(p * freq);
    }
  }
  return pe;
}

/**
 * A tiny decoder-only (GPT-style, pre-LayerNorm) transformer that runs entirely in the browser.
 * The embeddings, attention and FFN blocks are randomly initialised and frozen (a "random-feature" transformer);
 * the output (unembedding) layer is trained on the built-in corpus so next-token predictions are meaningful.
 */
export class TinyTransformer {
  cfg: TransformerConfig;
  vocab: Vocab;
  E: Mat;
  blocks: Block[];
  lnfG: Float64Array;
  lnfB: Float64Array;
  WU: Mat;
  bU: Float64Array;
  trainedSteps = 0;
  lossHistory: number[] = [];

  constructor(vocabWords: string[], cfg: TransformerConfig = DEFAULT_TRANSFORMER) {
    this.cfg = cfg;
    this.vocab = new Vocab(vocabWords);
    const rng = new Rng(cfg.seed);
    const { dModel: d, nHeads: h, dFF } = cfg;
    const dh = d / h;
    if (!Number.isInteger(dh)) throw new Error('dModel must be divisible by nHeads');
    this.E = randn(this.vocab.size, d, 1, rng);
    this.blocks = Array.from({ length: cfg.nLayers }, () => ({
      ln1g: new Float64Array(d).fill(1),
      ln1b: new Float64Array(d),
      Wq: Array.from({ length: h }, () => randn(d, dh, 1 / Math.sqrt(d), rng)),
      Wk: Array.from({ length: h }, () => randn(d, dh, 1 / Math.sqrt(d), rng)),
      Wv: Array.from({ length: h }, () => randn(d, dh, 1 / Math.sqrt(d), rng)),
      Wo: randn(d, d, 0.5 / Math.sqrt(d), rng),
      ln2g: new Float64Array(d).fill(1),
      ln2b: new Float64Array(d),
      W1: randn(d, dFF, Math.sqrt(2 / d), rng),
      b1: new Float64Array(dFF),
      W2: randn(dFF, d, 0.5 / Math.sqrt(dFF), rng),
      b2: new Float64Array(d),
    }));
    this.lnfG = new Float64Array(d).fill(1);
    this.lnfB = new Float64Array(d);
    this.WU = randn(d, this.vocab.size, 0.02, rng);
    this.bU = new Float64Array(this.vocab.size);
  }

  get dHead(): number {
    return this.cfg.dModel / this.cfg.nHeads;
  }

  /** Runs a full forward pass, keeping every intermediate tensor for visualisation. */
  run(text: string): TransformerTrace {
    const tokens = tokenize(text).slice(0, this.cfg.maxLen);
    if (tokens.length === 0) tokens.push('.');
    return this.runTokens(tokens);
  }

  runTokens(tokens: string[]): TransformerTrace {
    const ids = tokens.map((t) => this.vocab.id(t));
    const T = ids.length;
    const d = this.cfg.dModel;
    const embed = mat(T, d);
    ids.forEach((id, t) => embed.data.set(this.E.data.subarray(id * d, (id + 1) * d), t * d));
    const pos = positionalEncoding(T, d);
    const x0 = add(embed, pos);
    let x = x0;
    const blocks: BlockTrace[] = [];
    const gelu = ACTIVATIONS.gelu.f;
    for (const b of this.blocks) {
      const input = x;
      const ln1 = layerNormRows(x, b.ln1g, b.ln1b);
      const heads: HeadTrace[] = b.Wq.map((_, h) => {
        const Q = matmul(ln1, b.Wq[h]);
        const K = matmul(ln1, b.Wk[h]);
        const V = matmul(ln1, b.Wv[h]);
        const scores = scale(matmul(Q, transpose(K)), 1 / Math.sqrt(this.dHead));
        for (let i = 0; i < T; i++) for (let j = i + 1; j < T; j++) scores.data[i * T + j] = -Infinity;
        const attn = softmaxRows(scores);
        return { Q, K, V, scores, attn, out: matmul(attn, V) };
      });
      const concat = hconcat(heads.map((h) => h.out));
      const attnOut = matmul(concat, b.Wo);
      const resid1 = add(input, attnOut);
      const ln2 = layerNormRows(resid1, b.ln2g, b.ln2b);
      const ffnPre = addRow(matmul(ln2, b.W1), b.b1);
      const ffnAct = map(ffnPre, gelu);
      const ffnOut = addRow(matmul(ffnAct, b.W2), b.b2);
      const resid2 = add(resid1, ffnOut);
      blocks.push({ input, ln1, heads, concat, attnOut, resid1, ln2, ffnPre, ffnAct, ffnOut, resid2 });
      x = resid2;
    }
    const final = layerNormRows(x, this.lnfG, this.lnfB);
    const logits = addRow(matmul(final, this.WU), this.bU);
    const probs = softmaxRows(logits);
    return { tokens, ids, embed, pos, x0, blocks, final, logits, probs };
  }

  /** Top-k next-token predictions after the last token. */
  predictNext(text: string, k = 5): { token: string; p: number }[] {
    const tr = this.run(text);
    return topK(tr.probs, tr.tokens.length - 1, this.vocab, k);
  }

  /**
   * Trains the unembedding layer (and bias) on next-token prediction with softmax cross-entropy and Adam,
   * using the frozen transformer's final hidden states as features. Returns the mean loss per epoch.
   */
  trainReadout(sentences: string[], epochs: number, lr = 0.05, onEpoch?: (epoch: number, loss: number) => void): number[] {
    const d = this.cfg.dModel;
    const V = this.vocab.size;
    const feats: Float64Array[] = [];
    const targets: number[] = [];
    // Sentences are paired into short documents so the model also learns what follows a full stop.
    const docs: string[] = [];
    for (let k = 0; k < sentences.length; k += 2) docs.push(sentences.slice(k, k + 2).join(' '));
    for (const s of docs) {
      const toks = tokenize(s).slice(0, this.cfg.maxLen);
      const tr = this.runTokens(toks);
      for (let t = 0; t < toks.length - 1; t++) {
        feats.push(tr.final.data.slice(t * d, (t + 1) * d));
        targets.push(this.vocab.id(toks[t + 1]));
      }
    }
    const n = feats.length;
    const W = this.WU.data;
    const b = this.bU;
    const mW = new Float64Array(W.length);
    const vW = new Float64Array(W.length);
    const mb = new Float64Array(V);
    const vb = new Float64Array(V);
    const gW = new Float64Array(W.length);
    const gb = new Float64Array(V);
    const logits = new Float64Array(V);
    const b1 = 0.9;
    const b2 = 0.999;
    const losses: number[] = [];
    for (let ep = 0; ep < epochs; ep++) {
      gW.fill(0);
      gb.fill(0);
      let loss = 0;
      for (let s = 0; s < n; s++) {
        const f = feats[s];
        let mx = -Infinity;
        for (let v = 0; v < V; v++) {
          let z = b[v];
          for (let i = 0; i < d; i++) z += f[i] * W[i * V + v];
          logits[v] = z;
          if (z > mx) mx = z;
        }
        let sum = 0;
        for (let v = 0; v < V; v++) {
          logits[v] = Math.exp(logits[v] - mx);
          sum += logits[v];
        }
        loss -= Math.log(logits[targets[s]] / sum + 1e-12);
        for (let v = 0; v < V; v++) {
          const g = logits[v] / sum - (v === targets[s] ? 1 : 0);
          gb[v] += g / n;
          if (Math.abs(g) < 1e-6) continue;
          for (let i = 0; i < d; i++) gW[i * V + v] += (f[i] * g) / n;
        }
      }
      this.trainedSteps++;
      const t = this.trainedSteps;
      const c1 = 1 - Math.pow(b1, t);
      const c2 = 1 - Math.pow(b2, t);
      for (let k = 0; k < W.length; k++) {
        mW[k] = b1 * mW[k] + (1 - b1) * gW[k];
        vW[k] = b2 * vW[k] + (1 - b2) * gW[k] * gW[k];
        W[k] -= (lr * (mW[k] / c1)) / (Math.sqrt(vW[k] / c2) + 1e-8);
      }
      for (let k = 0; k < V; k++) {
        mb[k] = b1 * mb[k] + (1 - b1) * gb[k];
        vb[k] = b2 * vb[k] + (1 - b2) * gb[k] * gb[k];
        b[k] -= (lr * (mb[k] / c1)) / (Math.sqrt(vb[k] / c2) + 1e-8);
      }
      losses.push(loss / n);
      this.lossHistory.push(loss / n);
      onEpoch?.(ep, loss / n);
    }
    return losses;
  }
}

export function topK(probs: Mat, rowIndex: number, vocab: Vocab, k: number): { token: string; p: number }[] {
  const V = probs.cols;
  const r = Array.from({ length: V }, (_, v) => ({ token: vocab.words[v], p: probs.data[rowIndex * V + v] }));
  return r.sort((a, b) => b.p - a.p).slice(0, k);
}
