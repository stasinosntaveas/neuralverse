import { featurize, type FeatureName, type Point2D } from './datasets';
import { lossValue, type LossName, type Network } from './mlp';
import { Optimizer, type OptimizerConfig } from './optimizers';
import { Rng } from './rng';

export interface Metrics {
  step: number;
  epoch: number;
  trainLoss: number;
  testLoss: number;
  trainAcc: number;
  testAcc: number;
}

export interface Snapshot {
  epoch: number;
  params: Float64Array;
  metrics: Metrics;
}

export interface TrainerOptions {
  loss: LossName;
  optimizer: OptimizerConfig;
  batchSize: number;
  /** L2 regularisation strength λ (adds λ/2·‖W‖² to the loss; biases are not decayed). */
  l2: number;
  features: FeatureName[];
}

/** Mini-batch trainer for a binary classifier on 2-D data. Every number it reports is computed, never simulated. */
export class Trainer {
  net: Network;
  opts: TrainerOptions;
  optimizer: Optimizer;
  train: Point2D[];
  test: Point2D[];
  step = 0;
  epoch = 0;
  history: Metrics[] = [];
  snapshots: Snapshot[] = [];
  /** Parameter change made by the most recent optimizer step, aligned with net.getFlat(). */
  lastUpdate: Float64Array;
  private cursor = 0;
  private order: number[] = [];
  private rng = new Rng(11);
  private trainX: number[][];
  private testX: number[][];

  constructor(net: Network, train: Point2D[], test: Point2D[], opts: TrainerOptions) {
    this.net = net;
    this.opts = opts;
    this.optimizer = new Optimizer(opts.optimizer);
    this.train = train;
    this.test = test;
    this.trainX = train.map((p) => featurize(p.x, p.y, opts.features));
    this.testX = test.map((p) => featurize(p.x, p.y, opts.features));
    this.lastUpdate = new Float64Array(net.numParams());
    this.reshuffle();
    this.record(true);
  }

  input(p: { x: number; y: number }): number[] {
    return featurize(p.x, p.y, this.opts.features);
  }

  setOptimizer(cfg: OptimizerConfig): void {
    const keepState = cfg.name === this.optimizer.cfg.name;
    if (keepState) Object.assign(this.optimizer.cfg, cfg);
    else this.optimizer = new Optimizer(cfg);
  }

  private reshuffle(): void {
    this.order = this.rng.shuffle(this.train.map((_, i) => i));
    this.cursor = 0;
  }

  /** Runs one mini-batch: forward, backward, regularise, optimise. Returns the batch loss. */
  trainStep(): number {
    const { net, opts } = this;
    if (this.cursor >= this.order.length) {
      this.epoch++;
      this.reshuffle();
      if (this.epoch % 5 === 0) this.record(true);
    }
    const end = Math.min(this.order.length, this.cursor + opts.batchSize);
    const batch = this.order.slice(this.cursor, end);
    this.cursor = end;

    net.zeroGrad();
    let loss = 0;
    const scale = 1 / batch.length;
    for (const i of batch) {
      const trace = net.forward(this.trainX[i]);
      const y = this.train[i].label;
      loss += lossValue(trace.a[trace.a.length - 1][0], y, opts.loss);
      net.backward(trace, [y], opts.loss, scale);
    }
    loss /= batch.length;
    if (opts.l2 > 0) {
      for (const l of net.layers) {
        for (let k = 0; k < l.W.length; k++) {
          l.dW[k] += opts.l2 * l.W[k];
          loss += 0.5 * opts.l2 * l.W[k] * l.W[k];
        }
      }
    }
    const before = net.getFlat();
    this.optimizer.step(net.params());
    const after = net.getFlat();
    for (let k = 0; k < after.length; k++) this.lastUpdate[k] = after[k] - before[k];
    this.step++;
    if (this.step % 10 === 0) this.record(false);
    return loss;
  }

  /** Mean loss and accuracy over a set of points. */
  evaluate(which: 'train' | 'test'): { loss: number; acc: number } {
    const X = which === 'train' ? this.trainX : this.testX;
    const pts = which === 'train' ? this.train : this.test;
    if (pts.length === 0) return { loss: 0, acc: 0 };
    let loss = 0;
    let correct = 0;
    for (let k = 0; k < pts.length; k++) {
      const p = this.net.predict(X[k])[0];
      loss += lossValue(p, pts[k].label, this.opts.loss);
      if ((p >= 0.5 ? 1 : 0) === pts[k].label) correct++;
    }
    return { loss: loss / pts.length, acc: correct / pts.length };
  }

  record(snapshot: boolean): Metrics {
    const tr = this.evaluate('train');
    const te = this.evaluate('test');
    const m: Metrics = { step: this.step, epoch: this.epoch, trainLoss: tr.loss, testLoss: te.loss, trainAcc: tr.acc, testAcc: te.acc };
    this.history.push(m);
    if (this.history.length > 2000) this.history.splice(0, this.history.length - 2000);
    if (snapshot) {
      this.snapshots.push({ epoch: this.epoch, params: this.net.getFlat(), metrics: m });
      if (this.snapshots.length > 200) this.snapshots.splice(1, 1); // keep the initial state forever
    }
    return m;
  }

  get latest(): Metrics {
    return this.history[this.history.length - 1];
  }

  /** Loss of the full training set (with L2) at an arbitrary parameter vector. Used for loss-landscape slices. */
  lossAt(params: Float64Array, probe: Network): number {
    probe.setFlat(params);
    let loss = 0;
    for (let k = 0; k < this.train.length; k++) loss += lossValue(probe.predict(this.trainX[k])[0], this.train[k].label, this.opts.loss);
    loss /= Math.max(1, this.train.length);
    if (this.opts.l2 > 0) {
      for (const l of probe.layers) for (let k = 0; k < l.W.length; k++) loss += 0.5 * this.opts.l2 * l.W[k] * l.W[k];
    }
    return loss;
  }
}

/** Evaluates the network's output probability on an n×n grid over [-1, 1]². Row-major, y from top (1) to bottom (−1). */
export function decisionGrid(net: Network, features: FeatureName[], n: number): Float32Array {
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++) {
    const y = 1 - (2 * r) / (n - 1);
    for (let c = 0; c < n; c++) {
      const x = -1 + (2 * c) / (n - 1);
      out[r * n + c] = net.predict(featurize(x, y, features))[0];
    }
  }
  return out;
}
