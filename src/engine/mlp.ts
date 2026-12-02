import { ACTIVATIONS, type ActivationName } from './activations';
import { Rng } from './rng';

export type LossName = 'bce' | 'mse';

export interface LayerSpec {
  size: number;
  activation: ActivationName;
}

/** A trainable tensor and its gradient. Optimizers operate on lists of these. */
export interface Param {
  name: string;
  value: Float64Array;
  grad: Float64Array;
}

/** A fully-connected layer. W is stored row-major: W[j * inSize + i] connects input i → neuron j. */
export interface DenseLayer {
  inSize: number;
  outSize: number;
  activation: ActivationName;
  W: Float64Array;
  b: Float64Array;
  dW: Float64Array;
  db: Float64Array;
  /** 1 = neuron ablated (its activation is forced to 0). Used by the interpretability tools. */
  ablated: Uint8Array;
}

/** Everything computed during a forward pass, kept so it can be visualised and back-propagated. */
export interface ForwardTrace {
  /** a[0] is the input; a[l + 1] is the output of layer l. */
  a: Float64Array[];
  /** z[l] is the pre-activation (weighted sum + bias) of layer l. */
  z: Float64Array[];
}

export interface BackwardTrace {
  /** delta[l] = ∂L/∂z for layer l. */
  delta: Float64Array[];
}

const EPS = 1e-12;

export class Network {
  readonly inputSize: number;
  layers: DenseLayer[];

  constructor(inputSize: number, specs: LayerSpec[], seed = 7) {
    if (inputSize < 1) throw new Error('inputSize must be ≥ 1');
    if (specs.length < 1) throw new Error('network needs at least one layer');
    this.inputSize = inputSize;
    const rng = new Rng(seed);
    let prev = inputSize;
    this.layers = specs.map((s) => {
      const layer = makeLayer(prev, s.size, s.activation);
      initLayer(layer, rng);
      prev = s.size;
      return layer;
    });
  }

  get outputSize(): number {
    return this.layers[this.layers.length - 1].outSize;
  }

  get sizes(): number[] {
    return [this.inputSize, ...this.layers.map((l) => l.outSize)];
  }

  numParams(): number {
    return this.layers.reduce((n, l) => n + l.W.length + l.b.length, 0);
  }

  reinitialize(seed: number): void {
    const rng = new Rng(seed);
    for (const l of this.layers) initLayer(l, rng);
  }

  forward(x: ArrayLike<number>): ForwardTrace {
    if (x.length !== this.inputSize) throw new Error(`expected ${this.inputSize} inputs, got ${x.length}`);
    const a: Float64Array[] = [Float64Array.from(x)];
    const z: Float64Array[] = [];
    for (const layer of this.layers) {
      const input = a[a.length - 1];
      const zl = new Float64Array(layer.outSize);
      const al = new Float64Array(layer.outSize);
      const act = ACTIVATIONS[layer.activation];
      for (let j = 0; j < layer.outSize; j++) {
        let s = layer.b[j];
        const row = j * layer.inSize;
        for (let i = 0; i < layer.inSize; i++) s += layer.W[row + i] * input[i];
        zl[j] = s;
        al[j] = layer.ablated[j] ? 0 : act.f(s);
      }
      z.push(zl);
      a.push(al);
    }
    return { a, z };
  }

  /** Convenience: forward pass returning only the output vector. */
  predict(x: ArrayLike<number>): Float64Array {
    const t = this.forward(x);
    return t.a[t.a.length - 1];
  }

  /**
   * Back-propagates one example. Adds `scale * ∂L/∂θ` into every layer's dW/db,
   * and returns the per-layer error signals δ = ∂L/∂z.
   */
  backward(trace: ForwardTrace, target: ArrayLike<number>, loss: LossName, scale = 1): BackwardTrace {
    const L = this.layers.length;
    const delta: Float64Array[] = new Array(L);
    const out = trace.a[L];
    const last = this.layers[L - 1];
    const dOut = new Float64Array(last.outSize);
    for (let j = 0; j < last.outSize; j++) {
      const zj = trace.z[L - 1][j];
      if (last.ablated[j]) {
        dOut[j] = 0;
      } else if (loss === 'bce' && last.activation === 'sigmoid') {
        // σ + binary cross-entropy simplifies to (a − y).
        dOut[j] = out[j] - target[j];
      } else {
        dOut[j] = lossGradient(out[j], target[j], loss) * ACTIVATIONS[last.activation].df(zj);
      }
    }
    delta[L - 1] = dOut;

    for (let l = L - 2; l >= 0; l--) {
      const layer = this.layers[l];
      const next = this.layers[l + 1];
      const dNext = delta[l + 1];
      const d = new Float64Array(layer.outSize);
      const act = ACTIVATIONS[layer.activation];
      for (let i = 0; i < layer.outSize; i++) {
        if (layer.ablated[i]) continue;
        let s = 0;
        for (let j = 0; j < next.outSize; j++) s += next.W[j * next.inSize + i] * dNext[j];
        d[i] = s * act.df(trace.z[l][i]);
      }
      delta[l] = d;
    }

    for (let l = 0; l < L; l++) {
      const layer = this.layers[l];
      const input = trace.a[l];
      const d = delta[l];
      for (let j = 0; j < layer.outSize; j++) {
        const dj = d[j] * scale;
        if (dj === 0) continue;
        layer.db[j] += dj;
        const row = j * layer.inSize;
        for (let i = 0; i < layer.inSize; i++) layer.dW[row + i] += dj * input[i];
      }
    }
    return { delta };
  }

  zeroGrad(): void {
    for (const l of this.layers) {
      l.dW.fill(0);
      l.db.fill(0);
    }
  }

  params(): Param[] {
    const out: Param[] = [];
    this.layers.forEach((l, i) => {
      out.push({ name: `W${i + 1}`, value: l.W, grad: l.dW });
      out.push({ name: `b${i + 1}`, value: l.b, grad: l.db });
    });
    return out;
  }

  /** All parameters as one flat vector (W1, b1, W2, b2, …). */
  getFlat(): Float64Array {
    const flat = new Float64Array(this.numParams());
    let o = 0;
    for (const l of this.layers) {
      flat.set(l.W, o);
      o += l.W.length;
      flat.set(l.b, o);
      o += l.b.length;
    }
    return flat;
  }

  setFlat(flat: ArrayLike<number>): void {
    if (flat.length !== this.numParams()) throw new Error('parameter vector has the wrong length');
    let o = 0;
    for (const l of this.layers) {
      for (let k = 0; k < l.W.length; k++) l.W[k] = flat[o++];
      for (let k = 0; k < l.b.length; k++) l.b[k] = flat[o++];
    }
  }

  clone(): Network {
    const n = Object.create(Network.prototype) as Network;
    (n as { inputSize: number }).inputSize = this.inputSize;
    n.layers = this.layers.map((l) => ({
      ...l,
      W: Float64Array.from(l.W),
      b: Float64Array.from(l.b),
      dW: Float64Array.from(l.dW),
      db: Float64Array.from(l.db),
      ablated: Uint8Array.from(l.ablated),
    }));
    return n;
  }
}

function makeLayer(inSize: number, outSize: number, activation: ActivationName): DenseLayer {
  return {
    inSize,
    outSize,
    activation,
    W: new Float64Array(inSize * outSize),
    b: new Float64Array(outSize),
    dW: new Float64Array(inSize * outSize),
    db: new Float64Array(outSize),
    ablated: new Uint8Array(outSize),
  };
}

/** He initialisation for ReLU-family layers, Xavier/Glorot for the rest. */
function initLayer(layer: DenseLayer, rng: Rng): void {
  const reluLike = layer.activation === 'relu' || layer.activation === 'leakyRelu' || layer.activation === 'gelu' || layer.activation === 'swish';
  const std = reluLike ? Math.sqrt(2 / layer.inSize) : Math.sqrt(2 / (layer.inSize + layer.outSize));
  for (let k = 0; k < layer.W.length; k++) layer.W[k] = rng.normal() * std;
  layer.b.fill(reluLike ? 0.01 : 0);
  layer.dW.fill(0);
  layer.db.fill(0);
}

export function lossValue(pred: number, target: number, loss: LossName): number {
  if (loss === 'mse') return 0.5 * (pred - target) ** 2;
  const p = Math.min(1 - EPS, Math.max(EPS, pred));
  return -(target * Math.log(p) + (1 - target) * Math.log(1 - p));
}

export function lossGradient(pred: number, target: number, loss: LossName): number {
  if (loss === 'mse') return pred - target;
  const p = Math.min(1 - 1e-7, Math.max(1e-7, pred));
  return (p - target) / (p * (1 - p));
}

export const LOSS_TEX: Record<LossName, string> = {
  bce: '\\mathcal{L}=-\\big[y\\ln\\hat y+(1-y)\\ln(1-\\hat y)\\big]',
  mse: '\\mathcal{L}=\\tfrac12(\\hat y-y)^2',
};
