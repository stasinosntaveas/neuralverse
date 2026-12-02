export type OptimizerName = 'sgd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam';

export interface OptimizerConfig {
  name: OptimizerName;
  lr: number;
  /** Momentum coefficient (momentum / nesterov) or β₁ (adam). */
  beta1?: number;
  /** Squared-gradient decay (rmsprop) or β₂ (adam). */
  beta2?: number;
  eps?: number;
}

export interface Tensor {
  value: Float64Array;
  grad: Float64Array;
}

export const OPTIMIZER_INFO: Record<OptimizerName, { label: string; tex: string; description: string }> = {
  sgd: {
    label: 'SGD',
    tex: '\\theta \\leftarrow \\theta - \\eta\\,\\nabla_\\theta\\mathcal{L}',
    description: 'Plain gradient descent: take a step of size η straight downhill.',
  },
  momentum: {
    label: 'Momentum',
    tex: 'v \\leftarrow \\mu v - \\eta\\nabla\\mathcal{L},\\quad \\theta \\leftarrow \\theta + v',
    description: 'Accumulates a velocity, so it builds speed along consistent directions and damps zig-zagging.',
  },
  nesterov: {
    label: 'Nesterov',
    tex: 'v \\leftarrow \\mu v - \\eta\\nabla\\mathcal{L},\\quad \\theta \\leftarrow \\theta + \\mu v - \\eta\\nabla\\mathcal{L}',
    description: 'Momentum with a look-ahead correction; tends to overshoot less than classical momentum.',
  },
  adagrad: {
    label: 'AdaGrad',
    tex: 'G \\leftarrow G + g^2,\\quad \\theta \\leftarrow \\theta - \\frac{\\eta}{\\sqrt{G}+\\epsilon} g',
    description: 'Per-parameter learning rates that shrink for parameters that have seen large gradients.',
  },
  rmsprop: {
    label: 'RMSProp',
    tex: 's \\leftarrow \\beta s + (1-\\beta)g^2,\\quad \\theta \\leftarrow \\theta - \\frac{\\eta}{\\sqrt{s}+\\epsilon} g',
    description: 'AdaGrad with a moving average, so the step size can recover after steep regions.',
  },
  adam: {
    label: 'Adam',
    tex: '\\theta \\leftarrow \\theta - \\eta\\,\\frac{\\hat m}{\\sqrt{\\hat v}+\\epsilon}',
    description: 'Momentum on the gradient (m) plus RMSProp-style scaling (v), with bias correction. The workhorse of deep learning.',
  },
};

/** A stateful optimizer that updates a fixed list of tensors in place. */
export class Optimizer {
  cfg: Required<OptimizerConfig>;
  private state: Float64Array[][] = [];
  private t = 0;

  constructor(cfg: OptimizerConfig) {
    this.cfg = { beta1: 0.9, beta2: 0.999, eps: 1e-8, ...cfg };
    if (this.cfg.name === 'rmsprop' && cfg.beta2 === undefined) this.cfg.beta2 = 0.9;
  }

  reset(): void {
    this.state = [];
    this.t = 0;
  }

  get steps(): number {
    return this.t;
  }

  step(tensors: Tensor[]): void {
    const { name, lr, beta1, beta2, eps } = this.cfg;
    this.t++;
    tensors.forEach((p, idx) => {
      if (!this.state[idx]) this.state[idx] = [new Float64Array(p.value.length), new Float64Array(p.value.length)];
      const [s1, s2] = this.state[idx];
      const w = p.value;
      const g = p.grad;
      for (let k = 0; k < w.length; k++) {
        const gk = g[k];
        switch (name) {
          case 'sgd':
            w[k] -= lr * gk;
            break;
          case 'momentum':
            s1[k] = beta1 * s1[k] - lr * gk;
            w[k] += s1[k];
            break;
          case 'nesterov': {
            s1[k] = beta1 * s1[k] - lr * gk;
            w[k] += beta1 * s1[k] - lr * gk;
            break;
          }
          case 'adagrad':
            s2[k] += gk * gk;
            w[k] -= (lr * gk) / (Math.sqrt(s2[k]) + eps);
            break;
          case 'rmsprop':
            s2[k] = beta2 * s2[k] + (1 - beta2) * gk * gk;
            w[k] -= (lr * gk) / (Math.sqrt(s2[k]) + eps);
            break;
          case 'adam': {
            s1[k] = beta1 * s1[k] + (1 - beta1) * gk;
            s2[k] = beta2 * s2[k] + (1 - beta2) * gk * gk;
            const mHat = s1[k] / (1 - Math.pow(beta1, this.t));
            const vHat = s2[k] / (1 - Math.pow(beta2, this.t));
            w[k] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
            break;
          }
        }
      }
    });
  }
}
