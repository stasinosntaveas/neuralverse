/** Activation functions with analytic derivatives (w.r.t. the pre-activation z). */
export type ActivationName = 'relu' | 'leakyRelu' | 'sigmoid' | 'tanh' | 'gelu' | 'softplus' | 'swish' | 'linear';

export interface Activation {
  name: ActivationName;
  label: string;
  f: (z: number) => number;
  df: (z: number) => number;
  /** LaTeX formula shown in the Microscope. */
  tex: string;
  description: string;
}

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
export const sigmoid = (z: number): number => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

function geluF(z: number): number {
  const u = SQRT_2_OVER_PI * (z + 0.044715 * z * z * z);
  return 0.5 * z * (1 + Math.tanh(u));
}
function geluDf(z: number): number {
  const u = SQRT_2_OVER_PI * (z + 0.044715 * z * z * z);
  const t = Math.tanh(u);
  const du = SQRT_2_OVER_PI * (1 + 3 * 0.044715 * z * z);
  return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * du;
}
const softplus = (z: number): number => (z > 30 ? z : Math.log1p(Math.exp(z)));

export const ACTIVATIONS: Record<ActivationName, Activation> = {
  relu: {
    name: 'relu',
    label: 'ReLU',
    f: (z) => (z > 0 ? z : 0),
    df: (z) => (z > 0 ? 1 : 0),
    tex: '\\mathrm{ReLU}(z)=\\max(0,z)',
    description: 'Passes positive signals unchanged and silences negative ones. Cheap, sparse, and the default for hidden layers.',
  },
  leakyRelu: {
    name: 'leakyRelu',
    label: 'Leaky ReLU',
    f: (z) => (z > 0 ? z : 0.05 * z),
    df: (z) => (z > 0 ? 1 : 0.05),
    tex: '\\mathrm{LReLU}(z)=\\max(0.05z,\\,z)',
    description: 'Like ReLU but keeps a small slope for negative inputs so neurons can never fully “die”.',
  },
  sigmoid: {
    name: 'sigmoid',
    label: 'Sigmoid',
    f: sigmoid,
    df: (z) => {
      const s = sigmoid(z);
      return s * (1 - s);
    },
    tex: '\\sigma(z)=\\frac{1}{1+e^{-z}}',
    description: 'Squashes any input into (0, 1). Natural for probabilities, but saturates and shrinks gradients at the extremes.',
  },
  tanh: {
    name: 'tanh',
    label: 'Tanh',
    f: Math.tanh,
    df: (z) => {
      const t = Math.tanh(z);
      return 1 - t * t;
    },
    tex: '\\tanh(z)=\\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}',
    description: 'Zero-centred squashing into (−1, 1). Smooth and symmetric; saturates for large |z|.',
  },
  gelu: {
    name: 'gelu',
    label: 'GELU',
    f: geluF,
    df: geluDf,
    tex: '\\mathrm{GELU}(z)\\approx\\tfrac{1}{2}z\\left(1+\\tanh\\left[\\sqrt{2/\\pi}\\,(z+0.044715z^{3})\\right]\\right)',
    description: 'Smooth, probabilistic gate used inside transformers (GPT, BERT). Weighs inputs by how likely they are to be positive.',
  },
  softplus: {
    name: 'softplus',
    label: 'Softplus',
    f: softplus,
    df: sigmoid,
    tex: '\\mathrm{softplus}(z)=\\ln(1+e^{z})',
    description: 'A smooth version of ReLU. Its derivative is exactly the sigmoid.',
  },
  swish: {
    name: 'swish',
    label: 'Swish / SiLU',
    f: (z) => z * sigmoid(z),
    df: (z) => {
      const s = sigmoid(z);
      return s + z * s * (1 - s);
    },
    tex: '\\mathrm{SiLU}(z)=z\\,\\sigma(z)',
    description: 'Self-gated activation: the input decides how much of itself passes through. Non-monotonic just below zero.',
  },
  linear: {
    name: 'linear',
    label: 'Linear',
    f: (z) => z,
    df: () => 1,
    tex: 'f(z)=z',
    description: 'Identity. A stack of purely linear layers collapses into a single linear map — non-linearity is what gives depth its power.',
  },
};

export const ACTIVATION_NAMES = Object.keys(ACTIVATIONS) as ActivationName[];
