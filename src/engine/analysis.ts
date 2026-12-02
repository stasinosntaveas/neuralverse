import { ACTIVATIONS, type ActivationName } from './activations';
import { DATASET_INFO, FEATURE_NAMES, type DatasetName, type FeatureName } from './datasets';
import { Network, type ForwardTrace, type LayerSpec, type LossName } from './mlp';
import { OPTIMIZER_INFO, type OptimizerName } from './optimizers';

/**
 * Sensitivity of the network output ŷ to every neuron's pre-activation: ∂ŷ/∂z[l][j].
 * Computed by back-propagating 1 from the output (not from a loss).
 */
export function outputSensitivity(net: Network, trace: ForwardTrace): Float64Array[] {
  const L = net.layers.length;
  const s: Float64Array[] = new Array(L);
  const last = net.layers[L - 1];
  s[L - 1] = Float64Array.from({ length: last.outSize }, (_, j) => (last.ablated[j] ? 0 : ACTIVATIONS[last.activation].df(trace.z[L - 1][j])));
  for (let l = L - 2; l >= 0; l--) {
    const layer = net.layers[l];
    const next = net.layers[l + 1];
    s[l] = new Float64Array(layer.outSize);
    for (let i = 0; i < layer.outSize; i++) {
      if (layer.ablated[i]) continue;
      let g = 0;
      for (let j = 0; j < next.outSize; j++) g += next.W[j * next.inSize + i] * s[l + 1][j];
      s[l][i] = g * ACTIVATIONS[layer.activation].df(trace.z[l][i]);
    }
  }
  return s;
}

/** Gradient × input attribution for each input feature (the output's first-order sensitivity times the input). */
export function inputAttribution(net: Network, trace: ForwardTrace): Float64Array {
  const s = outputSensitivity(net, trace);
  const first = net.layers[0];
  const out = new Float64Array(net.inputSize);
  for (let i = 0; i < net.inputSize; i++) {
    let g = 0;
    for (let j = 0; j < first.outSize; j++) g += first.W[j * first.inSize + i] * s[0][j];
    out[i] = g * trace.a[0][i];
  }
  return out;
}

/** Change in the output if a neuron were ablated (forced to 0). */
export function ablationEffect(net: Network, x: ArrayLike<number>, layer: number, neuron: number): { before: number; after: number } {
  const before = net.predict(x)[0];
  const c = net.clone();
  c.layers[layer].ablated[neuron] = c.layers[layer].ablated[neuron] ? 0 : 1;
  return { before, after: c.predict(x)[0] };
}

/** Portable experiment file (.neuralverse.json). */
export interface Experiment {
  format: 'neuralverse-experiment';
  version: 1;
  dataset: DatasetName;
  noise: number;
  features: FeatureName[];
  layers: LayerSpec[];
  loss: LossName;
  optimizer: OptimizerName;
  lr: number;
  batchSize: number;
  l2: number;
  seed: number;
  params?: number[];
}

export function exportExperiment(e: Omit<Experiment, 'format' | 'version'>): string {
  return JSON.stringify({ format: 'neuralverse-experiment', version: 1, ...e }, null, 2);
}

/** Parses and validates an experiment file, throwing a readable error for anything malformed. */
export function parseExperiment(text: string): Experiment {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error('Not valid JSON.');
  }
  const o = raw as Record<string, unknown>;
  if (!o || o.format !== 'neuralverse-experiment') throw new Error('Not a NeuralVerse experiment file.');
  if (o.version !== 1) throw new Error(`Unsupported experiment version ${String(o.version)}.`);
  const need = (cond: boolean, msg: string) => {
    if (!cond) throw new Error(msg);
  };
  need(typeof o.dataset === 'string' && o.dataset in DATASET_INFO, 'Unknown dataset.');
  need(Array.isArray(o.features) && o.features.length > 0 && (o.features as string[]).every((f) => FEATURE_NAMES.includes(f as FeatureName)), 'Invalid input features.');
  need(Array.isArray(o.layers) && o.layers.length > 0 && o.layers.length <= 8, 'Invalid layers.');
  for (const l of o.layers as LayerSpec[]) need(Number.isInteger(l.size) && l.size >= 1 && l.size <= 16 && l.activation in ACTIVATIONS, 'Invalid layer specification.');
  need(o.loss === 'bce' || o.loss === 'mse', 'Invalid loss.');
  need(typeof o.optimizer === 'string' && o.optimizer in OPTIMIZER_INFO, 'Invalid optimizer.');
  for (const k of ['noise', 'lr', 'batchSize', 'l2', 'seed']) need(typeof o[k] === 'number' && Number.isFinite(o[k]), `Invalid ${k}.`);
  const exp = o as unknown as Experiment;
  if (exp.params !== undefined) {
    const net = new Network(exp.features.length, exp.layers);
    need(Array.isArray(exp.params) && exp.params.length === net.numParams() && exp.params.every((v) => typeof v === 'number' && Number.isFinite(v)), 'Weights do not match the architecture.');
  }
  return exp;
}

export const activationOptions = (Object.keys(ACTIVATIONS) as ActivationName[]).map((a) => ({ value: a, label: ACTIVATIONS[a].label }));
