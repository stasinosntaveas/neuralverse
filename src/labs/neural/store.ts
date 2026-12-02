import { create } from 'zustand';
import type { ActivationName } from '../../engine/activations';
import { exportExperiment, parseExperiment, type Experiment } from '../../engine/analysis';
import { makeDataset, split, type DatasetName, type FeatureName } from '../../engine/datasets';
import { Network, type LayerSpec, type LossName } from '../../engine/mlp';
import type { OptimizerName } from '../../engine/optimizers';
import { Trainer } from '../../engine/trainer';

export interface NeuralConfig {
  dataset: DatasetName;
  noise: number;
  features: FeatureName[];
  /** Hidden layers + output layer (last). */
  layers: LayerSpec[];
  loss: LossName;
  optimizer: OptimizerName;
  lr: number;
  batchSize: number;
  l2: number;
  seed: number;
}

export type Selection =
  | { kind: 'neuron'; layer: number; index: number } // layer −1 = input layer
  | { kind: 'weight'; layer: number; from: number; to: number }
  | null;

export const DEFAULT_CONFIG: NeuralConfig = {
  dataset: 'circles',
  noise: 0.04,
  features: ['x', 'y'],
  layers: [
    { size: 6, activation: 'tanh' },
    { size: 5, activation: 'tanh' },
    { size: 1, activation: 'sigmoid' },
  ],
  loss: 'bce',
  optimizer: 'adam',
  lr: 0.03,
  batchSize: 16,
  l2: 0,
  seed: 7,
};

export interface Preset {
  id: string;
  title: string;
  lesson: string;
  config: Partial<NeuralConfig>;
}

export const PRESETS: Preset[] = [
  {
    id: 'xor-single',
    title: 'One neuron vs XOR',
    lesson: 'A single neuron draws one straight line. XOR needs two. Watch the loss plateau, then add a hidden layer.',
    config: { dataset: 'xor', noise: 0.02, layers: [{ size: 1, activation: 'sigmoid' }], optimizer: 'adam', lr: 0.05, features: ['x', 'y'] },
  },
  {
    id: 'xor-hidden',
    title: 'XOR solved by depth',
    lesson: 'Four hidden neurons compose two half-planes into the XOR pattern. Click hidden neurons to see each one’s half-plane.',
    config: { dataset: 'xor', noise: 0.02, layers: [{ size: 4, activation: 'tanh' }, { size: 1, activation: 'sigmoid' }], optimizer: 'adam', lr: 0.05, features: ['x', 'y'] },
  },
  {
    id: 'feature-eng',
    title: 'Feature engineering',
    lesson: 'With x₁² and x₂² as inputs, circles become linearly separable — a network with no hidden layer solves them.',
    config: { dataset: 'circles', noise: 0.04, layers: [{ size: 1, activation: 'sigmoid' }], features: ['x2', 'y2'], optimizer: 'adam', lr: 0.1 },
  },
  {
    id: 'spiral',
    title: 'The spiral challenge',
    lesson: 'Interleaved spirals need depth and width. Expect slow progress, then a sudden “click”.',
    config: { dataset: 'spiral', noise: 0.02, layers: [{ size: 8, activation: 'tanh' }, { size: 8, activation: 'tanh' }, { size: 6, activation: 'tanh' }, { size: 1, activation: 'sigmoid' }], optimizer: 'adam', lr: 0.02, features: ['x', 'y', 'sinx', 'siny'], batchSize: 10 },
  },
  {
    id: 'lr-too-high',
    title: 'Learning rate too high',
    lesson: 'Plain SGD with η = 3. The loss explodes and the boundary thrashes. Lower η and reset to fix it.',
    config: { dataset: 'gaussians', noise: 0.1, layers: [{ size: 4, activation: 'relu' }, { size: 1, activation: 'sigmoid' }], optimizer: 'sgd', lr: 3, features: ['x', 'y'] },
  },
  {
    id: 'overfit',
    title: 'Overfitting & L2',
    lesson: 'A wide network on noisy data memorises the training set; test loss rises. Turn L2 up to regularise.',
    config: { dataset: 'moons', noise: 0.25, layers: [{ size: 12, activation: 'relu' }, { size: 12, activation: 'relu' }, { size: 1, activation: 'sigmoid' }], optimizer: 'adam', lr: 0.03, l2: 0, batchSize: 8 },
  },
  {
    id: 'dead-relu',
    title: 'Dying ReLUs',
    lesson: 'Large learning rate + ReLU knocks neurons into permanent silence. Find the dead neurons (always-zero activation).',
    config: { dataset: 'circles', noise: 0.04, layers: [{ size: 8, activation: 'relu' }, { size: 8, activation: 'relu' }, { size: 1, activation: 'sigmoid' }], optimizer: 'sgd', lr: 1.2, features: ['x', 'y'] },
  },
];

interface NeuralState {
  config: NeuralConfig;
  trainer: Trainer;
  /** Increments whenever network values change so views re-render. */
  version: number;
  running: boolean;
  stepsPerFrame: number;
  selection: Selection;
  /** Input point (in data space) used for the live forward pass shown in 3D. */
  probe: { x: number; y: number };
  /** Index into trainer.snapshots when scrubbing the training timeline (null = live). */
  timeline: number | null;
  activePreset: string | null;
  showFields: boolean;
  showPulses: boolean;
  error: string | null;

  setConfig: (patch: Partial<NeuralConfig>, rebuild?: boolean) => void;
  rebuild: () => void;
  setRunning: (r: boolean) => void;
  setSpeed: (s: number) => void;
  step: (n?: number) => void;
  bump: () => void;
  select: (s: Selection) => void;
  setProbe: (p: { x: number; y: number }) => void;
  setWeight: (layer: number, to: number, from: number, v: number) => void;
  setBias: (layer: number, j: number, v: number) => void;
  setLayerActivation: (layer: number, a: ActivationName) => void;
  toggleAblate: (layer: number, j: number) => void;
  scrub: (idx: number | null) => void;
  applyPreset: (p: Preset) => void;
  exportJSON: () => string;
  importJSON: (text: string) => void;
  toggleView: (k: 'showFields' | 'showPulses') => void;
}

function buildTrainer(cfg: NeuralConfig, params?: ArrayLike<number>): Trainer {
  const data = makeDataset(cfg.dataset, 400, cfg.noise, 42);
  const { train, test } = split(data, 0.3);
  const net = new Network(cfg.features.length, cfg.layers, cfg.seed);
  if (params) net.setFlat(params);
  return new Trainer(net, train, test, {
    loss: cfg.loss,
    optimizer: { name: cfg.optimizer, lr: cfg.lr },
    batchSize: cfg.batchSize,
    l2: cfg.l2,
    features: cfg.features,
  });
}

const STRUCTURAL: (keyof NeuralConfig)[] = ['dataset', 'noise', 'features', 'layers', 'seed', 'loss'];

export const useNeural = create<NeuralState>((set, get) => ({
  config: DEFAULT_CONFIG,
  trainer: buildTrainer(DEFAULT_CONFIG),
  version: 0,
  running: false,
  stepsPerFrame: 2,
  selection: null,
  probe: { x: 0.35, y: 0.55 },
  timeline: null,
  activePreset: null,
  showFields: true,
  showPulses: true,
  error: null,

  setConfig: (patch, rebuild) => {
    const config = { ...get().config, ...patch };
    const structural = rebuild ?? STRUCTURAL.some((k) => k in patch);
    if (structural) {
      set({ config, trainer: buildTrainer(config), selection: null, timeline: null, version: get().version + 1 });
      return;
    }
    const t = get().trainer;
    t.setOptimizer({ name: config.optimizer, lr: config.lr });
    t.opts.batchSize = config.batchSize;
    t.opts.l2 = config.l2;
    set({ config, version: get().version + 1 });
  },
  rebuild: () => set((s) => ({ trainer: buildTrainer(s.config), timeline: null, version: s.version + 1 })),
  setRunning: (running) => {
    if (running && get().timeline !== null) get().scrub(null);
    set({ running });
  },
  setSpeed: (stepsPerFrame) => set({ stepsPerFrame }),
  step: (n = 1) => {
    const { trainer, timeline } = get();
    if (timeline !== null) get().scrub(null);
    for (let i = 0; i < n; i++) trainer.trainStep();
    const lossOk = Number.isFinite(trainer.latest.trainLoss);
    set((s) => ({ version: s.version + 1, running: lossOk ? s.running : false, error: lossOk ? null : 'Training diverged (loss is not finite). Lower the learning rate and reset.' }));
  },
  bump: () => set((s) => ({ version: s.version + 1 })),
  select: (selection) => set({ selection }),
  setProbe: (probe) => set((s) => ({ probe, version: s.version + 1 })),
  setWeight: (layer, to, from, v) => {
    const l = get().trainer.net.layers[layer];
    l.W[to * l.inSize + from] = v;
    set((s) => ({ version: s.version + 1 }));
  },
  setBias: (layer, j, v) => {
    get().trainer.net.layers[layer].b[j] = v;
    set((s) => ({ version: s.version + 1 }));
  },
  setLayerActivation: (layer, a) => {
    const { config, trainer } = get();
    const layers = config.layers.map((l, i) => (i === layer ? { ...l, activation: a } : l));
    // Keep the learned weights; only the non-linearity changes.
    trainer.net.layers[layer].activation = a;
    set((s) => ({ config: { ...config, layers }, version: s.version + 1 }));
  },
  toggleAblate: (layer, j) => {
    const l = get().trainer.net.layers[layer];
    l.ablated[j] = l.ablated[j] ? 0 : 1;
    set((s) => ({ version: s.version + 1 }));
  },
  scrub: (idx) => {
    const { trainer, timeline } = get();
    if (idx === null) {
      if (timeline !== null && trainer.snapshots.length) trainer.net.setFlat(trainer.snapshots[trainer.snapshots.length - 1].params);
      set((s) => ({ timeline: null, version: s.version + 1 }));
      return;
    }
    if (timeline === null && trainer.snapshots.length) {
      // Save the live state as the newest snapshot so returning to "live" restores it exactly.
      trainer.record(true);
    }
    const snap = trainer.snapshots[Math.max(0, Math.min(trainer.snapshots.length - 1, idx))];
    trainer.net.setFlat(snap.params);
    set((s) => ({ timeline: idx, running: false, version: s.version + 1 }));
  },
  applyPreset: (p) => {
    const config = { ...DEFAULT_CONFIG, ...p.config };
    set((s) => ({ config, trainer: buildTrainer(config), activePreset: p.id, selection: null, timeline: null, running: false, error: null, version: s.version + 1 }));
  },
  exportJSON: () => {
    const { config, trainer } = get();
    return exportExperiment({ ...config, params: Array.from(trainer.net.getFlat()) });
  },
  importJSON: (text) => {
    try {
      const e: Experiment = parseExperiment(text);
      const config: NeuralConfig = { dataset: e.dataset, noise: e.noise, features: e.features, layers: e.layers, loss: e.loss, optimizer: e.optimizer, lr: e.lr, batchSize: e.batchSize, l2: e.l2, seed: e.seed };
      set((s) => ({ config, trainer: buildTrainer(config, e.params), selection: null, timeline: null, running: false, error: null, activePreset: null, version: s.version + 1 }));
    } catch (err) {
      set({ error: (err as Error).message });
    }
  },
  toggleView: (k) => set((s) => ({ [k]: !s[k] }) as Partial<NeuralState>),
}));

/** Feature vector for the current probe point. */
export function probeInput(): number[] {
  const { trainer, probe } = useNeural.getState();
  return trainer.input(probe);
}
