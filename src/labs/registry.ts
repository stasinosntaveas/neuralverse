import { lazy, type ComponentType, type LazyExoticComponent } from 'react';

/**
 * Every laboratory is a self-contained module: its own store, scene and panels, sharing only the
 * math engine, UI kit and the AI Microscope. Adding a lab = adding one entry here.
 */
export interface LabDef {
  id: string;
  title: string;
  short: string;
  tagline: string;
  glyph: string;
  component: LazyExoticComponent<ComponentType>;
}

export const LABS: LabDef[] = [
  { id: 'neural', title: 'Neural Core', short: 'Neural Core', glyph: '◉', tagline: 'A living network: train it, edit any weight, watch signals and gradients flow.', component: lazy(() => import('./neural/NeuralLab')) },
  { id: 'math', title: 'Mathematical Universe', short: 'Math', glyph: '∇', tagline: 'Loss landscapes, optimizers and activation functions — computed, not animated.', component: lazy(() => import('./math/MathLab')) },
  { id: 'heatmaps', title: 'Heatmap Laboratory', short: 'Heatmaps', glyph: '▦', tagline: 'Weights, activations, gradients and attributions of the live network as matrices.', component: lazy(() => import('./heatmaps/HeatmapLab')) },
  { id: 'transformer', title: 'Transformer Lab', short: 'Transformer', glyph: '⟁', tagline: 'Type a sentence and follow it through a real transformer, tensor by tensor.', component: lazy(() => import('./transformer/TransformerLab')) },
  { id: 'vision', title: 'Vision Lab', short: 'Vision', glyph: '◫', tagline: 'Draw a shape. A CNN trained in your browser classifies it and shows where it looked.', component: lazy(() => import('./vision/VisionLab')) },
  { id: 'diffusion', title: 'Diffusion Lab', short: 'Diffusion', glyph: '≋', tagline: 'Watch pure noise become structure under the exact reverse diffusion process.', component: lazy(() => import('./diffusion/DiffusionLab')) },
  { id: 'rl', title: 'Reinforcement Learning Lab', short: 'RL', glyph: '⌖', tagline: 'A Q-learning agent explores a maze; every Q-value is visible.', component: lazy(() => import('./rl/RLLab')) },
  { id: 'embeddings', title: 'Embedding Lab', short: 'Embeddings', glyph: '✦', tagline: 'Word vectors learned from co-occurrence, projected to 3-D. Similarity and analogies.', component: lazy(() => import('./embeddings/EmbeddingLab')) },
];

export function labById(id: string): LabDef {
  return LABS.find((l) => l.id === id) ?? LABS[0];
}
