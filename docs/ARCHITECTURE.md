# NeuralVerse architecture

## Design principles

1. **Computation first.** Every visual element is derived from a computed value. Animations only interpolate between real states (for example, a ball moves between successive optimizer iterates).
2. **Everything inspectable.** Engines keep their intermediate tensors (`ForwardTrace`, `TransformerTrace`, `CnnTrace`, diffusion frames) so the UI can show any value and the Microscope can explain it.
3. **Small, honest models.** Models are sized so that every value can be inspected at interactive frame rates. Wherever a model is simplified, the UI says so.
4. **Modules, not a monolith.** Labs share only the engine, the UI kit and the Microscope.

## Layers

```
┌───────────────────────────────────────────────────────────────┐
│ App shell (App.tsx): top bar, lab routing (#/lab-id), intro   │
├───────────────┬───────────────────────────────────────────────┤
│ labs/*        │ One folder per lab: Zustand store + R3F scene │
│               │ + side panels + Microscope bodies             │
├───────────────┼───────────────────────────────────────────────┤
│ ui/*          │ Scene (stage, bloom, orbit), HeightField,     │
│               │ Heatmap, LineChart, FunctionPlot, Tex,        │
│               │ controls, Microscope, SubLabs                 │
├───────────────┼───────────────────────────────────────────────┤
│ state/        │ useMicroscope (global inspector)              │
├───────────────┴───────────────────────────────────────────────┤
│ engine/*  pure TypeScript math, no DOM, unit-tested           │
└───────────────────────────────────────────────────────────────┘
```

### Engine (`src/engine`)

| Module | Contents |
|---|---|
| `rng.ts` | Seeded PRNG (mulberry32), normal sampling and shuffling. Every experiment is reproducible. |
| `activations.ts` | Eight activations with analytic derivatives and LaTeX. |
| `mlp.ts` | `Network`: dense layers, forward trace, back-propagation into `dW`/`db`, ablation masks, flat parameter vectors, cloning. BCE and MSE losses. |
| `optimizers.ts` | SGD, Momentum, Nesterov, AdaGrad, RMSProp and Adam operating on `{value, grad}` tensors, so the same code drives the network and 2D surfaces. |
| `datasets.ts` | Six 2D datasets, engineered features and a deterministic split. |
| `trainer.ts` | Mini-batch training, L2, metrics history, snapshots for the timeline, last-update tracking and decision grids. |
| `analysis.ts` | Output sensitivity ∂ŷ/∂z, gradient×input attribution, ablation effect, and experiment file export and validation. |
| `landscapes.ts` | Analytic surfaces, optimizer trajectories with outcome classification, and filter-normalized loss-landscape slices with projection. |
| `linalg.ts` | Small dense matrices, softmax, LayerNorm, a Jacobi symmetric eigensolver and PCA. |
| `transformer.ts` | Tokenizer vocabulary, sinusoidal PE, a pre-LN causal transformer with full traces, and readout training (softmax cross-entropy with Adam). |
| `cnn.ts` | Procedural shape images, `TinyCNN` forward and backward passes, SGD training and Grad-CAM. |
| `diffusion.ts` | Gaussian-mixture datasets, linear and cosine schedules, the exact score, DDPM and DDIM samplers and the forward process. |
| `rl.ts` | Grid world, Q-learning and value iteration. |
| `corpus.ts`, `embeddings.ts` | The synthetic corpus, PPMI + SVD embeddings, nearest neighbours, analogies, PCA projection and exact t-SNE. |

### Labs (`src/labs`)

Each lab is a default-exported React component registered in `labs/registry.ts`, and is code-split with `React.lazy`. A lab usually has:

- a **store** (Zustand) holding the model instance and a `version` counter. Engine objects are mutated in place for speed, and `version` is bumped so React and the 3D scene re-read them.
- a **scene** of React Three Fiber components. Large element counts use `InstancedMesh`, with one draw call for all synapses, transformer cells or CNN voxels, and picking by `instanceId`.
- **inspector bodies**: components passed to `useMicroscope.inspect()`. They subscribe to the lab store, so values stay live while training runs.

The Neural Core store is shared with the Heatmap Laboratory and with the "Your network's loss landscape" view, so all three show the same network.

### Performance notes

- Training runs inside `requestAnimationFrame`, with a configurable number of steps per frame.
- Neuron field textures (a 22×22 forward-pass grid for every neuron) are recomputed at most about 7 times per second.
- The transformer readout and CNN training are chunked across frames, so the UI stays responsive while they train on first open.
- `three`, the R3F stack and KaTeX are split into separate cacheable chunks.

## Adding a lab

1. Create `src/labs/<id>/<Name>Lab.tsx` with a default export.
2. Put the math in `src/engine/<topic>.ts`, with tests in `src/engine/*.test.ts`.
3. Add an entry to `LABS` in `src/labs/registry.ts`.
4. Use `Scene`, `Panel`, `Heatmap` and `useMicroscope` for a consistent look and inspectability.
