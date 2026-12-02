# NeuralVerse

**An interactive 3D laboratory for seeing how artificial intelligence actually works.**

NeuralVerse is a browser application that lets people see, explore, edit and understand AI models from the inside. It is built like a scientific instrument: every particle, curve, heatmap and probability on screen comes from computation running in the browser (forward passes, back-propagation, optimizers, attention, convolution, diffusion sampling and Q-learning). Nothing is a pre-recorded animation.

![Neural Core](docs/screenshots/neural-core.jpg)

## Highlights

- **A living 3D neural network.** Train it live, watch forward signals and back-propagated gradients travel along the synapses, and see each neuron's response over the whole input space as a floating hologram.
- **Everything is editable.** Drag any weight or bias, change a layer's activation, ablate a neuron, add layers or neurons, and the network recomputes immediately.
- **The AI Microscope.** Click any neuron, synapse, matrix cell, token, attention weight, feature map, particle or grid state to see what it does, its formula, its live values, its gradient and its effect on the prediction.
- **Training timeline.** Scrub back through saved snapshots to see the same network at different stages of training.
- **Real loss landscapes.** Optimizers race across analytic surfaces, and a 2D slice through *your* network's real loss surface is computed from thousands of forward passes.
- **A transformer you can walk through.** Type a sentence and follow it through tokenization, embeddings, positional encoding, Q/K/V, causal self-attention, multi-head attention, the FFN, residuals and LayerNorm to the next-token distribution.
- **Seven more laboratories:** heatmaps, a CNN with Grad-CAM, diffusion, reinforcement learning, word embeddings with t-SNE, loss functions and activation functions.

## Laboratories

| Lab | What is computed live |
|---|---|
| **Neural Core** | Multi-layer perceptron (1–6 hidden layers, up to 16 neurons, 8 activations) trained with mini-batch back-propagation and SGD, Momentum, Nesterov, AdaGrad, RMSProp or Adam, with optional L2. Six 2D datasets, seven engineered input features, seven guided preset experiments, export and import of experiments as JSON. Two 3D views: the network, and the decision surface ŷ(x₁, x₂) with the 0.5 decision plane. |
| **Mathematical Universe** | *Gradient descent and optimizers:* six optimizers race on seven analytic surfaces (bowl, ill-conditioned ravine, Rosenbrock, Himmelblau, Rastrigin, saddle, Beale) and are classified as converged, oscillating or diverged from their actual iterates. *Your network's loss landscape:* a filter-normalized random 2D slice through the Neural Core network's loss (Li et al., 2018) with the training trajectory projected onto it. *Loss functions:* cross-entropy vs squared error for logistic regression. *Activation functions:* one neuron's output surface with live w₁, w₂ and b. |
| **Heatmap Laboratory** | The live network's weight matrices, gradients, optimizer updates, activation matrix (data points × neurons), gradient×input attributions, per-layer gradient magnitudes, feature importance and transformer token-to-token attention. Clicking a cell opens it in the Microscope and in the 3D network. |
| **Transformer Lab** | A GPT-style decoder (pre-LayerNorm, 2 layers, 4 heads, d_model 32, GELU FFN, causal mask) running in the browser. Every intermediate tensor is shown as a 3D slab and as a heatmap; attention is shown as arcs; next-token probabilities and greedy continuation are included. |
| **Vision Lab** | A CNN (conv 3×3 ×6 → ReLU → max-pool → dense → softmax) trained in the browser with hand-written back-propagation on procedurally generated shapes. You draw on a 16×16 pad; feature maps, kernels, class probabilities and Grad-CAM update with every stroke. |
| **Diffusion Lab** | DDPM (stochastic) and DDIM (deterministic) reverse diffusion on 2D data, with linear or cosine noise schedules. Because the data is a Gaussian mixture, the denoiser is the exact score of the noised distribution. Time is the vertical axis; the true density qₜ(x) is drawn at the current step. |
| **Reinforcement Learning Lab** | Tabular Q-learning with ε-greedy exploration in an 8×8 maze with pits and a goal. You can compare the learned values with the optimal V* from value iteration, follow the greedy policy and inspect each state's Q-values. |
| **Embedding Lab** | Word vectors learned from co-occurrence (PPMI + truncated SVD) on the built-in corpus, projected with exact t-SNE or PCA. Includes nearest neighbours, a cosine-similarity matrix and vector arithmetic (*king − man + woman ≈ queen*). |

<table>
<tr><td><img src="docs/screenshots/transformer.jpg" alt="Transformer Lab"></td><td><img src="docs/screenshots/optimizer-race.jpg" alt="Optimizer race"></td></tr>
<tr><td><img src="docs/screenshots/diffusion.jpg" alt="Diffusion Lab"></td><td><img src="docs/screenshots/embeddings.jpg" alt="Embedding Lab"></td></tr>
<tr><td><img src="docs/screenshots/vision.jpg" alt="Vision Lab"></td><td><img src="docs/screenshots/reinforcement-learning.jpg" alt="RL Lab"></td></tr>
</table>

## What is real, and where the limits are

All visualizations are computed, but the models are deliberately small so that every value can be inspected and the app stays responsive:

- **Transformer:** the embedding, attention and FFN weights are randomly initialized and frozen; only the output (unembedding) layer is trained, in the browser, on a 400-sentence synthetic corpus. Next-token predictions therefore reflect the corpus (for example, *"a rabbit lives in the"* gives forest, house, garden), while the attention patterns are those of an untrained model. The UI states this.
- **Diffusion:** the denoiser is the closed-form optimal one for a Gaussian-mixture dataset rather than a trained neural network. This makes the reverse process exact and lets the lab show the score field a diffusion network learns to approximate.
- **Embeddings:** count-based vectors from a small corpus. Analogies work along the relationships the corpus encodes (gender, royalty and age for people).
- **CNN:** classifies four procedurally generated shapes (circle, square, triangle, cross), and reaches about 99% test accuracy after 12 epochs.

## Getting started

Requirements: Node.js 20 or later.

```bash
npm install
npm run dev        # http://localhost:5173
```

| Command | Purpose |
|---|---|
| `npm run dev` | Development server with hot reload |
| `npm run build` | Type-check and build static files into `dist/` |
| `npm run preview` | Serve the production build |
| `npm test` | Run the math-engine test suite (Vitest) |
| `npm run coverage` | Tests with a coverage report for `src/engine` |
| `npm run lint` | ESLint |
| `npm run typecheck` | TypeScript in strict mode |

The production build is a static site with relative asset paths, so `dist/` can be hosted on any static host (GitHub Pages, Netlify, Vercel, S3 or nginx). It has no backend and makes no network calls apart from loading web fonts.

## Testing

The math engine under `src/engine` has a test suite that checks correctness against first principles, not just snapshots:

- Analytic gradients are compared with finite differences for every activation, the MLP (both losses), the CNN, every optimization surface and the diffusion score.
- The MLP learns XOR, L2 regularization shrinks the weights, and ablation blocks gradient flow.
- Every optimizer minimizes a convex bowl, momentum beats SGD on an ill-conditioned ravine, and SGD diverges for η > 1 on x².
- The landscape slice is centred on the true current loss, and projections onto the slice plane round-trip.
- Transformer attention is causal and row-stochastic; changing a later token never changes earlier logits.
- The CNN learns the shapes dataset to above 80% test accuracy.
- DDPM and DDIM turn noise into samples near the data, and the forward process destroys structure.
- Q-learning finds the goal and agrees with value iteration.
- Embeddings cluster by meaning, solve *king − man + woman ≈ queen*, and t-SNE keeps semantic neighbours together.

CI (`.github/workflows/ci.yml`) runs lint, type-check, tests and the production build on every push and pull request.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details. In short:

```
src/
  engine/   Pure TypeScript math: MLP + backprop, optimizers, datasets, loss landscapes,
            linear algebra (Jacobi eigensolver, PCA), transformer, CNN, diffusion, RL,
            embeddings, t-SNE. No DOM or React; fully unit-tested.
  labs/     One folder per laboratory (own Zustand store, 3D scene, panels).
            labs/registry.ts is the single list of labs; each is lazy-loaded.
  ui/       Shared kit: 3D Scene stage, HeightField, Heatmap, LineChart, FunctionPlot,
            KaTeX formulas, controls and the AI Microscope.
  state/    Cross-lab state (the Microscope).
```

Adding a laboratory means adding a folder under `src/labs/` and one entry in `registry.ts`.

## Technology

React 19, TypeScript (strict), Three.js via React Three Fiber and drei, postprocessing (bloom), Zustand, KaTeX, Vite and Vitest.

The spec suggested TensorFlow.js, PyTorch and a FastAPI backend. NeuralVerse instead implements its models directly in TypeScript. This keeps every intermediate value accessible to the Microscope, makes the app a zero-backend static site, and allows each algorithm to be verified with gradient checks. A Python service for larger models can be added later as a new lab without changing the rest of the app.

## Roadmap

Phases 1 to 3 of the original plan are implemented, along with most of phases 4 and 5. Natural next steps:

- An **AI Agents lab** (planning graphs, tool calls and memory) driven by a real agent trace.
- **Sparse autoencoders and circuit discovery** on the transformer's residual stream.
- **Training the full transformer** (back-propagation through attention), so that attention heads become interpretable.
- **UMAP** next to t-SNE and PCA, and loading user datasets (CSV and images).
- **Guided tutorials** that chain the preset experiments into a course.
- **WebGPU** kernels for larger models.
