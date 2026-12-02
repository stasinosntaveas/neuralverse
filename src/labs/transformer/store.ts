import { create } from 'zustand';
import { getCorpus, getModel } from './model';

export type StepId = 'tokens' | 'embed' | 'pos' | 'qkv' | 'attn' | 'heads' | 'ffn' | 'resid' | 'logits';

export const STEPS: { id: StepId; n: number; title: string; tex: string; text: string }[] = [
  { id: 'tokens', n: 1, title: 'Tokenization', tex: '\\text{text}\\to(t_1,\\dots,t_T)', text: 'The sentence is split into tokens (here: words and punctuation) and each token is mapped to an integer id in a fixed vocabulary. Unknown words become <unk>.' },
  { id: 'embed', n: 2, title: 'Embeddings', tex: 'e_t = E[\\,\\mathrm{id}(t)\\,]\\in\\mathbb{R}^{d}', text: 'Each id selects one row of the embedding matrix E. From here on, a token is a d-dimensional vector — each slab in the 3-D view is one such vector per token.' },
  { id: 'pos', n: 3, title: 'Positional encoding', tex: 'PE_{p,2i}=\\sin\\!\\big(p/10000^{2i/d}\\big),\\;PE_{p,2i+1}=\\cos(\\cdot)', text: 'Attention itself is order-blind, so a unique sinusoidal pattern for each position is added to the embedding: x₀ = e + PE.' },
  { id: 'qkv', n: 4, title: 'Query, Key, Value', tex: 'Q=XW_Q,\\;K=XW_K,\\;V=XW_V', text: 'After layer normalisation, three learned projections turn every token into a query (what it is looking for), a key (what it offers) and a value (what it passes on).' },
  { id: 'attn', n: 5, title: 'Self-attention', tex: '\\mathrm{Attn}=\\mathrm{softmax}\\!\\Big(\\tfrac{QK^{\\top}}{\\sqrt{d_k}}+M\\Big)V', text: 'Each query is compared with every earlier key; the softmax of these scores decides how much of each value flows into the token. The causal mask M hides future tokens. Arcs in 3-D show the weights.' },
  { id: 'heads', n: 6, title: 'Multi-head attention', tex: '\\mathrm{MHA}=[\\mathrm{head}_1;\\dots;\\mathrm{head}_h]\\,W_O', text: 'Several heads attend in parallel with their own Q/K/V projections, so different heads can pick up different relationships. Their outputs are concatenated and mixed by W_O.' },
  { id: 'ffn', n: 7, title: 'Feed-forward network', tex: '\\mathrm{FFN}(x)=\\mathrm{GELU}(xW_1+b_1)W_2+b_2', text: 'A two-layer MLP applied to each token independently, expanding to a wider hidden layer. This is where most of a transformer’s parameters live.' },
  { id: 'resid', n: 8, title: 'Residual & LayerNorm', tex: 'x\\leftarrow x+\\mathrm{MHA}(\\mathrm{LN}(x)),\\;x\\leftarrow x+\\mathrm{FFN}(\\mathrm{LN}(x))', text: 'Each sub-layer adds its output back onto a residual stream rather than replacing it, and LayerNorm rescales each token vector to zero mean and unit variance before it is read.' },
  { id: 'logits', n: 9, title: 'Logits & softmax', tex: 'p(t_{T+1}\\mid t_{\\le T})=\\mathrm{softmax}(\\mathrm{LN}(x_T)\\,W_U+b_U)', text: 'The final vector of each position is projected onto the vocabulary to give one score (logit) per word; softmax turns them into a probability distribution over the next token.' },
];

interface TransformerState {
  sentence: string;
  step: StepId;
  layer: number;
  head: number;
  query: number | null;
  epochs: number;
  losses: number[];
  training: boolean;
  version: number;
  setSentence: (s: string) => void;
  setStep: (s: StepId) => void;
  setLayer: (l: number) => void;
  setHead: (h: number) => void;
  setQuery: (q: number | null) => void;
  train: (epochs: number) => void;
}

export const TARGET_EPOCHS = 120;

export const useTransformer = create<TransformerState>((set, get) => ({
  sentence: 'The cat sat on the mat because it was tired.',
  step: 'attn',
  layer: 0,
  head: 0,
  query: null,
  epochs: 0,
  losses: [],
  training: false,
  version: 0,
  setSentence: (sentence) => set({ sentence, query: null }),
  setStep: (step) => set({ step }),
  setLayer: (layer) => set({ layer }),
  setHead: (head) => set({ head }),
  setQuery: (query) => set({ query }),
  train: (epochs) => {
    if (get().training) return;
    set({ training: true });
    const model = getModel();
    const corpus = getCorpus();
    let left = epochs;
    const chunk = () => {
      const n = Math.min(4, left);
      model.trainReadout(corpus, n, 0.05);
      left -= n;
      set((s) => ({ epochs: s.epochs + n, losses: [...model.lossHistory], version: s.version + 1 }));
      if (left > 0) setTimeout(chunk, 0);
      else set({ training: false });
    };
    setTimeout(chunk, 0);
  },
}));
