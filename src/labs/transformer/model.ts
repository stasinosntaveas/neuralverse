import { makeCorpus, tokenize } from '../../engine/corpus';
import { TinyTransformer } from '../../engine/transformer';

/** The shared in-browser transformer and its training corpus (created lazily, once). */
let model: TinyTransformer | null = null;
let corpus: string[] | null = null;

export function getCorpus(): string[] {
  if (!corpus) corpus = makeCorpus(400);
  return corpus;
}

export function getModel(): TinyTransformer {
  if (!model) {
    const c = getCorpus();
    model = new TinyTransformer(Array.from(new Set(c.flatMap(tokenize))));
  }
  return model;
}
