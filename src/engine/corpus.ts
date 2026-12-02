import { Rng } from './rng';

/** Word categories used to generate the training corpus. Words in a category appear in the same contexts. */
export const LEXICON = {
  animal: ['cat', 'dog', 'bird', 'horse', 'mouse', 'rabbit'],
  person: ['man', 'woman', 'king', 'queen', 'boy', 'girl'],
  food: ['bread', 'apple', 'cheese', 'soup', 'rice', 'cake'],
  place: ['park', 'house', 'garden', 'kitchen', 'castle', 'forest'],
  feeling: ['tired', 'happy', 'hungry', 'sleepy', 'cold', 'sad'],
  animalVerb: ['sat', 'slept', 'ran', 'played', 'jumped'],
  object: ['mat', 'chair', 'bed', 'floor', 'table'],
} as const;

export type Category = keyof typeof LEXICON;

export function categoryOf(word: string): Category | null {
  for (const [cat, words] of Object.entries(LEXICON)) if ((words as readonly string[]).includes(word)) return cat as Category;
  return null;
}

const TEMPLATES: ((r: Rng) => string)[] = [
  (r) => `the ${pick(r, 'animal')} ${pick(r, 'animalVerb')} on the ${pick(r, 'object')} .`,
  (r) => `the ${pick(r, 'animal')} ${pick(r, 'animalVerb')} in the ${pick(r, 'place')} .`,
  (r) => `the ${pick(r, 'person')} ate the ${pick(r, 'food')} in the ${pick(r, 'place')} .`,
  (r) => `the ${pick(r, 'person')} cooked ${pick(r, 'food')} in the kitchen .`,
  (r) => `the ${pick(r, 'person')} walked to the ${pick(r, 'place')} .`,
  (r) => `the ${pick(r, 'animal')} was ${pick(r, 'feeling')} .`,
  (r) => `the ${pick(r, 'person')} was ${pick(r, 'feeling')} .`,
  (r) => `the ${pick(r, 'animal')} ${pick(r, 'animalVerb')} on the ${pick(r, 'object')} because it was ${pick(r, 'feeling')} .`,
  (r) => `the ${pick(r, 'person')} gave the ${pick(r, 'animal')} some ${pick(r, 'food')} .`,
  (r) => `a ${pick(r, 'animal')} lives in the ${pick(r, 'place')} .`,
  (r) => `the ${pick(r, 'person')} saw a ${pick(r, 'animal')} in the ${pick(r, 'place')} .`,
  (r) => `the ${pick(r, 'person')} likes ${pick(r, 'food')} and ${pick(r, 'food')} .`,
  // Gender, royalty and age give the person words a structured geometry, so vector arithmetic has something to find.
  (r) => `the ${pickFrom(r, MALE)} said he was ${pick(r, 'feeling')} .`,
  (r) => `the ${pickFrom(r, FEMALE)} said she was ${pick(r, 'feeling')} .`,
  (r) => {
    const p = pickFrom(r, [...MALE, ...FEMALE]);
    return `the ${p} smiled at ${MALE.includes(p) ? 'his' : 'her'} friend .`;
  },
  (r) => `the ${pickFrom(r, ['king', 'queen'])} ruled the kingdom from the castle .`,
  (r) => `the ${pickFrom(r, ['king', 'queen'])} wore a golden crown .`,
  (r) => `the ${pickFrom(r, ['boy', 'girl'])} played with a ball at school .`,
  (r) => `the ${pickFrom(r, ['man', 'woman'])} went to work in the city .`,
];

const MALE = ['man', 'king', 'boy'];
const FEMALE = ['woman', 'queen', 'girl'];

function pickFrom(r: Rng, words: string[]): string {
  return words[r.int(words.length)];
}

function pick(r: Rng, cat: Category): string {
  const words = LEXICON[cat];
  return words[r.int(words.length)];
}

/** Generates a deterministic synthetic English corpus with clear distributional structure. */
export function makeCorpus(sentences = 400, seed = 2024): string[] {
  const r = new Rng(seed);
  const out = ['the cat sat on the mat because it was tired .', 'the king and the queen lived in the castle .'];
  while (out.length < sentences) out.push(TEMPLATES[r.int(TEMPLATES.length)](r));
  return out;
}

/** Lower-cases and splits text into word and punctuation tokens. */
export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/([.,!?;:])/g, ' $1 ')
    .split(/\s+/)
    .filter(Boolean);
}
