import { Rng } from './rng';

export type Cell = 'empty' | 'wall' | 'pit' | 'goal' | 'start';
export const ACTIONS = [
  [0, -1], // up
  [1, 0], // right
  [0, 1], // down
  [-1, 0], // left
] as const;
export const ACTION_NAMES = ['↑', '→', '↓', '←'];

export interface GridWorld {
  w: number;
  h: number;
  cells: Cell[];
  start: number;
}

/** Default 8×8 maze with a goal (+10), pits (−10) and a −0.1 step cost. */
export function defaultWorld(): GridWorld {
  const layout = [
    'S...#...',
    '.##.#.#.',
    '.#..X.#.',
    '.#.##.#.',
    '...#..#.',
    '.X.#.##.',
    '.#...X..',
    '.#.###.G',
  ];
  const cells: Cell[] = [];
  let start = 0;
  layout.forEach((row, y) =>
    [...row].forEach((ch, x) => {
      if (ch === 'S') start = y * 8 + x;
      cells.push(ch === '#' ? 'wall' : ch === 'X' ? 'pit' : ch === 'G' ? 'goal' : ch === 'S' ? 'start' : 'empty');
    }),
  );
  return { w: 8, h: 8, cells, start };
}

export const REWARDS = { goal: 10, pit: -10, step: -0.1, bump: -0.5 };

export interface StepResult {
  next: number;
  reward: number;
  done: boolean;
}

export function envStep(world: GridWorld, s: number, a: number): StepResult {
  const x = s % world.w;
  const y = Math.floor(s / world.w);
  const nx = x + ACTIONS[a][0];
  const ny = y + ACTIONS[a][1];
  if (nx < 0 || ny < 0 || nx >= world.w || ny >= world.h || world.cells[ny * world.w + nx] === 'wall') {
    return { next: s, reward: REWARDS.bump, done: false };
  }
  const n = ny * world.w + nx;
  const c = world.cells[n];
  if (c === 'goal') return { next: n, reward: REWARDS.goal, done: true };
  if (c === 'pit') return { next: n, reward: REWARDS.pit, done: true };
  return { next: n, reward: REWARDS.step, done: false };
}

export interface QConfig {
  alpha: number;
  gamma: number;
  epsilon: number;
  maxSteps: number;
}

/** Tabular Q-learning (Watkins, 1989) with ε-greedy exploration. */
export class QLearner {
  world: GridWorld;
  Q: Float64Array;
  cfg: QConfig;
  rng: Rng;
  episode = 0;
  state: number;
  steps = 0;
  episodeReturn = 0;
  returns: number[] = [];
  visits: Uint32Array;
  lastTd = 0;

  constructor(world: GridWorld, cfg: QConfig, seed = 3) {
    this.world = world;
    this.cfg = cfg;
    this.rng = new Rng(seed);
    this.Q = new Float64Array(world.cells.length * 4);
    this.visits = new Uint32Array(world.cells.length);
    this.state = world.start;
  }

  greedy(s: number): number {
    let best = 0;
    for (let a = 1; a < 4; a++) if (this.Q[s * 4 + a] > this.Q[s * 4 + best]) best = a;
    return best;
  }

  maxQ(s: number): number {
    return Math.max(this.Q[s * 4], this.Q[s * 4 + 1], this.Q[s * 4 + 2], this.Q[s * 4 + 3]);
  }

  /** One environment interaction and one Q update. Returns the transition taken. */
  tick(): { s: number; a: number; r: number; next: number; done: boolean; explored: boolean } {
    const s = this.state;
    const explored = this.rng.next() < this.cfg.epsilon;
    const a = explored ? this.rng.int(4) : this.greedy(s);
    const { next, reward, done } = envStep(this.world, s, a);
    const target = reward + (done ? 0 : this.cfg.gamma * this.maxQ(next));
    this.lastTd = target - this.Q[s * 4 + a];
    this.Q[s * 4 + a] += this.cfg.alpha * this.lastTd;
    this.visits[next]++;
    this.steps++;
    this.episodeReturn += reward;
    this.state = next;
    if (done || this.steps >= this.cfg.maxSteps) {
      this.returns.push(this.episodeReturn);
      if (this.returns.length > 500) this.returns.shift();
      this.episode++;
      this.steps = 0;
      this.episodeReturn = 0;
      this.state = this.world.start;
    }
    return { s, a, r: reward, next, done, explored };
  }

  /** Follows the greedy policy from the start; returns the visited states. */
  greedyPath(limit = 64): number[] {
    const path = [this.world.start];
    let s = this.world.start;
    for (let i = 0; i < limit; i++) {
      const { next, done } = envStep(this.world, s, this.greedy(s));
      path.push(next);
      if (done || next === s) break;
      s = next;
    }
    return path;
  }
}

/** Value iteration — the exact optimal value function, for comparison with what Q-learning has found. */
export function valueIteration(world: GridWorld, gamma: number, iters = 200): Float64Array {
  const V = new Float64Array(world.cells.length);
  for (let it = 0; it < iters; it++) {
    for (let s = 0; s < V.length; s++) {
      const c = world.cells[s];
      if (c === 'wall' || c === 'goal' || c === 'pit') continue;
      let best = -Infinity;
      for (let a = 0; a < 4; a++) {
        const { next, reward, done } = envStep(world, s, a);
        best = Math.max(best, reward + (done ? 0 : gamma * V[next]));
      }
      V[s] = best;
    }
  }
  return V;
}
