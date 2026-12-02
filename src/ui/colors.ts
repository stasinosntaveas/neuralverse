/** The NeuralVerse palette and the colour maps used by every visualisation. */
export const PALETTE = {
  bg: '#04050d',
  cyan: '#22e4ff',
  violet: '#8b5cff',
  magenta: '#ff3dbb',
  amber: '#ffb547',
  green: '#3dffa8',
  text: '#dfe7ff',
  muted: '#8a94b8',
};

type RGB = [number, number, number];

const hex = (h: string): RGB => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];

const NEG = hex('#ff3dbb');
const ZERO = hex('#0b0d1f');
const POS = hex('#22e4ff');
const SEQ = ['#070818', '#21165e', '#5a23c8', '#b02fe0', '#ff3dbb', '#ffb547', '#fff3cf'].map(hex);

const lerp = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** Diverging map for signed values: magenta (negative) ← near-black (0) → cyan (positive). v in [-1, 1]. */
export function diverging(v: number): RGB {
  const t = Math.max(-1, Math.min(1, v));
  const m = Math.sqrt(Math.abs(t));
  return t < 0 ? lerp(ZERO, NEG, m) : lerp(ZERO, POS, m);
}

/** Sequential map for magnitudes. v in [0, 1]. */
export function sequential(v: number): RGB {
  const t = Math.max(0, Math.min(1, v)) * (SEQ.length - 1);
  const i = Math.min(SEQ.length - 2, Math.floor(t));
  return lerp(SEQ[i], SEQ[i + 1], t - i);
}

/** Two-class map for probabilities: magenta (class 0) ↔ cyan (class 1), dark at 0.5. */
export function probability(p: number): RGB {
  return diverging((p - 0.5) * 2);
}

export const css = (c: RGB, a = 1): string => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

export function signColor(v: number): string {
  return v >= 0 ? PALETTE.cyan : PALETTE.magenta;
}

export function fmt(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return v > 0 ? '+∞' : v < 0 ? '−∞' : 'NaN';
  const s = Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : v.toFixed(digits);
  return v >= 0 ? `+${s}` : s.replace('-', '−');
}
