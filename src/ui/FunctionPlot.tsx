import { useMemo } from 'react';

/** Plots f (solid) and f′ (dashed) on [−range, range] with an optional marker at x. */
export function FunctionPlot({ f, df, marker, range = 4, height = 120 }: { f: (x: number) => number; df?: (x: number) => number; marker?: number; range?: number; height?: number }) {
  const W = 280;
  const H = height;
  const { pf, pd, lo, hi } = useMemo(() => {
    const xs = Array.from({ length: 161 }, (_, i) => -range + (2 * range * i) / 160);
    const ys = xs.map(f);
    const ds = df ? xs.map(df) : [];
    let lo = Math.min(...ys, ...ds, -1);
    let hi = Math.max(...ys, ...ds, 1);
    lo = Math.max(lo, -range);
    hi = Math.min(hi, range);
    const sx = (x: number) => ((x + range) / (2 * range)) * W;
    const sy = (y: number) => H - ((Math.max(lo, Math.min(hi, y)) - lo) / (hi - lo)) * H;
    const path = (v: number[]) => v.map((y, i) => `${i ? 'L' : 'M'}${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`).join('');
    return { pf: path(ys), pd: df ? path(ds) : '', lo, hi };
  }, [f, df, range, H]);
  const sx = (x: number) => ((x + range) / (2 * range)) * W;
  const sy = (y: number) => H - ((Math.max(lo, Math.min(hi, y)) - lo) / (hi - lo)) * H;
  const mx = marker !== undefined ? Math.max(-range, Math.min(range, marker)) : undefined;
  return (
    <svg className="fnplot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="function plot">
      <line x1={0} x2={W} y1={sy(0)} y2={sy(0)} className="axis" />
      <line x1={sx(0)} x2={sx(0)} y1={0} y2={H} className="axis" />
      {pd && <path d={pd} className="fn-d" />}
      <path d={pf} className="fn-f" />
      {mx !== undefined && (
        <g>
          <line x1={sx(mx)} x2={sx(mx)} y1={0} y2={H} className="fn-marker" />
          <circle cx={sx(mx)} cy={sy(f(mx))} r={4} className="fn-dot" />
        </g>
      )}
      <text x={6} y={12} className="fn-legend">
        <tspan className="f">— f(z)</tspan> {df && <tspan className="d">  - - f′(z)</tspan>}
      </text>
    </svg>
  );
}
