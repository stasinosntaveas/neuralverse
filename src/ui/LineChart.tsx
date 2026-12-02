import { useMemo } from 'react';

export interface Series {
  name: string;
  color: string;
  values: number[];
  dashed?: boolean;
}

/** Minimal responsive SVG line chart. */
export function LineChart({ series, height = 120, log = false, yLabel, xLabel, markers }: { series: Series[]; height?: number; log?: boolean; yLabel?: string; xLabel?: string; markers?: { x: number; color: string }[] }) {
  const W = 520;
  const H = height;
  const pad = { l: 34, r: 8, t: 8, b: 18 };
  const { paths, yMin, yMax, n } = useMemo(() => {
    const tf = (v: number) => (log ? Math.log10(Math.max(1e-6, v)) : v);
    let lo = Infinity;
    let hi = -Infinity;
    let n = 0;
    for (const s of series) {
      n = Math.max(n, s.values.length);
      for (const v of s.values) {
        if (!Number.isFinite(v)) continue;
        lo = Math.min(lo, tf(v));
        hi = Math.max(hi, tf(v));
      }
    }
    if (!Number.isFinite(lo)) {
      lo = 0;
      hi = 1;
    }
    if (hi - lo < 1e-9) {
      hi += 0.5;
      lo -= 0.5;
    }
    const x = (i: number) => pad.l + ((W - pad.l - pad.r) * i) / Math.max(1, n - 1);
    const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - (tf(v) - lo) / (hi - lo));
    const paths = series.map((s) => {
      let d = '';
      s.values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        d += `${d ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      });
      return { d, s };
    });
    return { paths, yMin: lo, yMax: hi, n };
  }, [series, log, H, pad.b, pad.l, pad.r, pad.t]);
  const lab = (v: number) => {
    const r = log ? Math.pow(10, v) : v;
    return Math.abs(r) >= 100 || (Math.abs(r) < 0.01 && r !== 0) ? r.toExponential(0) : r.toFixed(2);
  };
  return (
    <svg className="linechart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={yLabel ?? 'chart'}>
      {[0, 0.5, 1].map((f) => {
        const yy = pad.t + (H - pad.t - pad.b) * f;
        return (
          <g key={f}>
            <line x1={pad.l} x2={W - pad.r} y1={yy} y2={yy} className="grid" />
            <text x={pad.l - 4} y={yy + 3} textAnchor="end">
              {lab(yMax - (yMax - yMin) * f)}
            </text>
          </g>
        );
      })}
      {markers?.map((m, i) => {
        const xx = pad.l + ((W - pad.l - pad.r) * m.x) / Math.max(1, n - 1);
        return <line key={i} x1={xx} x2={xx} y1={pad.t} y2={H - pad.b} stroke={m.color} strokeDasharray="2 3" />;
      })}
      {paths.map(({ d, s }) => (
        <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={1.6} strokeDasharray={s.dashed ? '4 3' : undefined} vectorEffect="non-scaling-stroke" />
      ))}
      {xLabel && (
        <text x={W - pad.r} y={H - 4} textAnchor="end">
          {xLabel}
        </text>
      )}
      <g className="legend">
        {series.map((s, i) => (
          <text key={s.name} x={pad.l + 6 + i * 70} y={pad.t + 10} fill={s.color}>
            ● {s.name}
          </text>
        ))}
      </g>
    </svg>
  );
}
