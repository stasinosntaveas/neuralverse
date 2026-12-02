import { useEffect, useMemo, useRef, useState } from 'react';
import { css, diverging, fmt, sequential } from './colors';

export interface HeatmapProps {
  data: ArrayLike<number>;
  rows: number;
  cols: number;
  /** 'diverging' for signed values (weights, gradients), 'sequential' for magnitudes/probabilities. */
  mode?: 'diverging' | 'sequential';
  /** Fixed colour range; otherwise scaled to max |value|. */
  range?: number;
  rowLabels?: string[];
  colLabels?: string[];
  maxSize?: number;
  cell?: number;
  onCellClick?: (r: number, c: number, v: number) => void;
  selected?: [number, number] | null;
  caption?: string;
}

/** Canvas heatmap with hover read-out and click-to-inspect. Masked cells (−∞/NaN) render as hatched. */
export function Heatmap({ data, rows, cols, mode = 'diverging', range, rowLabels, colLabels, maxSize = 360, cell, onCellClick, selected, caption }: HeatmapProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const size = cell ?? Math.max(3, Math.min(28, Math.floor(maxSize / Math.max(rows, cols))));
  const scale = useMemo(() => {
    if (range) return range;
    let m = 0;
    for (let k = 0; k < data.length; k++) if (Number.isFinite(data[k])) m = Math.max(m, Math.abs(data[k]));
    return m || 1;
  }, [data, range]);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = cols * size * dpr;
    cv.height = rows * size * dpr;
    const ctx = cv.getContext('2d')!;
    ctx.scale(dpr, dpr);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = data[r * cols + c];
        if (!Number.isFinite(v)) {
          ctx.fillStyle = '#0a0b16';
          ctx.fillRect(c * size, r * size, size, size);
          ctx.strokeStyle = 'rgba(138,148,184,0.18)';
          ctx.beginPath();
          ctx.moveTo(c * size, (r + 1) * size);
          ctx.lineTo((c + 1) * size, r * size);
          ctx.stroke();
          continue;
        }
        ctx.fillStyle = css(mode === 'diverging' ? diverging(v / scale) : sequential(v / scale));
        ctx.fillRect(c * size, r * size, size - (size > 6 ? 1 : 0), size - (size > 6 ? 1 : 0));
      }
    }
    const mark = (rc: [number, number] | null | undefined, color: string) => {
      if (!rc) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(rc[1] * size + 1, rc[0] * size + 1, size - 2, size - 2);
    };
    mark(selected, '#ffffff');
    mark(hover, 'rgba(255,255,255,0.6)');
  }, [data, rows, cols, size, mode, scale, hover, selected]);

  const cellAt = (e: React.MouseEvent): [number, number] | null => {
    const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
    const c = Math.floor(((e.clientX - rect.left) / rect.width) * cols);
    const r = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
    return r >= 0 && r < rows && c >= 0 && c < cols ? [r, c] : null;
  };

  const hv = hover ? data[hover[0] * cols + hover[1]] : null;
  const showCol = colLabels && size >= 10;
  const showRow = rowLabels && size >= 10;
  return (
    <figure className="heatmap">
      <div className="heatmap-grid" style={{ gridTemplateColumns: showRow ? 'auto auto' : 'auto' }}>
        {showRow && showCol && <span />}
        {showCol && (
          <div className="hm-cols" style={{ width: cols * size }}>
            {colLabels!.map((l, i) => (
              <span key={i} style={{ width: size }} title={l}>
                {l}
              </span>
            ))}
          </div>
        )}
        {showRow && (
          <div className="hm-rows">
            {rowLabels!.map((l, i) => (
              <span key={i} style={{ height: size }} title={l}>
                {l}
              </span>
            ))}
          </div>
        )}
        <canvas
          ref={ref}
          style={{ width: cols * size, height: rows * size, cursor: onCellClick ? 'pointer' : 'crosshair' }}
          onMouseMove={(e) => setHover(cellAt(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const rc = cellAt(e);
            if (rc && onCellClick) onCellClick(rc[0], rc[1], data[rc[0] * cols + rc[1]]);
          }}
        />
      </div>
      <figcaption>
        {hover && hv !== null ? (
          <span className="hm-readout">
            [{rowLabels?.[hover[0]] ?? hover[0]}, {colLabels?.[hover[1]] ?? hover[1]}] = <b>{Number.isFinite(hv) ? fmt(hv) : 'masked'}</b>
          </span>
        ) : (
          <span className="muted">{caption ?? `${rows}×${cols} · hover for values${onCellClick ? ', click to inspect' : ''}`}</span>
        )}
        <span className="hm-scale">
          {mode === 'diverging' ? `±${scale.toPrecision(3)}` : `0 – ${scale.toPrecision(3)}`}
        </span>
      </figcaption>
    </figure>
  );
}
