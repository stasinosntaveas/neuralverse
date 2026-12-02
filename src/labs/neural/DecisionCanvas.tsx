import { useEffect, useRef } from 'react';
import { decisionGrid } from '../../engine/trainer';
import { css, probability } from '../../ui/colors';
import { useNeural } from './store';

const N = 50;

/** 2-D decision map: background = ŷ over the input plane, dots = data, crosshair = probe. Click to move the probe. */
export function DecisionCanvas({ size = 190 }: { size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const version = useNeural((s) => s.version);
  const trainer = useNeural((s) => s.trainer);
  const probe = useNeural((s) => s.probe);
  const setProbe = useNeural((s) => s.setProbe);
  const lastDraw = useRef(0);

  useEffect(() => {
    const draw = () => {
      const cv = ref.current;
      if (!cv) return;
      lastDraw.current = performance.now();
      const dpr = window.devicePixelRatio || 1;
      cv.width = size * dpr;
      cv.height = size * dpr;
      const ctx = cv.getContext('2d')!;
      ctx.scale(dpr, dpr);
      const grid = decisionGrid(trainer.net, trainer.opts.features, N);
      const cell = size / N;
      for (let r = 0; r < N; r++)
        for (let c = 0; c < N; c++) {
          ctx.fillStyle = css(probability(grid[r * N + c]), 0.85);
          ctx.fillRect(c * cell, r * cell, cell + 0.5, cell + 0.5);
        }
      const toPx = (v: number) => ((v + 1) / 2) * size;
      const dot = (p: { x: number; y: number; label: number }, test: boolean) => {
        ctx.beginPath();
        ctx.arc(toPx(p.x), toPx(-p.y), 2.6, 0, Math.PI * 2);
        ctx.fillStyle = p.label ? '#7ff3ff' : '#ff8ad8';
        ctx.strokeStyle = test ? '#ffffff' : '#05060f';
        ctx.lineWidth = test ? 1.2 : 0.8;
        ctx.fill();
        ctx.stroke();
      };
      trainer.train.forEach((p) => dot(p, false));
      trainer.test.forEach((p) => dot(p, true));
      const px = toPx(probe.x);
      const py = toPx(-probe.y);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px - 9, py);
      ctx.lineTo(px + 9, py);
      ctx.moveTo(px, py - 9);
      ctx.lineTo(px, py + 9);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.stroke();
    };
    const since = performance.now() - lastDraw.current;
    if (since > 60) {
      draw();
      return;
    }
    const id = window.setTimeout(draw, 60 - since);
    return () => window.clearTimeout(id);
  }, [version, trainer, probe, size]);

  const onPointer = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.type === 'pointermove' && e.buttons !== 1) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 2 - 1;
    const y = -(((e.clientY - r.top) / r.height) * 2 - 1);
    setProbe({ x: Math.max(-1, Math.min(1, x)), y: Math.max(-1, Math.min(1, y)) });
  };

  return (
    <canvas
      ref={ref}
      className="decision-canvas"
      style={{ width: size, height: size }}
      onPointerDown={onPointer}
      onPointerMove={onPointer}
      title="Drag to move the probe input that flows through the 3-D network"
    />
  );
}
