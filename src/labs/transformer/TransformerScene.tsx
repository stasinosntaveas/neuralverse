import { Html, Line } from '@react-three/drei';
import type { ThreeEvent } from '@react-three/fiber';
import { useLayoutEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { Mat } from '../../engine/linalg';
import { topK, type TransformerTrace } from '../../engine/transformer';
import { useMicroscope } from '../../state/microscope';
import { diverging } from '../../ui/colors';
import { Heatmap } from '../../ui/Heatmap';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { getModel } from './model';
import { STEPS, useTransformer, type StepId } from './store';

export interface Slab {
  id: string;
  label: string;
  steps: StepId[];
  mat: Mat;
  tex: string;
}

export function buildSlabs(tr: TransformerTrace): Slab[] {
  const s: Slab[] = [
    { id: 'embed', label: 'Token embeddings  e', steps: ['embed'], mat: tr.embed, tex: 'e_t=E[\\mathrm{id}(t)]' },
    { id: 'pos', label: 'Positional encoding  PE', steps: ['pos'], mat: tr.pos, tex: 'PE_{p,2i}=\\sin(p/10000^{2i/d})' },
    { id: 'x0', label: 'x₀ = e + PE', steps: ['pos'], mat: tr.x0, tex: 'x_0=e+PE' },
  ];
  tr.blocks.forEach((b, i) => {
    const L = `L${i + 1}`;
    s.push({ id: `ln1-${i}`, label: `${L} · LayerNorm → Q K V`, steps: ['qkv', 'resid'], mat: b.ln1, tex: '\\mathrm{LN}(x)=\\gamma\\odot\\frac{x-\\mu}{\\sqrt{\\sigma^2+\\epsilon}}+\\beta' });
    s.push({ id: `attn-${i}`, label: `${L} · Multi-head attention`, steps: ['attn', 'heads'], mat: b.attnOut, tex: '[\\mathrm{head}_1;\\dots;\\mathrm{head}_h]W_O' });
    s.push({ id: `res1-${i}`, label: `${L} · + residual`, steps: ['resid'], mat: b.resid1, tex: 'x\\leftarrow x+\\mathrm{MHA}(\\mathrm{LN}(x))' });
    s.push({ id: `ffn-${i}`, label: `${L} · Feed-forward`, steps: ['ffn'], mat: b.ffnOut, tex: '\\mathrm{GELU}(xW_1+b_1)W_2+b_2' });
    s.push({ id: `res2-${i}`, label: `${L} · + residual`, steps: ['resid'], mat: b.resid2, tex: 'x\\leftarrow x+\\mathrm{FFN}(\\mathrm{LN}(x))' });
  });
  s.push({ id: 'final', label: 'Final LayerNorm → logits', steps: ['logits', 'resid'], mat: tr.final, tex: '\\mathrm{logits}=\\mathrm{LN}(x)W_U+b_U' });
  return s;
}

export const TOKEN_GAP = 1.75;
export const LEVEL = 0.95;
const CELL = 0.17;
const COLS = 8;
export const HEAD_COLORS = ['#22e4ff', '#b59bff', '#ff3dbb', '#ffb547', '#3dffa8', '#ffffff'];

const tmp = new THREE.Object3D();

export function TransformerScene({ tr }: { tr: TransformerTrace }) {
  const step = useTransformer((s) => s.step);
  const layer = useTransformer((s) => s.layer);
  const head = useTransformer((s) => s.head);
  const query = useTransformer((s) => s.query);
  const setQuery = useTransformer((s) => s.setQuery);
  useTransformer((s) => s.version);
  const inspect = useMicroscope((s) => s.inspect);
  const slabs = useMemo(() => buildSlabs(tr), [tr]);
  const T = tr.tokens.length;
  const d = tr.embed.cols;
  const rows = Math.ceil(d / COLS);
  const ref = useRef<THREE.InstancedMesh>(null);
  const count = slabs.length * T * d;
  const x = (t: number) => (t - (T - 1) / 2) * TOKEN_GAP;
  const y = (s: number) => s * LEVEL - (slabs.length * LEVEL) / 2 + 0.6;
  const q = query ?? T - 1;

  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const color = new THREE.Color();
    slabs.forEach((slab, si) => {
      let m = 1e-6;
      for (const v of slab.mat.data) m = Math.max(m, Math.abs(v));
      const focus = slab.steps.includes(step) && (!slab.id.includes('-') || slab.id.endsWith(`-${layer}`) || step === 'resid');
      for (let t = 0; t < T; t++) {
        for (let k = 0; k < d; k++) {
          const v = slab.mat.data[t * d + k] / m;
          const idx = (si * T + t) * d + k;
          const cx = (k % COLS) - (COLS - 1) / 2;
          const cz = Math.floor(k / COLS) - (rows - 1) / 2;
          const h = 0.02 + 0.32 * Math.abs(v);
          tmp.position.set(x(t) + cx * CELL, y(si) + h / 2, cz * CELL);
          tmp.scale.set(CELL * 0.86, h, CELL * 0.86);
          tmp.updateMatrix();
          mesh.setMatrixAt(idx, tmp.matrix);
          const c = diverging(v);
          const k2 = (focus ? 2.2 : 0.55) * (t === q ? 1.25 : 1);
          color.setRGB((c[0] / 255) * k2, (c[1] / 255) * k2, (c[2] / 255) * k2);
          mesh.setColorAt(idx, color);
        }
      }
    });
    mesh.count = count;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slabs, step, layer, q, T, d]);

  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.instanceId === undefined) return;
    const k = e.instanceId % d;
    const t = Math.floor(e.instanceId / d) % T;
    const si = Math.floor(e.instanceId / (d * T));
    const slab = slabs[si];
    const v = slab.mat.data[t * d + k];
    setQuery(t);
    inspect({
      key: 'tensor',
      kind: 'Tensor inspector',
      title: `${slab.label.replace(/\s+/g, ' ')} · “${tr.tokens[t]}”`,
      body: (
        <>
          <MicroSection title="Selected value">
            <MicroValues
              values={[
                { label: 'Token', value: `“${tr.tokens[t]}” (position ${t}, id ${tr.ids[t]})`, tone: 'violet' },
                { label: 'Dimension', value: `${k} of ${d}`, tone: 'violet' },
                { label: 'Value', value: v },
                { label: 'Vector norm ‖x‖', value: Math.hypot(...slab.mat.data.slice(t * d, (t + 1) * d)) },
              ]}
            />
          </MicroSection>
          <MicroSection title="Operation">
            <MicroFormula tex={slab.tex} />
          </MicroSection>
          <MicroSection title={`Full ${d}-d vector (${rows}×${COLS} as in 3-D)`}>
            <Heatmap data={slab.mat.data.slice(t * d, (t + 1) * d)} rows={rows} cols={COLS} cell={26} selected={[Math.floor(k / COLS), k % COLS]} />
          </MicroSection>
        </>
      ),
    });
  };

  // Attention arcs for the chosen layer.
  const arcs = useMemo(() => {
    const out: { pts: THREE.Vector3[]; color: string; w: number; key: string }[] = [];
    const blk = tr.blocks[layer];
    const si = slabs.findIndex((s) => s.id === `attn-${layer}`);
    const base = y(si) - 0.1;
    const heads = step === 'heads' ? blk.heads.map((_, h) => h) : [head];
    heads.forEach((h) => {
      const A = blk.heads[h].attn;
      const queries = query === null && step !== 'heads' ? Array.from({ length: T }, (_, i) => i) : [q];
      for (const i of queries) {
        for (let j = 0; j <= i; j++) {
          const a = A.data[i * T + j];
          if (a < (queries.length > 1 ? 0.12 : 0.03)) continue;
          const p0 = new THREE.Vector3(x(j), base, 0.75 + h * 0.08);
          const p1 = new THREE.Vector3(x(i), base, 0.75 + h * 0.08);
          const lift = 0.3 + 0.28 * Math.abs(i - j);
          const curve = i === j ? null : new THREE.QuadraticBezierCurve3(p0, new THREE.Vector3((p0.x + p1.x) / 2, base + lift * 2, 0.75 + h * 0.08 + 0.4), p1);
          const pts = curve ? curve.getPoints(24) : [p0, p0.clone().add(new THREE.Vector3(0, 0.5, 0.25)), p0.clone().add(new THREE.Vector3(0, 0.001, 0))];
          out.push({ pts, color: HEAD_COLORS[h % HEAD_COLORS.length], w: a, key: `${h}-${i}-${j}` });
        }
      }
    });
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tr, layer, head, step, query, q, slabs, T]);

  const preds = useMemo(() => topK(tr.probs, q, getModel().vocab, 5), [tr, q]);
  const topY = y(slabs.length - 1) + 0.6;

  return (
    <group>
      <instancedMesh key={count} ref={ref} args={[undefined, undefined, count]} onClick={onClick} onPointerOver={() => (document.body.style.cursor = 'pointer')} onPointerOut={() => (document.body.style.cursor = '')}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial toneMapped={false} roughness={0.4} metalness={0.1} />
      </instancedMesh>
      {(step === 'attn' || step === 'heads' || step === 'qkv') &&
        arcs.map((a) => <Line key={a.key} points={a.pts} color={a.color} lineWidth={1 + 5 * a.w} transparent opacity={Math.min(1, 0.25 + a.w * 1.2)} />)}
      {slabs.map((s, si) => {
        const focus = s.steps.includes(step) && (!s.id.includes('-') || s.id.endsWith(`-${layer}`) || step === 'resid');
        return (
          <Html key={s.id} position={[x(0) - 0.95, y(si) + 0.1, 0]} center style={{ pointerEvents: 'none' }} zIndexRange={[10, 0]}>
            <div className={`slab-label ${focus ? 'on' : ''}`}>{s.label}</div>
          </Html>
        );
      })}
      {tr.tokens.map((t, i) => (
        <Html key={i} position={[x(i), y(0) - 0.75, 0]} center zIndexRange={[10, 0]}>
          <button className={`token-label ${i === q ? 'on' : ''}`} onClick={() => setQuery(i)}>
            {t}
            <sub>{tr.ids[i]}</sub>
          </button>
        </Html>
      ))}
      {preds.map((p, k) => (
        <group key={p.token} position={[x(q) + (k - 2) * 0.32, topY, 0]}>
          <mesh position={[0, (p.p * 3) / 2, 0]}>
            <boxGeometry args={[0.22, Math.max(0.01, p.p * 3), 0.22]} />
            <meshBasicMaterial color={k === 0 ? [0.5, 3, 3.3] : [1.4, 1, 3]} toneMapped={false} />
          </mesh>
        </group>
      ))}
      <Html position={[x(q) + 1.9, topY + 0.9, 0]} center style={{ pointerEvents: 'none' }} zIndexRange={[10, 0]}>
        <div className="pred-label">
          <span>next after “{tr.tokens[q]}”</span>
          {preds.map((p) => (
            <div key={p.token}>
              <b>{p.token}</b> {(p.p * 100).toFixed(1)}%
            </div>
          ))}
        </div>
      </Html>
    </group>
  );
}

export function stepInfo(id: StepId) {
  return STEPS.find((s) => s.id === id)!;
}
