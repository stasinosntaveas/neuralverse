import { Html } from '@react-three/drei';
import type { ThreeEvent } from '@react-three/fiber';
import { useLayoutEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { CONV, IMG, POOL, SHAPE_CLASSES, type CnnTrace } from '../../engine/cnn';
import { useMicroscope } from '../../state/microscope';
import { diverging, sequential } from '../../ui/colors';
import { Heatmap } from '../../ui/Heatmap';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { getCnn } from './store';

const tmp = new THREE.Object3D();
const col = new THREE.Color();

/** A grid of voxels whose heights and colours encode a 2-D map. */
function VoxelPlane({
  values,
  size,
  cell,
  position,
  mode,
  scale,
  overlay,
  onPick,
}: {
  values: ArrayLike<number>;
  size: number;
  cell: number;
  position: [number, number, number];
  mode: 'seq' | 'div';
  scale?: number;
  overlay?: ArrayLike<number> | null;
  onPick?: (i: number) => void;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    let mx = scale ?? 0;
    if (!scale) for (let i = 0; i < values.length; i++) mx = Math.max(mx, Math.abs(values[i]));
    mx = mx || 1;
    for (let i = 0; i < size * size; i++) {
      const v = values[i] / mx;
      const r = Math.floor(i / size);
      const c = i % size;
      const h = 0.01 + Math.abs(v) * cell * 2.2;
      tmp.position.set((c - (size - 1) / 2) * cell, ((size - 1) / 2 - r) * cell, h / 2);
      tmp.scale.set(cell * 0.9, cell * 0.9, h);
      tmp.updateMatrix();
      m.setMatrixAt(i, tmp.matrix);
      let rgb = mode === 'seq' ? sequential(Math.abs(v)) : diverging(v);
      if (overlay) {
        const o = overlay[Math.min(CONV - 1, Math.max(0, r - 1)) * CONV + Math.min(CONV - 1, Math.max(0, c - 1))];
        rgb = [rgb[0] * 0.5 + 255 * o * 0.9, rgb[1] * 0.5 + 181 * o * 0.7, rgb[2] * 0.5 + 71 * o * 0.3];
      }
      col.setRGB((rgb[0] / 255) * 1.6, (rgb[1] / 255) * 1.6, (rgb[2] / 255) * 1.6);
      m.setColorAt(i, col);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    m.computeBoundingSphere();
  }, [values, size, cell, mode, scale, overlay]);
  return (
    <group position={position} rotation={[0, 0.38, 0]}>
      <instancedMesh
        ref={ref}
        args={[undefined, undefined, size * size]}
        onClick={(e: ThreeEvent<MouseEvent>) => {
          if (!onPick || e.instanceId === undefined) return;
          e.stopPropagation();
          onPick(e.instanceId);
        }}
        onPointerOver={() => onPick && (document.body.style.cursor = 'pointer')}
        onPointerOut={() => (document.body.style.cursor = '')}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial toneMapped={false} roughness={0.5} />
      </instancedMesh>
      <mesh position={[0, 0, -0.02]} raycast={() => null}>
        <planeGeometry args={[size * cell + 0.1, size * cell + 0.1]} />
        <meshBasicMaterial color="#0a0e26" transparent opacity={0.85} />
      </mesh>
    </group>
  );
}

export function VisionScene({ tr, cam }: { tr: CnnTrace; cam: Float64Array | null }) {
  const cnn = getCnn();
  const inspect = useMicroscope((s) => s.inspect);
  const K = cnn.K;
  const xs = { input: -7.5, conv: -2.5, pool: 2.2, out: 6.5 };
  const yk = (k: number) => ((K - 1) / 2 - k) * 1.55;
  const top = useMemo(() => {
    let b = 0;
    tr.probs.forEach((p, i) => (p > tr.probs[b] ? (b = i) : 0));
    return b;
  }, [tr]);

  const inspectMap = (k: number, kind: 'conv' | 'pool', i: number) => {
    const size = kind === 'conv' ? CONV : POOL;
    const data = kind === 'conv' ? tr.relu[k] : tr.pooled[k];
    inspect({
      key: 'cnn',
      kind: 'Feature map inspector',
      title: `${kind === 'conv' ? 'Conv' : 'Pooled'} map · filter ${k + 1}`,
      body: (
        <>
          <MicroSection title="Learned 3×3 kernel">
            <Heatmap data={cnn.kernels[k]} rows={3} cols={3} cell={40} caption={`bias ${cnn.kBias[k].toFixed(3)}`} />
          </MicroSection>
          <MicroSection title="Selected cell">
            <MicroValues
              values={[
                { label: 'Position (row, col)', value: `(${Math.floor(i / size)}, ${i % size})`, tone: 'violet' },
                { label: kind === 'conv' ? 'Pre-activation z' : 'Pooled value', value: kind === 'conv' ? tr.conv[k][i] : data[i] },
                ...(kind === 'conv' ? [{ label: 'After ReLU', value: data[i] }] : []),
              ]}
            />
          </MicroSection>
          <MicroSection title="Operation">
            <MicroFormula
              tex={kind === 'conv' ? 'z_{r,c}=b+\\sum_{i,j=0}^{2}K_{ij}\\,x_{r+i,\\,c+j},\\quad a=\\max(0,z)' : 'p_{r,c}=\\max_{i,j\\in\\{0,1\\}} a_{2r+i,\\,2c+j}'}
              caption={kind === 'conv' ? 'The kernel slides over the image; each output is a dot product with one 3×3 patch.' : 'Max-pooling keeps the strongest response in each 2×2 window, halving resolution.'}
            />
          </MicroSection>
          <MicroSection title="Whole map">
            <Heatmap data={data} rows={size} cols={size} mode="sequential" cell={size === CONV ? 16 : 28} selected={[Math.floor(i / size), i % size]} />
          </MicroSection>
        </>
      ),
    });
  };

  return (
    <group>
      <VoxelPlane values={tr.input} size={IMG} cell={0.32} position={[xs.input, 0, 0]} mode="seq" scale={1} overlay={cam} />
      <Html position={[xs.input, -3.4, 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>INPUT</b>
          <span>16×16{cam ? ' · Grad-CAM overlay' : ''}</span>
        </div>
      </Html>
      {Array.from({ length: K }, (_, k) => (
        <group key={k}>
          <VoxelPlane values={cnn.kernels[k]} size={3} cell={0.18} position={[xs.conv - 2, yk(k), 0]} mode="div" />
          <VoxelPlane values={tr.relu[k]} size={CONV} cell={0.1} position={[xs.conv, yk(k), 0]} mode="seq" onPick={(i) => inspectMap(k, 'conv', i)} />
          <VoxelPlane values={tr.pooled[k]} size={POOL} cell={0.17} position={[xs.pool, yk(k), 0]} mode="seq" onPick={(i) => inspectMap(k, 'pool', i)} />
        </group>
      ))}
      <Html position={[xs.conv - 1, yk(K - 1) - 1.2, 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>CONV 3×3 + RELU</b>
          <span>{K} kernels → {K} maps 14×14</span>
        </div>
      </Html>
      <Html position={[xs.pool, yk(K - 1) - 1.2, 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>MAX-POOL 2×2</b>
          <span>{K} maps 7×7</span>
        </div>
      </Html>
      {SHAPE_CLASSES.map((c, i) => {
        const p = tr.probs[i];
        const y = (1.5 - i) * 1.3;
        return (
          <group key={c} position={[xs.out, y, 0]}>
            <mesh position={[(p * 3) / 2, 0, 0]}>
              <boxGeometry args={[Math.max(0.02, p * 3), 0.42, 0.42]} />
              <meshBasicMaterial color={i === top ? [0.4, 2.8, 3.2] : [1.2, 0.8, 2.6]} toneMapped={false} />
            </mesh>
            <Html position={[-0.2, 0, 0]} center style={{ pointerEvents: 'none' }}>
              <div className="feature-label">
                {c} <span>{(p * 100).toFixed(1)}%</span>
              </div>
            </Html>
          </group>
        );
      })}
      <Html position={[xs.out + 1.5, -3.6, 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>DENSE + SOFTMAX</b>
          <span>{K * POOL * POOL} → 4 classes</span>
        </div>
      </Html>
    </group>
  );
}
