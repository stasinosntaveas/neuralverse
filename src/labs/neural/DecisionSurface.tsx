import { useFrame } from '@react-three/fiber';
import { Html } from '@react-three/drei';
import { useMemo, useRef } from 'react';
import * as THREE from 'three';
import { decisionGrid } from '../../engine/trainer';
import { probability } from '../../ui/colors';
import { useNeural } from './store';

const N = 56;
const SIZE = 8;
const H = 3;

/** The classifier’s output ŷ(x₁, x₂) as a 3-D landscape, with the ŷ = 0.5 decision plane and the training data. */
export function DecisionSurface() {
  const trainer = useNeural((s) => s.trainer);
  const geo = useMemo(() => {
    const g = new THREE.PlaneGeometry(SIZE, SIZE, N - 1, N - 1);
    g.rotateX(-Math.PI / 2);
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(N * N * 3), 3));
    return g;
  }, []);
  const last = useRef(-1);
  useFrame(() => {
    const { version } = useNeural.getState();
    if (version === last.current) return;
    last.current = version;
    const grid = decisionGrid(trainer.net, trainer.opts.features, N);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const col = geo.attributes.color as THREE.BufferAttribute;
    // PlaneGeometry rotated: vertex k is row r (z from −S/2 to S/2 → y from 1 to −1), col c (x from −1 to 1).
    for (let k = 0; k < N * N; k++) {
      const p = grid[k];
      pos.setY(k, p * H);
      const c = probability(p);
      col.setXYZ(k, (c[0] / 255) * 1.4, (c[1] / 255) * 1.4, (c[2] / 255) * 1.4);
    }
    pos.needsUpdate = true;
    col.needsUpdate = true;
    geo.computeVertexNormals();
  });
  const points = useMemo(() => trainer.train.concat(trainer.test), [trainer]);
  return (
    <group position={[0, -1.5, 0]}>
      <mesh geometry={geo}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.5} metalness={0.1} emissive="#111a44" emissiveIntensity={0.3} />
      </mesh>
      <mesh geometry={geo}>
        <meshBasicMaterial wireframe color="#7aa2ff" transparent opacity={0.08} />
      </mesh>
      <mesh position={[0, 0.5 * H, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[SIZE, SIZE]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.07} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      <Html position={[SIZE / 2 + 0.2, 0.5 * H, -SIZE / 2]} style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>ŷ = 0.5</b>
          <span>decision plane</span>
        </div>
      </Html>
      {points.map((p, i) => (
        <mesh key={i} position={[(p.x * SIZE) / 2, p.label * H + (p.label ? 0.08 : -0.08), (-p.y * SIZE) / 2]}>
          <sphereGeometry args={[0.055, 8, 8]} />
          <meshBasicMaterial color={p.label ? [0.4, 2.6, 3] : [3, 0.5, 2.2]} toneMapped={false} />
        </mesh>
      ))}
      <gridHelper args={[SIZE, 8, '#2a3570', '#141a3a']} position={[0, -0.02, 0]} />
    </group>
  );
}
