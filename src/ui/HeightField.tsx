import type { ThreeEvent } from '@react-three/fiber';
import { useMemo } from 'react';
import * as THREE from 'three';
import { sequential } from './colors';

export interface HeightFieldProps {
  /** n×n row-major heights; row 0 = minimum y (far edge, −z … mapped to +z below). */
  heights: Float32Array;
  n: number;
  min: number;
  max: number;
  size?: number;
  height?: number;
  onPick?: (u: number, v: number) => void;
  opacity?: number;
}

/**
 * A glowing 3-D surface for any scalar field z = f(u, v). (u, v) ∈ [0, 1]² map to world x ∈ [−S/2, S/2] and z ∈ [S/2, −S/2].
 * Clicking reports the (u, v) coordinate.
 */
export function HeightField({ heights, n, min, max, size = 10, height = 4, onPick, opacity = 0.95 }: HeightFieldProps) {
  const geo = useMemo(() => {
    const g = new THREE.PlaneGeometry(size, size, n - 1, n - 1);
    g.rotateX(-Math.PI / 2);
    const pos = g.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(n * n * 3);
    const span = max - min || 1;
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        // PlaneGeometry vertex order: rows from −z (top) to +z; we want row 0 of heights at +z (v = 0 near the viewer).
        const k = (n - 1 - r) * n + c;
        const h = (heights[r * n + c] - min) / span;
        pos.setY(k, Number.isFinite(h) ? h * height : height);
        const col = sequential(0.08 + 0.92 * Math.min(1, Math.max(0, h)));
        colors.set([(col[0] / 255) * 1.25, (col[1] / 255) * 1.25, (col[2] / 255) * 1.25], k * 3);
      }
    }
    g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    g.computeVertexNormals();
    return g;
  }, [heights, n, min, max, size, height]);

  const pick = (e: ThreeEvent<MouseEvent>) => {
    if (!onPick) return;
    e.stopPropagation();
    const p = e.point;
    onPick((p.x + size / 2) / size, (size / 2 - p.z) / size);
  };

  return (
    <group>
      <mesh geometry={geo} onClick={pick} onPointerOver={() => onPick && (document.body.style.cursor = 'crosshair')} onPointerOut={() => (document.body.style.cursor = '')}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.55} metalness={0.15} transparent={opacity < 1} opacity={opacity} emissive="#120a30" emissiveIntensity={0.4} />
      </mesh>
      <mesh geometry={geo} raycast={() => null}>
        <meshBasicMaterial wireframe color="#9db6ff" transparent opacity={0.07} />
      </mesh>
      <gridHelper args={[size, 10, '#2a3570', '#121835']} position={[0, -0.02, 0]} />
    </group>
  );
}
