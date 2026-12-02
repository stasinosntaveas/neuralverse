import { Billboard, Html } from '@react-three/drei';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { ACTIVATIONS } from '../../engine/activations';
import { FEATURES } from '../../engine/datasets';
import type { ForwardTrace, Network } from '../../engine/mlp';
import { diverging, fmt, probability } from '../../ui/colors';
import { useNeural } from './store';

const LAYER_GAP = 3.4;

interface Conn {
  layer: number; // index into net.layers
  from: number;
  to: number;
  a: THREE.Vector3;
  b: THREE.Vector3;
}

function computeLayout(sizes: number[]): THREE.Vector3[][] {
  const L = sizes.length;
  return sizes.map((n, l) => {
    const x = (l - (L - 1) / 2) * LAYER_GAP;
    const spacing = Math.min(1.15, 9 / Math.max(1, n));
    return Array.from({ length: n }, (_, i) => {
      const t = i - (n - 1) / 2;
      // A gentle arc in z gives the column depth when the camera orbits.
      return new THREE.Vector3(x, -t * spacing, -0.06 * t * t * spacing);
    });
  });
}

function rgb(c: [number, number, number], k = 1): THREE.Color {
  return new THREE.Color((c[0] / 255) * k, (c[1] / 255) * k, (c[2] / 255) * k);
}

export function NetworkScene() {
  const version = useNeural((s) => s.version);
  const trainer = useNeural((s) => s.trainer);
  const probe = useNeural((s) => s.probe);
  const selection = useNeural((s) => s.selection);
  const showFields = useNeural((s) => s.showFields);
  const showPulses = useNeural((s) => s.showPulses);
  const features = useNeural((s) => s.config.features);
  const select = useNeural((s) => s.select);
  const net = trainer.net;
  const sizesKey = net.sizes.join(',');
  const layout = useMemo(() => computeLayout(sizesKey.split(',').map(Number)), [sizesKey]);
  const conns = useMemo(() => {
    const out: Conn[] = [];
    net.layers.forEach((layer, l) => {
      for (let j = 0; j < layer.outSize; j++) for (let i = 0; i < layer.inSize; i++) out.push({ layer: l, from: i, to: j, a: layout[l][i], b: layout[l + 1][j] });
    });
    return out;
  }, [layout, net]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const trace = useMemo(() => net.forward(trainer.input(probe)), [version, probe, net, trainer]);
  const wmax = useMemo(() => {
    let m = 0.5;
    for (const l of net.layers) for (const w of l.W) m = Math.max(m, Math.abs(w));
    return m;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version, net]);

  return (
    <group position={[0, 1.6, 0]}>
      <Connections conns={conns} net={net} wmax={wmax} version={version} />
      {showPulses && <Pulses conns={conns} net={net} trace={trace} wmax={wmax} />}
      {layout.map((col, l) =>
        col.map((p, i) => {
          const a = trace.a[l][i];
          const isOut = l === layout.length - 1;
          const ablated = l > 0 && net.layers[l - 1].ablated[i] === 1;
          const color = ablated ? new THREE.Color(0.12, 0.12, 0.16) : isOut ? rgb(probability(a), 2.2) : rgb(diverging(Math.tanh(a)), 1.6 + Math.min(2, Math.abs(a)));
          const sel = selection?.kind === 'neuron' && selection.layer === l - 1 && selection.index === i;
          return (
            <Neuron
              key={`${l}-${i}`}
              position={p}
              color={color}
              radius={isOut ? 0.34 : 0.24}
              selected={sel}
              onClick={() => select({ kind: 'neuron', layer: l - 1, index: i })}
            />
          );
        }),
      )}
      {showFields && <FieldTiles layout={layout} />}
      <LayerLabels layout={layout} net={net} trace={trace} features={features.map((f) => FEATURES[f].label)} />
      <SelectedWeight conns={conns} net={net} trace={trace} />
    </group>
  );
}

function Neuron({ position, color, radius, selected, onClick }: { position: THREE.Vector3; color: THREE.Color; radius: number; selected: boolean; onClick: () => void }) {
  const ring = useRef<THREE.Mesh>(null);
  const [hover, setHover] = useState(false);
  useFrame((_, dt) => {
    if (ring.current) ring.current.rotation.z += dt * 1.5;
  });
  return (
    <group position={position}>
      <mesh
        onClick={(e) => {
          e.stopPropagation();
          onClick();
        }}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true);
          document.body.style.cursor = 'pointer';
        }}
        onPointerOut={() => {
          setHover(false);
          document.body.style.cursor = '';
        }}
        scale={hover ? 1.15 : 1}
      >
        <sphereGeometry args={[radius, 32, 32]} />
        <meshStandardMaterial color="#0d1024" emissive={color} emissiveIntensity={1} roughness={0.3} metalness={0.2} toneMapped={false} />
      </mesh>
      <mesh scale={1.35}>
        <sphereGeometry args={[radius, 24, 24]} />
        <meshBasicMaterial color={color} transparent opacity={0.08} depthWrite={false} />
      </mesh>
      {selected && (
        <Billboard>
          <mesh ref={ring}>
            <torusGeometry args={[radius * 1.7, 0.02, 8, 48, Math.PI * 1.6]} />
            <meshBasicMaterial color={[3, 3, 3]} toneMapped={false} />
          </mesh>
        </Billboard>
      )}
    </group>
  );
}

const tmpObj = new THREE.Object3D();
const UP = new THREE.Vector3(0, 1, 0);

/** All synapses as one instanced mesh: thickness ∝ |w|, colour = sign, click = inspect. */
function Connections({ conns, net, wmax, version }: { conns: Conn[]; net: Network; wmax: number; version: number }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const select = useNeural((s) => s.select);
  const selection = useNeural((s) => s.selection);
  const [hover, setHover] = useState<number | null>(null);

  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const dir = new THREE.Vector3();
    conns.forEach((c, k) => {
      const layer = net.layers[c.layer];
      const w = layer.W[c.to * layer.inSize + c.from];
      const mag = Math.min(1, Math.abs(w) / wmax);
      const isSel = selection?.kind === 'weight' && selection.layer === c.layer && selection.from === c.from && selection.to === c.to;
      const dead = layer.ablated[c.to] === 1 || (c.layer > 0 && net.layers[c.layer - 1].ablated[c.from] === 1);
      dir.subVectors(c.b, c.a);
      const len = dir.length();
      tmpObj.position.copy(c.a).addScaledVector(dir, 0.5);
      tmpObj.quaternion.setFromUnitVectors(UP, dir.normalize());
      const r = isSel || hover === k ? 0.05 : 0.006 + 0.032 * mag;
      tmpObj.scale.set(r, len, r);
      tmpObj.updateMatrix();
      mesh.setMatrixAt(k, tmpObj.matrix);
      const col = isSel ? new THREE.Color(3, 3, 3) : dead ? new THREE.Color(0.08, 0.08, 0.1) : rgb(diverging(w / wmax), 0.35 + 1.6 * mag);
      mesh.setColorAt(k, col);
    });
    mesh.count = conns.length;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
  }, [conns, net, wmax, version, selection, hover]);

  const hovered = hover !== null ? conns[hover] : null;
  const hw = hovered ? net.layers[hovered.layer].W[hovered.to * net.layers[hovered.layer].inSize + hovered.from] : 0;

  return (
    <>
      <instancedMesh
        key={conns.length}
        ref={ref}
        args={[undefined, undefined, Math.max(1, conns.length)]}
        onClick={(e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          if (e.instanceId === undefined) return;
          const c = conns[e.instanceId];
          select({ kind: 'weight', layer: c.layer, from: c.from, to: c.to });
        }}
        onPointerMove={(e: ThreeEvent<PointerEvent>) => {
          e.stopPropagation();
          if (e.instanceId !== undefined && e.instanceId !== hover) setHover(e.instanceId);
          document.body.style.cursor = 'pointer';
        }}
        onPointerOut={() => {
          setHover(null);
          document.body.style.cursor = '';
        }}
      >
        <cylinderGeometry args={[1, 1, 1, 6, 1, true]} />
        <meshBasicMaterial toneMapped={false} transparent opacity={0.9} depthWrite={false} />
      </instancedMesh>
      {hovered && (
        <Html position={hovered.a.clone().lerp(hovered.b, 0.5)} center style={{ pointerEvents: 'none' }}>
          <div className="scene-tip">
            w<sub>{hovered.to + 1},{hovered.from + 1}</sub><sup>({hovered.layer + 1})</sup> = <b className={hw >= 0 ? 'cyan' : 'magenta'}>{fmt(hw)}</b>
          </div>
        </Html>
      )}
    </>
  );
}

/**
 * Signal particles. Forward phase: one particle per synapse, layer by layer, sized by |w·a| for the probe input.
 * Backward phase: amber particles flow output→input, sized by |∂L/∂w| from the latest mini-batch.
 */
function Pulses({ conns, net, trace, wmax }: { conns: Conn[]; net: Network; trace: ForwardTrace; wmax: number }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const live = useRef({ trace, wmax });
  live.current = { trace, wmax };
  const L = net.layers.length;
  const SEG = 0.75;
  const cycle = (2 * L + 1.2) * SEG;
  const fwd = useMemo(() => new THREE.Color(), []);
  useFrame(({ clock }) => {
    const mesh = ref.current;
    if (!mesh) return;
    const t = clock.elapsedTime % cycle;
    const { trace: tr } = live.current;
    let gmax = 1e-9;
    for (const l of net.layers) for (const g of l.dW) gmax = Math.max(gmax, Math.abs(g));
    // signal normaliser per layer
    conns.forEach((c, k) => {
      const layer = net.layers[c.layer];
      const w = layer.W[c.to * layer.inSize + c.from];
      let s = 0;
      let u = -1;
      let backward = false;
      if (t < L * SEG) {
        const stage = Math.floor(t / SEG);
        if (stage === c.layer) {
          u = (t - stage * SEG) / SEG;
          const sig = w * tr.a[c.layer][c.from];
          s = Math.min(1, Math.abs(sig) / (live.current.wmax * 0.6));
          fwd.copy(rgb(diverging(Math.sign(sig) * (0.4 + 0.6 * s)), 3));
        }
      } else if (t < 2 * L * SEG) {
        const stage = L - 1 - Math.floor((t - L * SEG) / SEG);
        if (stage === c.layer) {
          u = 1 - (t - L * SEG - (L - 1 - stage) * SEG) / SEG;
          s = Math.min(1, Math.sqrt(Math.abs(layer.dW[c.to * layer.inSize + c.from]) / gmax));
          backward = true;
        }
      }
      if (u < 0 || s < 0.04) {
        tmpObj.scale.setScalar(0);
      } else {
        tmpObj.position.copy(c.a).lerp(c.b, u);
        tmpObj.scale.setScalar(0.035 + 0.075 * s);
      }
      tmpObj.quaternion.identity();
      tmpObj.updateMatrix();
      mesh.setMatrixAt(k, tmpObj.matrix);
      mesh.setColorAt(k, backward ? new THREE.Color(3.2, 1.9, 0.5) : fwd);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  });
  return (
    <instancedMesh key={conns.length} ref={ref} args={[undefined, undefined, Math.max(1, conns.length)]} raycast={() => null}>
      <sphereGeometry args={[1, 10, 10]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  );
}

const FIELD = 22;

/** Each neuron’s response over the whole input plane, rendered as a floating holographic tile. */
function FieldTiles({ layout }: { layout: THREE.Vector3[][] }) {
  const trainer = useNeural((s) => s.trainer);
  const textures = useMemo(
    () =>
      layout.slice(1).map((col) =>
        col.map(() => {
          const tex = new THREE.DataTexture(new Uint8Array(FIELD * FIELD * 4), FIELD, FIELD, THREE.RGBAFormat);
          tex.magFilter = THREE.LinearFilter;
          tex.minFilter = THREE.LinearFilter;
          tex.colorSpace = THREE.SRGBColorSpace;
          return tex;
        }),
      ),
    [layout],
  );
  const last = useRef({ version: -1, time: 0 });
  useFrame(({ clock }) => {
    const { version } = useNeural.getState();
    if (version === last.current.version || clock.elapsedTime - last.current.time < 0.15) return;
    last.current = { version, time: clock.elapsedTime };
    const net = trainer.net;
    const acts: Float64Array[][] = net.layers.map((l) => Array.from({ length: l.outSize }, () => new Float64Array(FIELD * FIELD)));
    for (let r = 0; r < FIELD; r++) {
      const y = -1 + (2 * r) / (FIELD - 1);
      for (let c = 0; c < FIELD; c++) {
        const x = -1 + (2 * c) / (FIELD - 1);
        const tr = net.forward(trainer.input({ x, y }));
        for (let l = 0; l < net.layers.length; l++) for (let j = 0; j < net.layers[l].outSize; j++) acts[l][j][r * FIELD + c] = tr.a[l + 1][j];
      }
    }
    acts.forEach((layer, l) =>
      layer.forEach((vals, j) => {
        const tex = textures[l]?.[j];
        if (!tex) return;
        const isOut = l === net.layers.length - 1;
        let m = 1e-6;
        for (const v of vals) m = Math.max(m, Math.abs(v));
        const data = tex.image.data as Uint8Array;
        for (let k = 0; k < vals.length; k++) {
          const col = isOut ? probability(vals[k]) : diverging(vals[k] / m);
          data[4 * k] = col[0];
          data[4 * k + 1] = col[1];
          data[4 * k + 2] = col[2];
          data[4 * k + 3] = 235;
        }
        tex.needsUpdate = true;
      }),
    );
  });
  return (
    <>
      {layout.slice(1).map((col, l) => {
        const spacing = col.length > 1 ? col[0].distanceTo(col[1]) : 1.2;
        const size = Math.min(0.85, spacing * 0.78);
        return col.map((p, j) => (
          <Billboard key={`${l}-${j}`} position={[p.x + 0.42 + size / 2, p.y, p.z]}>
            <mesh raycast={() => null}>
              <planeGeometry args={[size, size]} />
              <meshBasicMaterial map={textures[l][j]} transparent opacity={0.9} toneMapped={false} />
            </mesh>
            <lineSegments raycast={() => null}>
              <edgesGeometry args={[new THREE.PlaneGeometry(size, size)]} />
              <lineBasicMaterial color="#3b4a8a" transparent opacity={0.8} />
            </lineSegments>
          </Billboard>
        ));
      })}
    </>
  );
}

function LayerLabels({ layout, net, trace, features }: { layout: THREE.Vector3[][]; net: Network; trace: ForwardTrace; features: string[] }) {
  const out = trace.a[trace.a.length - 1][0];
  return (
    <>
      {layout.map((col, l) => {
        const bottom = col[col.length - 1];
        const isIn = l === 0;
        const isOut = l === layout.length - 1;
        const act = isIn ? null : ACTIVATIONS[net.layers[l - 1].activation].label;
        return (
          <Html key={l} position={[bottom.x, bottom.y - 0.85, 0]} center style={{ pointerEvents: 'none' }} zIndexRange={[10, 0]}>
            <div className="layer-label">
              <b>{isIn ? 'INPUT' : isOut ? 'OUTPUT' : `HIDDEN ${l}`}</b>
              <span>{isIn ? `${col.length} features` : `${col.length} · ${act}`}</span>
            </div>
          </Html>
        );
      })}
      {layout[0].map((p, i) => (
        <Html key={`f${i}`} position={[p.x - 0.55, p.y, p.z]} center style={{ pointerEvents: 'none' }} zIndexRange={[10, 0]}>
          <div className="feature-label">
            {features[i]} <span>{fmt(trace.a[0][i], 2)}</span>
          </div>
        </Html>
      ))}
      <Html position={[layout[layout.length - 1][0].x, layout[layout.length - 1][0].y + 1.05, 0]} center style={{ pointerEvents: 'none' }} zIndexRange={[10, 0]}>
        <div className="output-label">
          <span className="ol-main">
            ŷ = <b>{out.toFixed(3)}</b>
          </span>
          <span>class {out >= 0.5 ? '1' : '0'}</span>
        </div>
      </Html>
    </>
  );
}

function SelectedWeight({ conns, net, trace }: { conns: Conn[]; net: Network; trace: ForwardTrace }) {
  const selection = useNeural((s) => s.selection);
  if (selection?.kind !== 'weight') return null;
  const c = conns.find((k) => k.layer === selection.layer && k.from === selection.from && k.to === selection.to);
  if (!c) return null;
  const layer = net.layers[c.layer];
  const w = layer.W[c.to * layer.inSize + c.from];
  return (
    <Html position={c.a.clone().lerp(c.b, 0.5).add(new THREE.Vector3(0, 0.35, 0))} center style={{ pointerEvents: 'none' }}>
      <div className="scene-tip selected">
        w = <b>{fmt(w)}</b> · w·a = <b>{fmt(w * trace.a[c.layer][c.from])}</b>
      </div>
    </Html>
  );
}
