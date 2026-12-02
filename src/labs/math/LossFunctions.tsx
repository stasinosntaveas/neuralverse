import { Line } from '@react-three/drei';
import { useMemo, useState } from 'react';
import * as THREE from 'three';
import { sigmoid } from '../../engine/activations';
import { optimizePath, type Surface } from '../../engine/landscapes';
import { lossValue, type LossName } from '../../engine/mlp';
import { Hint, Panel, Segmented, Slider, Stat } from '../../ui/controls';
import { HeightField } from '../../ui/HeightField';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';

/** 1-D toy data: two overlapping classes on a line. */
const XS = [-2.2, -1.6, -1.1, -0.7, -0.3, 0.2, -0.1, 0.4, 0.8, 1.2, 1.7, 2.3];
const YS = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
const R = 8;
const N = 71;

function makeSurface(loss: LossName): Surface {
  const f = (w: number, b: number) => XS.reduce((s, x, i) => s + lossValue(sigmoid(w * x + b), YS[i], loss), 0) / XS.length;
  const grad = (w: number, b: number): [number, number] => {
    let gw = 0;
    let gb = 0;
    XS.forEach((x, i) => {
      const p = sigmoid(w * x + b);
      // dL/dz for each loss with a sigmoid output.
      const dz = loss === 'bce' ? p - YS[i] : (p - YS[i]) * p * (1 - p);
      gw += dz * x;
      gb += dz;
    });
    return [gw / XS.length, gb / XS.length];
  };
  return { name: 'bowl', label: loss, tex: '', description: '', range: R, center: [0, 0], start: [-6, 6], lr: 1, lrAdaptive: 0.1, f, grad, minima: [] };
}

/** Compares the loss surfaces of logistic regression under cross-entropy vs. squared error. */
export default function LossFunctions() {
  const [loss, setLoss] = useState<LossName>('mse');
  const [lr, setLr] = useState(2);
  const surface = useMemo(() => makeSurface(loss), [loss]);
  const grid = useMemo(() => {
    const heights = new Float32Array(N * N);
    let min = Infinity;
    let max = -Infinity;
    for (let r = 0; r < N; r++)
      for (let c = 0; c < N; c++) {
        const v = surface.f(-R + (2 * R * c) / (N - 1), -R + (2 * R * r) / (N - 1));
        heights[r * N + c] = v;
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
    return { heights, min, max };
  }, [surface]);
  const path = useMemo(() => optimizePath(surface, { name: 'sgd', lr }, 400), [surface, lr]);
  const toWorld = (w: number, b: number, f: number) => new THREE.Vector3((w / R) * 5, ((f - grid.min) / (grid.max - grid.min)) * 4 + 0.1, (-b / R) * 5);
  const pts = path.map((p) => toWorld(p.x, p.y, p.f));
  const last = path[path.length - 1];
  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Loss functions">
          <Hint>A single sigmoid neuron ŷ = σ(wx + b) fit to 12 labelled points. The surface is the mean loss over (w, b).</Hint>
          <Segmented
            value={loss}
            onChange={setLoss}
            options={[
              { value: 'mse', label: 'Squared error' },
              { value: 'bce', label: 'Cross-entropy' },
            ]}
          />
          <div className="formula-chip">
            <Tex tex={loss === 'bce' ? '\\mathcal{L}=-\\tfrac1n\\sum y\\ln\\hat y+(1-y)\\ln(1-\\hat y)' : '\\mathcal{L}=\\tfrac1{2n}\\sum(\\hat y-y)^2'} />
          </div>
          <Hint>
            {loss === 'mse'
              ? 'With a sigmoid, squared error is non-convex: far from the solution the surface goes flat (σ′ ≈ 0), so gradient descent crawls across a plateau.'
              : 'Cross-entropy cancels the sigmoid’s saturation (∂L/∂z = ŷ − y), giving a convex surface with useful gradients everywhere.'}
          </Hint>
          <Slider label="Learning rate η" value={lr} min={0.1} max={20} log format={(v) => v.toFixed(2)} onChange={setLr} />
        </Panel>
        <Panel title="Gradient descent from (−6, 6), 400 steps">
          <div className="row gap wrap">
            <Stat label="final w" value={last.x.toFixed(3)} tone="cyan" />
            <Stat label="final b" value={last.y.toFixed(3)} tone="cyan" />
            <Stat label="final loss" value={last.f.toFixed(4)} tone="amber" />
          </div>
          <Hint>Switch between the two losses and compare how far the same optimizer gets in the same number of steps.</Hint>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[8, 8, 10]} target={[0, 1, 0]}>
          <HeightField heights={grid.heights} n={N} min={grid.min} max={grid.max} size={10} height={4} />
          {pts.length > 1 && <Line points={pts} color="#ffb547" lineWidth={2.5} />}
          <mesh position={pts[pts.length - 1]}>
            <sphereGeometry args={[0.16, 24, 24]} />
            <meshBasicMaterial color={[3, 2, 0.6]} toneMapped={false} />
          </mesh>
        </Scene>
        <div className="legend-chip">x = weight w · depth = bias b · height = loss · amber = SGD path</div>
      </div>
    </div>
  );
}
