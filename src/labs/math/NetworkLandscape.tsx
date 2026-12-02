import { Html, Line } from '@react-three/drei';
import { useMemo, useState } from 'react';
import * as THREE from 'three';
import { networkLandscape, projectOnto } from '../../engine/landscapes';
import { Button, Hint, Panel, Slider, Stat } from '../../ui/controls';
import { HeightField } from '../../ui/HeightField';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';
import { useNeural } from '../neural/store';

const N = 41;
const S = 10;
const H = 4;

/** A real 2-D slice through the Neural Core network’s loss surface, with its training trajectory projected onto it. */
export default function NetworkLandscape() {
  const trainer = useNeural((s) => s.trainer);
  const step = useNeural((s) => s.step);
  const [span, setSpan] = useState(1);
  const [seed, setSeed] = useState(5);
  const [scan, setScan] = useState(0);
  const P = trainer.net.numParams();
  const land = useMemo(
    () => networkLandscape(trainer.net, (p, probe) => trainer.lossAt(p, probe), N, span, seed),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [trainer, span, seed, scan],
  );
  const traj = useMemo(() => {
    const probe = trainer.net.clone();
    return trainer.snapshots.map((s) => {
      const [a, b] = projectOnto(s.params, land.center, land.d1, land.d2);
      return { a, b, loss: trainer.lossAt(s.params, probe), epoch: s.epoch };
    });
  }, [trainer, land]);
  const toWorld = (a: number, b: number, loss: number) => {
    const h = Math.min(1.4, Math.max(0, (loss - land.min) / (land.max - land.min || 1)));
    return new THREE.Vector3(((a / span) * S) / 2, h * H + 0.1, ((-b / span) * S) / 2);
  };
  const centerLoss = land.heights[((N - 1) / 2) * N + (N - 1) / 2];
  const pts = traj.filter((t) => Math.abs(t.a) <= span * 1.4 && Math.abs(t.b) <= span * 1.4).map((t) => toWorld(t.a, t.b, t.loss));
  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Your network’s loss landscape">
          <Hint>
            The network in Neural Core has <b>{P}</b> parameters, so its loss surface lives in {P + 1}-D. This view slices it along two random, filter-normalised directions d₁, d₂ through the current weights θ (Li et al., 2018):
          </Hint>
          <div className="formula-chip">
            <Tex tex="L(\alpha,\beta)=\mathcal{L}(\theta+\alpha d_1+\beta d_2)" />
          </div>
          <Hint>Every vertex is a real evaluation of the training loss ({N * N} forward passes over the dataset).</Hint>
          <Slider label="Slice radius" value={span} min={0.2} max={3} step={0.05} onChange={setSpan} />
          <div className="row gap wrap">
            <Button onClick={() => setSeed(seed + 1)}>New directions</Button>
            <Button onClick={() => setScan(scan + 1)}>Rescan</Button>
            <Button
              variant="primary"
              onClick={() => {
                step(200);
                setScan(scan + 1);
              }}
            >
              Train 200 steps + rescan
            </Button>
          </div>
        </Panel>
        <Panel title="Readout">
          <div className="row gap wrap">
            <Stat label="loss at θ" value={centerLoss.toFixed(4)} tone="cyan" />
            <Stat label="slice min" value={land.min.toFixed(4)} tone="green" />
            <Stat label="slice max" value={land.max.toFixed(3)} tone="magenta" />
          </div>
          <Hint>The amber trail is the training history (saved snapshots) projected onto this plane. Its height is the true loss at that snapshot, so it may float above the slice.</Hint>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[9, 8, 11]} target={[0, 1, 0]}>
          <HeightField heights={land.heights} n={N} min={land.min} max={land.max} size={S} height={H} />
          {pts.length >= 2 && <Line points={pts} color="#ffb547" lineWidth={2.5} />}
          <mesh position={toWorld(0, 0, centerLoss)}>
            <sphereGeometry args={[0.18, 24, 24]} />
            <meshBasicMaterial color={[3, 3, 3]} toneMapped={false} />
          </mesh>
          <Html position={toWorld(0, 0, centerLoss).add(new THREE.Vector3(0, 0.55, 0))} center style={{ pointerEvents: 'none' }}>
            <div className="layer-label">
              <b>θ NOW</b>
              <span>L = {centerLoss.toFixed(4)}</span>
            </div>
          </Html>
        </Scene>
        <div className="legend-chip">α → x axis · β → depth · height = training loss · white = current weights</div>
      </div>
    </div>
  );
}
