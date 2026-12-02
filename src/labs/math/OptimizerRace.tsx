import { Html, Line } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import { useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { classifyPath, displayHeight, optimizePath, sampleSurface, SURFACE_NAMES, SURFACES, type PathOutcome, type Surface, type SurfaceName, type TrajectoryPoint } from '../../engine/landscapes';
import { OPTIMIZER_INFO, type OptimizerName } from '../../engine/optimizers';
import { useMicroscope } from '../../state/microscope';
import { fmt } from '../../ui/colors';
import { Button, Hint, Panel, Select, Slider } from '../../ui/controls';
import { HeightField } from '../../ui/HeightField';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';

export const RACERS: { name: OptimizerName; color: string }[] = [
  { name: 'sgd', color: '#ffffff' },
  { name: 'momentum', color: '#22e4ff' },
  { name: 'nesterov', color: '#3dffa8' },
  { name: 'adagrad', color: '#ffb547' },
  { name: 'rmsprop', color: '#ff3dbb' },
  { name: 'adam', color: '#b59bff' },
];

const ADAPTIVE: OptimizerName[] = ['adagrad', 'rmsprop', 'adam'];
const S = 10;
const H = 4;
const N = 90;
const STEPS = 600;

export interface SurfaceLike {
  surface: Surface;
  grid: { heights: Float32Array; min: number; max: number };
}

export function toWorld(s: Surface, grid: { min: number; max: number }, x: number, y: number, f: number): THREE.Vector3 {
  const u = (x - (s.center[0] - s.range)) / (2 * s.range);
  const v = (y - (s.center[1] - s.range)) / (2 * s.range);
  const h = (displayHeight(s, f) - grid.min) / (grid.max - grid.min || 1);
  return new THREE.Vector3((u - 0.5) * S, Math.min(H * 1.6, Math.max(-0.5, h * H)) + 0.12, (0.5 - v) * S);
}

export default function OptimizerRace() {
  const [name, setName] = useState<SurfaceName>('ravine');
  const surface = SURFACES[name];
  const [lrScale, setLrScale] = useState(1);
  const [beta, setBeta] = useState(0.9);
  const [enabled, setEnabled] = useState<OptimizerName[]>(['sgd', 'momentum', 'adam']);
  const [start, setStart] = useState<[number, number]>(surface.start);
  const [runId, setRunId] = useState(0);
  const grid = useMemo(() => sampleSurface(surface, N), [surface]);
  const lr = surface.lr * lrScale;
  const paths = useMemo(
    () =>
      RACERS.filter((r) => enabled.includes(r.name)).map((r) => {
        const rLr = ADAPTIVE.includes(r.name) ? surface.lrAdaptive * lrScale : lr;
        const path = optimizePath(surface, { name: r.name, lr: rLr, beta1: beta }, STEPS, start);
        return { ...r, lr: rLr, path, outcome: classifyPath(path, surface) };
      }),
    // runId forces a replay
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [surface, enabled, lr, beta, start, runId, lrScale],
  );
  const [progress, setProgress] = useState(0);
  const inspect = useMicroscope((s) => s.inspect);

  const chooseSurface = (n: SurfaceName) => {
    setName(n);
    setStart(SURFACES[n].start);
    setLrScale(1);
  };

  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Loss landscape">
          <Select<SurfaceName> label="Surface" value={name} options={SURFACE_NAMES.map((s) => ({ value: s, label: SURFACES[s].label }))} onChange={chooseSurface} />
          <div className="formula-chip">
            <Tex tex={surface.tex} />
          </div>
          <Hint>{surface.description}</Hint>
          <Hint>Click anywhere on the surface to drop the optimizers there.</Hint>
        </Panel>
        <Panel title="Optimizers">
          <div className="chips">
            {RACERS.map((r) => {
              const on = enabled.includes(r.name);
              return (
                <button key={r.name} className={`chip ${on ? 'on' : ''}`} style={on ? { borderColor: r.color, color: r.color } : undefined} onClick={() => setEnabled(on ? enabled.filter((x) => x !== r.name) : [...enabled, r.name])}>
                  {OPTIMIZER_INFO[r.name].label}
                </button>
              );
            })}
          </div>
          <Slider label="Learning-rate multiplier" value={lrScale} min={1 / 30} max={30} log format={(v) => `${v.toPrecision(2)}×`} onChange={setLrScale} />
          <Hint>
            η = {lr.toPrecision(3)} for SGD-family, {(surface.lrAdaptive * lrScale).toPrecision(3)} for adaptive methods (their steps are ≈ η per coordinate).
          </Hint>
          <Slider label="Momentum / β₁" value={beta} min={0} max={0.99} step={0.01} onChange={setBeta} />
          <Button variant="primary" onClick={() => setRunId(runId + 1)}>
            ↻ Replay
          </Button>
        </Panel>
        <Panel title="Race status">
          <div className="race">
            {paths.map((p) => {
              const i = Math.min(p.path.length - 1, Math.floor(progress));
              const pt = p.path[i];
              return (
                <button
                  key={p.name}
                  className="race-row"
                  onClick={() =>
                    inspect({
                      key: `race-${p.name}`,
                      kind: 'Optimizer inspector',
                      title: OPTIMIZER_INFO[p.name].label,
                      body: <OptimizerInspector name={p.name} lr={p.lr} beta={beta} path={p.path} outcome={p.outcome} surface={surface} />,
                    })
                  }
                >
                  <span className="sw" style={{ background: p.color, boxShadow: `0 0 8px ${p.color}` }} />
                  <b>{OPTIMIZER_INFO[p.name].label}</b>
                  <span className="mono">f = {pt.f.toPrecision(4)}</span>
                  <Outcome o={p.outcome} done={progress >= p.path.length - 1} />
                </button>
              );
            })}
          </div>
          <Hint>Statuses come from the actual iterates: “diverged” means the parameters left the domain or became non-finite.</Hint>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[9, 9, 11]} target={[0, 1, 0]}>
          <HeightField
            heights={grid.heights}
            n={N}
            min={grid.min}
            max={grid.max}
            size={S}
            height={H}
            onPick={(u, v) => {
              setStart([surface.center[0] - surface.range + u * 2 * surface.range, surface.center[1] - surface.range + v * 2 * surface.range]);
            }}
          />
          {surface.minima.map(([x, y], i) => (
            <mesh key={i} position={toWorld(surface, grid, x, y, surface.f(x, y))}>
              <octahedronGeometry args={[0.12]} />
              <meshBasicMaterial color={[0.5, 3, 1.5]} toneMapped={false} />
            </mesh>
          ))}
          <Racers paths={paths} surface={surface} grid={grid} onProgress={setProgress} runKey={`${runId}-${name}-${start.join(',')}-${lr}-${beta}-${enabled.join()}`} />
        </Scene>
        <div className="legend-chip">◆ green = global minimum · balls follow the real optimizer iterates · drag to orbit</div>
      </div>
    </div>
  );
}

function Outcome({ o, done }: { o: PathOutcome; done: boolean }) {
  if (!done) return <span className="muted">running…</span>;
  const tone = o === 'converged' ? 'green' : o === 'diverged' ? 'magenta' : o === 'oscillating' ? 'amber' : 'violet';
  return <span className={tone}>{o === 'running' ? 'still moving' : o}</span>;
}

function Racers({
  paths,
  surface,
  grid,
  onProgress,
  runKey,
}: {
  paths: { name: string; color: string; path: TrajectoryPoint[] }[];
  surface: Surface;
  grid: { min: number; max: number };
  onProgress: (p: number) => void;
  runKey: string;
}) {
  const t = useRef(0);
  const key = useRef(runKey);
  const balls = useRef<(THREE.Mesh | null)[]>([]);
  const [shown, setShown] = useState(0);
  const world = useMemo(() => paths.map((p) => p.path.map((q) => toWorld(surface, grid, q.x, q.y, q.f))), [paths, surface, grid]);
  useFrame((_, dt) => {
    if (key.current !== runKey) {
      key.current = runKey;
      t.current = 0;
    }
    const maxLen = Math.max(...paths.map((p) => p.path.length));
    if (t.current < maxLen - 1) t.current = Math.min(maxLen - 1, t.current + dt * 60);
    world.forEach((w, i) => {
      const b = balls.current[i];
      if (!b || !w.length) return;
      const k = Math.min(w.length - 1, t.current);
      const k0 = Math.floor(k);
      const k1 = Math.min(w.length - 1, k0 + 1);
      b.position.copy(w[k0]).lerp(w[k1], k - k0);
    });
    const f = Math.floor(t.current);
    if (f !== shown) {
      setShown(f);
      onProgress(t.current);
    }
  });
  return (
    <>
      {paths.map((p, i) => {
        const pts = world[i].slice(0, Math.max(2, Math.min(world[i].length, shown + 1)));
        return (
          <group key={p.name}>
            {pts.length >= 2 && <Line points={pts} color={p.color} lineWidth={2} transparent opacity={0.9} />}
            <mesh ref={(m) => (balls.current[i] = m)} position={world[i][0]}>
              <sphereGeometry args={[0.16, 24, 24]} />
              <meshBasicMaterial color={new THREE.Color(p.color).multiplyScalar(2.5)} toneMapped={false} />
            </mesh>
          </group>
        );
      })}
      {world[0] && (
        <Html position={world[0][0].clone().add(new THREE.Vector3(0, 0.5, 0))} center style={{ pointerEvents: 'none' }}>
          <div className="layer-label">
            <b>START</b>
          </div>
        </Html>
      )}
    </>
  );
}

function OptimizerInspector({ name, lr, beta, path, outcome, surface }: { name: OptimizerName; lr: number; beta: number; path: TrajectoryPoint[]; outcome: PathOutcome; surface: Surface }) {
  const last = path[path.length - 1];
  const first = path[0];
  return (
    <>
      <MicroSection title="Update rule">
        <MicroFormula tex={OPTIMIZER_INFO[name].tex} caption={OPTIMIZER_INFO[name].description} />
      </MicroSection>
      <MicroSection title="This run">
        <MicroValues
          values={[
            { label: 'Learning rate η', value: lr, digits: 5, tone: 'violet' },
            { label: 'β / momentum', value: beta, digits: 2, tone: 'violet' },
            { label: 'Steps taken', value: String(path.length - 1), tone: 'violet' },
            { label: 'Start f', value: first.f },
            { label: 'Final f', value: last.f },
            { label: 'Final position', value: `(${fmt(last.x, 3)}, ${fmt(last.y, 3)})`, tone: 'violet' },
            { label: 'Final ‖∇f‖', value: Math.hypot(last.gx, last.gy), tone: 'amber' },
            { label: 'Outcome', value: outcome, tone: outcome === 'converged' ? 'green' : 'magenta' },
          ]}
        />
      </MicroSection>
      <MicroSection title="Surface">
        <MicroFormula tex={surface.tex} />
        <MicroFormula tex={`\\nabla f = \\Big(\\tfrac{\\partial f}{\\partial x},\\tfrac{\\partial f}{\\partial y}\\Big)`} caption="The ball moves according to this analytic gradient at every step — nothing is pre-recorded." />
      </MicroSection>
    </>
  );
}
