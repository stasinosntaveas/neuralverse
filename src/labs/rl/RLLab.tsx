import { Html, Line } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { ACTION_NAMES, ACTIONS, defaultWorld, QLearner, REWARDS, valueIteration } from '../../engine/rl';
import { useMicroscope } from '../../state/microscope';
import { PALETTE, sequential } from '../../ui/colors';
import { Button, Hint, Panel, Segmented, Slider, Stat } from '../../ui/controls';
import { LineChart } from '../../ui/LineChart';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';

const world = defaultWorld();
const TILE = 1.1;

export default function RLLab() {
  const [alpha, setAlpha] = useState(0.5);
  const [gamma, setGamma] = useState(0.95);
  const [epsilon, setEpsilon] = useState(0.2);
  const [speed, setSpeed] = useState(4);
  const [running, setRunning] = useState(true);
  const [view, setView] = useState<'q' | 'optimal'>('q');
  const [seed, setSeed] = useState(3);
  const agent = useMemo(() => new QLearner(world, { alpha: 0.5, gamma: 0.95, epsilon: 0.2, maxSteps: 200 }, seed), [seed]);
  const [, setVersion] = useState(0);
  useEffect(() => {
    agent.cfg.alpha = alpha;
    agent.cfg.gamma = gamma;
    agent.cfg.epsilon = epsilon;
  }, [agent, alpha, gamma, epsilon]);
  useEffect(() => {
    if (!running) return;
    let id = 0;
    const loop = () => {
      for (let i = 0; i < speed; i++) agent.tick();
      setVersion((v) => v + 1);
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [agent, running, speed]);
  const optimal = useMemo(() => valueIteration(world, gamma), [gamma]);
  const returns = agent.returns;
  const smooth = returns.map((_, i) => {
    const w = returns.slice(Math.max(0, i - 19), i + 1);
    return w.reduce((a, b) => a + b, 0) / w.length;
  });
  const path = agent.greedyPath();
  const reached = world.cells[path[path.length - 1]] === 'goal';

  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Q-learning agent">
          <div className="row gap">
            <Button variant="primary" onClick={() => setRunning(!running)}>
              {running ? '❚❚ Pause' : '▶ Run'}
            </Button>
            <Button onClick={() => agent.tick()}>Step</Button>
            <Button onClick={() => setSeed(seed + 1)}>↺ Reset</Button>
          </div>
          <Segmented
            size="sm"
            value={String(speed)}
            onChange={(v) => setSpeed(Number(v))}
            options={[
              { value: '1', label: '1×' },
              { value: '4', label: '4×' },
              { value: '40', label: '40×' },
              { value: '400', label: '400×' },
            ]}
          />
          <div className="formula-chip">
            <Tex tex="Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]" />
          </div>
          <Slider label="Learning rate α" value={alpha} min={0.01} max={1} step={0.01} onChange={setAlpha} />
          <Slider label="Discount γ" value={gamma} min={0.5} max={0.99} step={0.01} onChange={setGamma} />
          <Slider label="Exploration ε" value={epsilon} min={0} max={1} step={0.01} onChange={setEpsilon} hint="Probability of taking a random action" />
          <Hint>
            Rewards: goal +{REWARDS.goal}, pit {REWARDS.pit}, each step {REWARDS.step}, bumping a wall {REWARDS.bump}. With ε = 0 the agent only exploits what it knows; with ε = 1 it wanders randomly.
          </Hint>
        </Panel>
        <Panel title="Progress">
          <div className="row gap wrap">
            <Stat label="episodes" value={agent.episode} />
            <Stat label="last return" value={returns.length ? returns[returns.length - 1].toFixed(1) : '—'} tone="cyan" />
            <Stat label="greedy policy" value={reached ? 'reaches goal' : 'not yet'} tone={reached ? 'green' : 'magenta'} />
          </div>
          {returns.length > 1 && (
            <LineChart
              height={100}
              series={[
                { name: 'return', color: 'rgba(138,148,184,0.6)', values: returns },
                { name: 'avg(20)', color: PALETTE.cyan, values: smooth },
              ]}
            />
          )}
          <Segmented
            size="sm"
            value={view}
            onChange={setView}
            options={[
              { value: 'q', label: 'Learned max Q' },
              { value: 'optimal', label: 'Optimal V* (value iteration)' },
            ]}
          />
          <Hint>Tile height and colour show the state value. Arrows show the greedy action; the cyan line is the path the current policy would take.</Hint>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[0, 11, 9]} target={[0, 0, 0.5]} bloom={0.9}>
          <Board agent={agent} isQView={view === 'q'} values={view === 'q' ? Array.from({ length: world.cells.length }, (_, s) => agent.maxQ(s)) : Array.from(optimal)} path={path} />
        </Scene>
        <div className="legend-chip">◼ walls · red = pit (−10) · tiles: dark = low value, bright = high · cyan beacon = goal (+10) · click a tile to inspect its Q-values</div>
      </div>
    </div>
  );
}

function cellPos(s: number): THREE.Vector3 {
  const x = s % world.w;
  const y = Math.floor(s / world.w);
  return new THREE.Vector3((x - (world.w - 1) / 2) * TILE, 0, (y - (world.h - 1) / 2) * TILE);
}

function Board({ agent, values, path, isQView }: { agent: QLearner; values: number[]; path: number[]; isQView: boolean }) {
  const inspect = useMicroscope((s) => s.inspect);
  const agentRef = useRef<THREE.Mesh>(null);
  useFrame(() => {
    if (agentRef.current) agentRef.current.position.lerp(cellPos(agent.state).setY(0.55), 0.35);
  });
  const isKnown = (s: number) => agent.Q.slice(s * 4, s * 4 + 4).some((q) => q !== 0);
  // In the learned view, states never updated carry no information yet: keep them dark and out of the colour scale.
  const informative = (s: number) => (world.cells[s] === 'empty' || world.cells[s] === 'start') && (!isQView || isKnown(s));
  const open_ = values.filter((_, s) => informative(s));
  const vmin = open_.length ? Math.min(...open_) : 0;
  const vmax = open_.length ? Math.max(...open_) : 1;
  const norm = (v: number) => (vmax - vmin < 1e-9 ? 0 : (v - vmin) / (vmax - vmin));
  const open = (s: number) => {
    const q = Array.from(agent.Q.slice(s * 4, s * 4 + 4));
    inspect({
      key: `rl-${s}`,
      kind: 'State inspector',
      title: `State (${s % world.w}, ${Math.floor(s / world.w)}) · ${world.cells[s]}`,
      body: <StateInspector agent={agent} s={s} q={q} />,
    });
  };
  return (
    <group>
      {world.cells.map((c, s) => {
        const p = cellPos(s);
        if (c === 'wall')
          return (
            <mesh key={s} position={[p.x, 0.45, p.z]}>
              <boxGeometry args={[TILE * 0.96, 0.9, TILE * 0.96]} />
              <meshStandardMaterial color="#141a3a" emissive="#2a3570" emissiveIntensity={0.4} roughness={0.3} metalness={0.6} />
            </mesh>
          );
        const v = values[s];
        const info = informative(s);
        const col = c === 'pit' ? new THREE.Color(2.6, 0.25, 0.35) : c === 'goal' ? new THREE.Color(0.3, 2.6, 3) : !info ? new THREE.Color(0.06, 0.07, 0.14) : (() => {
          const d = sequential(0.1 + 0.8 * norm(v));
          return new THREE.Color(d[0] / 255, d[1] / 255, d[2] / 255);
        })();
        const h = c === 'pit' || c === 'goal' || !info ? 0.06 : 0.06 + norm(v) * 0.6;
        const g = agent.greedy(s);
        const known = isKnown(s);
        return (
          <group key={s}>
            <mesh
              position={[p.x, h / 2, p.z]}
              onClick={(e) => {
                e.stopPropagation();
                open(s);
              }}
              onPointerOver={() => (document.body.style.cursor = 'pointer')}
              onPointerOut={() => (document.body.style.cursor = '')}
            >
              <boxGeometry args={[TILE * 0.92, h, TILE * 0.92]} />
              <meshStandardMaterial color="#0b0e22" emissive={col} emissiveIntensity={c === 'empty' || c === 'start' ? 0.55 : 1} toneMapped={false} />
            </mesh>
            {(c === 'empty' || c === 'start') && known && (
              <mesh position={[p.x + ACTIONS[g][0] * 0.22, h + 0.05, p.z + ACTIONS[g][1] * 0.22]} quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(ACTIONS[g][0], 0, ACTIONS[g][1]))}>
                <coneGeometry args={[0.1, 0.32, 12]} />
                <meshBasicMaterial color={[2.2, 2.2, 2.6]} toneMapped={false} />
              </mesh>
            )}
            {c === 'goal' && (
              <mesh position={[p.x, 1.4, p.z]}>
                <cylinderGeometry args={[0.05, 0.25, 2.6, 16, 1, true]} />
                <meshBasicMaterial color={[0.3, 2.5, 3]} transparent opacity={0.35} toneMapped={false} side={THREE.DoubleSide} />
              </mesh>
            )}
          </group>
        );
      })}
      {path.length > 1 && <Line points={path.map((s) => cellPos(s).setY(0.75))} color="#22e4ff" lineWidth={3} />}
      <mesh ref={agentRef} position={cellPos(agent.state).setY(0.55)}>
        <sphereGeometry args={[0.24, 32, 32]} />
        <meshBasicMaterial color={[3, 2.2, 0.6]} toneMapped={false} />
      </mesh>
      <Html position={cellPos(world.start).setY(1.2)} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>START</b>
        </div>
      </Html>
    </group>
  );
}

function StateInspector({ agent, s, q }: { agent: QLearner; s: number; q: number[] }) {
  const best = q.indexOf(Math.max(...q));
  return (
    <>
      <MicroSection title="Q-values (expected discounted return)">
        <MicroValues values={q.map((v, a) => ({ label: `Q(s, ${ACTION_NAMES[a]})${a === best ? '  ← greedy' : ''}`, value: v }))} />
      </MicroSection>
      <MicroSection title="Visits">
        <MicroValues values={[{ label: 'Times the agent entered this state', value: String(agent.visits[s]), tone: 'violet' }]} />
      </MicroSection>
      <MicroSection title="Bellman optimality">
        <MicroFormula tex="Q^*(s,a)=\mathbb{E}\big[r+\gamma\max_{a'}Q^*(s',a')\big]" caption="Q-learning nudges each Q(s, a) toward this target every time the agent takes action a in state s." />
      </MicroSection>
    </>
  );
}
