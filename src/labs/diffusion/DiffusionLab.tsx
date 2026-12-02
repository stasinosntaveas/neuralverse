import { Html } from '@react-three/drei';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { logDensity, makeSchedule, meanNearestDistance, MIXTURES, sampleForward, sampleReverse, score, type DiffusionRun, type Mixture, type MixtureName, type ScheduleName } from '../../engine/diffusion';
import { useMicroscope } from '../../state/microscope';
import { PALETTE, sequential } from '../../ui/colors';
import { Button, Hint, Panel, Segmented, Select, Slider, Stat } from '../../ui/controls';
import { LineChart } from '../../ui/LineChart';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';

const SCALE = 1.6;
const HEIGHT = 7;
const TRAILS = 140;

export default function DiffusionLab() {
  const [mixName, setMixName] = useState<MixtureName>('spiral');
  const [schedule, setSchedule] = useState<ScheduleName>('cosine');
  const [T, setT] = useState(100);
  const [method, setMethod] = useState<'ddpm' | 'ddim'>('ddpm');
  const [direction, setDirection] = useState<'reverse' | 'forward'>('reverse');
  const [n, setN] = useState(1500);
  const [seed, setSeed] = useState(1);
  const mix = useMemo(() => MIXTURES[mixName].make(), [mixName]);
  const run = useMemo(
    () => (direction === 'reverse' ? sampleReverse(mix, n, T, schedule, method, seed) : sampleForward(mix, n, T, schedule, seed)),
    [mix, n, T, schedule, method, direction, seed],
  );
  const [t, setTStep] = useState(direction === 'reverse' ? T : 0);
  const [playing, setPlaying] = useState(true);
  useEffect(() => {
    setTStep(direction === 'reverse' ? T : 0);
    setPlaying(true);
  }, [run, direction, T]);
  const sched = useMemo(() => makeSchedule(schedule, T), [schedule, T]);
  const quality = useMemo(() => meanNearestDistance(mix, run.frames[t]), [mix, run, t]);

  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Diffusion process">
          <Segmented
            value={direction}
            onChange={setDirection}
            options={[
              { value: 'reverse', label: 'Generate' },
              { value: 'forward', label: 'Destroy' },
            ]}
          />
          <Select<MixtureName> label="Data distribution" value={mixName} options={(Object.keys(MIXTURES) as MixtureName[]).map((m) => ({ value: m, label: MIXTURES[m].label }))} onChange={setMixName} />
          <Select<ScheduleName> label="Noise schedule" value={schedule} options={[{ value: 'cosine', label: 'Cosine (Nichol & Dhariwal)' }, { value: 'linear', label: 'Linear (Ho et al.)' }]} onChange={setSchedule} />
          {direction === 'reverse' && (
            <Segmented
              size="sm"
              value={method}
              onChange={setMethod}
              options={[
                { value: 'ddpm', label: 'DDPM (stochastic)' },
                { value: 'ddim', label: 'DDIM (deterministic)' },
              ]}
            />
          )}
          <Slider label="Denoising steps T" value={T} min={5} max={250} step={1} format={(v) => String(Math.round(v))} onChange={(v) => setT(Math.round(v))} />
          <Slider label="Particles" value={n} min={200} max={4000} step={100} format={(v) => String(Math.round(v))} onChange={(v) => setN(Math.round(v))} />
          <div className="row gap">
            <Button variant="primary" onClick={() => setPlaying(!playing)}>
              {playing ? '❚❚ Pause' : '▶ Play'}
            </Button>
            <Button onClick={() => setSeed(seed + 1)}>New noise</Button>
          </div>
          <Slider label="Timestep t" value={t} min={0} max={T} step={1} format={(v) => `${Math.round(v)} / ${T}`} onChange={(v) => {
            setPlaying(false);
            setTStep(Math.round(v));
          }} />
        </Panel>
        <Panel title="What you are seeing">
          <div className="formula-chip">
            <Tex tex={direction === 'reverse' ? (method === 'ddpm' ? 'x_{t-1}=\\tfrac{1}{\\sqrt{\\alpha_t}}\\Big(x_t-\\tfrac{\\beta_t}{\\sqrt{1-\\bar\\alpha_t}}\\hat\\epsilon\\Big)+\\sigma_t z' : 'x_{t-1}=\\sqrt{\\bar\\alpha_{t-1}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{t-1}}\\,\\hat\\epsilon') : 'x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\epsilon'} />
          </div>
          <Hint>
            {direction === 'reverse'
              ? 'Each particle starts as pure Gaussian noise and is denoised step by step. The noise predictor ε̂ = −√(1−ᾱₜ)·∇log qₜ(x) is computed exactly: for a Gaussian-mixture dataset the noised distribution is known in closed form, so this is the ideal denoiser a diffusion network is trained to approximate.'
              : 'The forward process mixes each data point with Gaussian noise until nothing of the structure is left. A diffusion model learns to run this film backwards.'}
          </Hint>
          <div className="row gap wrap">
            <Stat label="ᾱₜ (signal kept)" value={run.alphaBar[t].toFixed(3)} tone="cyan" />
            <Stat label="dist. to data" value={quality.toFixed(3)} tone={quality < 0.2 ? 'green' : 'magenta'} />
          </div>
          <LineChart
            height={100}
            series={[
              { name: 'ᾱₜ', color: PALETTE.cyan, values: Array.from(sched.alphaBar) },
              { name: '1 − ᾱₜ (noise)', color: PALETTE.magenta, values: Array.from(sched.alphaBar, (a) => 1 - a) },
            ]}
            markers={[{ x: t, color: '#ffffff' }]}
          />
          <Hint>The vertical axis of the 3-D view is time: noise at the top, data at the bottom. Click a particle to inspect it.</Hint>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[10, 7, 13]} target={[0, 3, 0]} bloom={1.1}>
          <DiffusionScene run={run} t={t} mix={mix} playing={playing} direction={direction} onStep={setTStep} onDone={() => setPlaying(false)} />
        </Scene>
        <div className="legend-chip">height = timestep · bright plane = current step with the true density qₜ(x) · lines = particle trajectories</div>
      </div>
    </div>
  );
}

function DiffusionScene({ run, t, mix, playing, direction, onStep, onDone }: { run: DiffusionRun; t: number; mix: Mixture; playing: boolean; direction: 'reverse' | 'forward'; onStep: (t: number) => void; onDone: () => void }) {
  const T = run.T;
  const n = run.frames[0].length / 2;
  const inspect = useMicroscope((s) => s.inspect);
  const acc = useRef(0);
  const live = useRef({ t, playing });
  live.current = { t, playing };
  useFrame((_, dt) => {
    if (!live.current.playing) return;
    acc.current += dt * Math.max(12, T / 4);
    if (acc.current < 1) return;
    const k = Math.floor(acc.current);
    acc.current -= k;
    const next = direction === 'reverse' ? Math.max(0, live.current.t - k) : Math.min(T, live.current.t + k);
    onStep(next);
    if (next === 0 || next === T) onDone();
  });
  const h = (step: number) => (step / T) * HEIGHT;

  const points = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    return g;
  }, [n]);
  useEffect(() => {
    const pos = points.attributes.position as THREE.BufferAttribute;
    const f = run.frames[t];
    for (let i = 0; i < n; i++) pos.setXYZ(i, f[2 * i] * SCALE, h(t), -f[2 * i + 1] * SCALE);
    pos.needsUpdate = true;
    points.computeBoundingSphere();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, run, t, n]);

  const trails = useMemo(() => {
    const m = Math.min(TRAILS, n);
    const pos = new Float32Array(m * T * 2 * 3);
    const col = new Float32Array(m * T * 2 * 3);
    let o = 0;
    // Ordered by time so a draw range can reveal the trajectories progressively.
    for (let s = 0; s < T; s++) {
      for (let i = 0; i < m; i++) {
        for (const ss of [s, s + 1]) {
          const f = run.frames[ss];
          pos.set([f[2 * i] * SCALE, h(ss), -f[2 * i + 1] * SCALE], o * 3);
          const c = sequential(0.25 + 0.75 * (1 - ss / T));
          col.set([(c[0] / 255) * 0.6, (c[1] / 255) * 0.6, (c[2] / 255) * 0.6], o * 3);
          o++;
        }
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    return { g, m };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run, n, T]);
  useEffect(() => {
    const per = trails.m * 2;
    if (direction === 'reverse') trails.g.setDrawRange(t * per, (T - t) * per);
    else trails.g.setDrawRange(0, t * per);
  }, [trails, t, T, direction]);

  const G = 72;
  const density = useMemo(() => {
    const tex = new THREE.DataTexture(new Uint8Array(G * G * 4), G, G, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }, []);
  useEffect(() => {
    const ab = run.alphaBar[t];
    const data = density.image.data as Uint8Array;
    const vals = new Float64Array(G * G);
    let mx = -Infinity;
    for (let r = 0; r < G; r++)
      for (let c = 0; c < G; c++) {
        const x = (-4.2 + (8.4 * c) / (G - 1)) / SCALE;
        const y = (-4.2 + (8.4 * r) / (G - 1)) / SCALE;
        const v = logDensity(mix, x, y, ab);
        vals[r * G + c] = v;
        mx = Math.max(mx, v);
      }
    for (let k = 0; k < G * G; k++) {
      const p = Math.exp(vals[k] - mx);
      const c = sequential(Math.pow(p, 0.6));
      data.set([c[0], c[1], c[2], Math.round(40 + 200 * Math.pow(p, 0.5))], k * 4);
    }
    density.needsUpdate = true;
  }, [density, mix, run, t]);

  const pick = (e: ThreeEvent<PointerEvent>) => {
    if (e.index === undefined) return;
    e.stopPropagation();
    const i = e.index;
    const f = run.frames[t];
    const x = f[2 * i];
    const y = f[2 * i + 1];
    const ab = run.alphaBar[t];
    const [sx, sy] = score(mix, x, y, ab);
    const s1 = Math.sqrt(1 - ab);
    inspect({
      key: 'particle',
      kind: 'Particle inspector',
      title: `Particle #${i} at t = ${t}`,
      body: (
        <>
          <MicroSection title="State">
            <MicroValues
              values={[
                { label: 'Position xₜ', value: `(${x.toFixed(3)}, ${y.toFixed(3)})`, tone: 'violet' },
                { label: 'ᾱₜ', value: ab },
                { label: 'Score ∇log qₜ (x)', value: sx },
                { label: 'Score ∇log qₜ (y)', value: sy },
                { label: 'Predicted noise ε̂ (x)', value: -s1 * sx, tone: 'amber' },
                { label: 'Predicted noise ε̂ (y)', value: -s1 * sy, tone: 'amber' },
                { label: 'Predicted clean x̂₀', value: `(${((x + (1 - ab) * sx) / Math.sqrt(ab || 1e-9)).toFixed(3)}, ${((y + (1 - ab) * sy) / Math.sqrt(ab || 1e-9)).toFixed(3)})`, tone: 'green' },
              ]}
            />
          </MicroSection>
          <MicroSection title="Why it moves">
            <MicroFormula tex="\hat\epsilon_\theta(x_t,t)=-\sqrt{1-\bar\alpha_t}\,\nabla_x\log q_t(x)" caption="The score points toward higher data density. Denoising steps follow it, plus fresh noise in DDPM." />
            <MicroFormula tex="\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}" caption="Tweedie’s formula: the model’s best guess of the clean sample." />
          </MicroSection>
        </>
      ),
    });
  };

  return (
    <group>
      <lineSegments geometry={trails.g} raycast={() => null}>
        <lineBasicMaterial vertexColors transparent opacity={0.35} depthWrite={false} />
      </lineSegments>
      <points geometry={points} onClick={pick}>
        <pointsMaterial size={0.07} color={[0.6, 2.6, 3.2]} toneMapped={false} sizeAttenuation />
      </points>
      <mesh position={[0, h(t) - 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={() => null}>
        <planeGeometry args={[8.4, 8.4]} />
        <meshBasicMaterial map={density} transparent opacity={0.75} depthWrite={false} side={THREE.DoubleSide} toneMapped={false} />
      </mesh>
      <gridHelper args={[8.4, 12, '#2a3570', '#121835']} position={[0, 0, 0]} />
      <Html position={[-4.6, HEIGHT, 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>t = T</b>
          <span>pure noise</span>
        </div>
      </Html>
      <Html position={[-4.6, 0, 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>t = 0</b>
          <span>data</span>
        </div>
      </Html>
      <Html position={[4.6, h(t), 0]} center style={{ pointerEvents: 'none' }}>
        <div className="layer-label">
          <b>t = {t}</b>
        </div>
      </Html>
    </group>
  );
}
