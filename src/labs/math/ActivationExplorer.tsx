import { Html } from '@react-three/drei';
import { useMemo, useState } from 'react';
import { ACTIVATIONS, ACTIVATION_NAMES, type ActivationName } from '../../engine/activations';
import { Hint, Panel, Slider } from '../../ui/controls';
import { FunctionPlot } from '../../ui/FunctionPlot';
import { HeightField } from '../../ui/HeightField';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';

const N = 61;

/** One neuron a = f(w₁x₁ + w₂x₂ + b) as a live 3-D surface over its inputs. */
export default function ActivationExplorer() {
  const [name, setName] = useState<ActivationName>('tanh');
  const [w1, setW1] = useState(1.5);
  const [w2, setW2] = useState(-0.8);
  const [b, setB] = useState(0.2);
  const act = ACTIVATIONS[name];
  const field = useMemo(() => {
    const heights = new Float32Array(N * N);
    let min = Infinity;
    let max = -Infinity;
    for (let r = 0; r < N; r++)
      for (let c = 0; c < N; c++) {
        const x1 = -2 + (4 * c) / (N - 1);
        const x2 = -2 + (4 * r) / (N - 1);
        const v = act.f(w1 * x1 + w2 * x2 + b);
        heights[r * N + c] = v;
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
    if (max - min < 1e-6) max = min + 1;
    return { heights, min, max };
  }, [act, w1, w2, b]);
  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Activation function">
          <div className="chips">
            {ACTIVATION_NAMES.map((a) => (
              <button key={a} className={`chip ${a === name ? 'on' : ''}`} onClick={() => setName(a)}>
                {ACTIVATIONS[a].label}
              </button>
            ))}
          </div>
          <div className="formula-chip">
            <Tex tex={act.tex} />
          </div>
          <Hint>{act.description}</Hint>
          <FunctionPlot f={act.f} df={act.df} marker={b} />
          <Hint>Amber dashed = derivative f′(z). Where it is ≈ 0 the neuron saturates and gradients vanish.</Hint>
        </Panel>
        <Panel title="Neuron parameters">
          <div className="formula-chip">
            <Tex tex={`a=${act.label === 'Linear' ? '' : '\\,f'}(${w1.toFixed(2)}x_1 ${w2 >= 0 ? '+' : ''}${w2.toFixed(2)}x_2 ${b >= 0 ? '+' : ''}${b.toFixed(2)})`} />
          </div>
          <Slider label="w₁" value={w1} min={-4} max={4} step={0.01} onChange={setW1} />
          <Slider label="w₂" value={w2} min={-4} max={4} step={0.01} onChange={setW2} />
          <Slider label="b" value={b} min={-4} max={4} step={0.01} onChange={setB} />
          <Hint>The weights set the direction and steepness of the ramp; the bias slides it. Every hidden neuron in Neural Core is one of these surfaces.</Hint>
        </Panel>
        <Panel title="All activations">
          <div className="mini-grid">
            {ACTIVATION_NAMES.map((a) => (
              <button key={a} className={`mini ${a === name ? 'on' : ''}`} onClick={() => setName(a)}>
                <FunctionPlot f={ACTIVATIONS[a].f} df={ACTIVATIONS[a].df} height={70} range={3} />
                <span>{ACTIVATIONS[a].label}</span>
              </button>
            ))}
          </div>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[8, 7, 10]} target={[0, 1, 0]}>
          <HeightField heights={field.heights} n={N} min={field.min} max={field.max} size={10} height={4} />
          <Html position={[5.4, 0, 0]} center style={{ pointerEvents: 'none' }}>
            <div className="layer-label">
              <b>x₁ →</b>
            </div>
          </Html>
          <Html position={[0, 0, -5.4]} center style={{ pointerEvents: 'none' }}>
            <div className="layer-label">
              <b>x₂ →</b>
            </div>
          </Html>
          <Html position={[-5.2, 4.2, -5.2]} center style={{ pointerEvents: 'none' }}>
            <div className="layer-label">
              <b>a = {field.max.toFixed(2)}</b>
            </div>
          </Html>
        </Scene>
        <div className="legend-chip">surface height = neuron output over x₁, x₂ ∈ [−2, 2]</div>
      </div>
    </div>
  );
}
