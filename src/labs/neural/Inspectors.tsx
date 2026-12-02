import { ACTIVATIONS } from '../../engine/activations';
import { ablationEffect, activationOptions, outputSensitivity } from '../../engine/analysis';
import { FEATURES } from '../../engine/datasets';
import { OPTIMIZER_INFO } from '../../engine/optimizers';
import { fmt } from '../../ui/colors';
import { Button, Select, Slider } from '../../ui/controls';
import { FunctionPlot } from '../../ui/FunctionPlot';
import { MicroFormula, MicroSection, MicroSteps, MicroValues } from '../../ui/Microscope';
import { useNeural } from './store';

function useLive() {
  useNeural((s) => s.version);
  useNeural((s) => s.probe);
  return useNeural.getState();
}

function flatIndex(layerIdx: number, to: number, from: number): number {
  const net = useNeural.getState().trainer.net;
  let o = 0;
  for (let l = 0; l < layerIdx; l++) o += net.layers[l].W.length + net.layers[l].b.length;
  return o + to * net.layers[layerIdx].inSize + from;
}

export function WeightInspector({ layer, from, to }: { layer: number; from: number; to: number }) {
  const s = useLive();
  const net = s.trainer.net;
  const L = net.layers[layer];
  if (!L || to >= L.outSize || from >= L.inSize) return <p className="muted">This connection no longer exists.</p>;
  const w = L.W[to * L.inSize + from];
  const x = s.trainer.input(s.probe);
  const tr = net.forward(x);
  const aIn = tr.a[layer][from];
  const sens = outputSensitivity(net, tr);
  const dy = sens[layer][to] * aIn; // ∂ŷ/∂w
  const grad = L.dW[to * L.inSize + from];
  const upd = s.trainer.lastUpdate[flatIndex(layer, to, from)] ?? 0;
  const srcName = layer === 0 ? `input ${FEATURES[s.config.features[from]].label}` : `neuron ${from + 1} of hidden layer ${layer}`;
  const dstName = layer === net.layers.length - 1 ? 'the output neuron' : `neuron ${to + 1} of hidden layer ${layer + 1}`;
  return (
    <>
      <MicroSection title="Synaptic weight (editable)">
        <Slider label="w" value={w} min={-4} max={4} step={0.001} format={(v) => fmt(v)} onChange={(v) => s.setWeight(layer, to, from, v)} />
        <div className="row gap">
          <Button onClick={() => s.setWeight(layer, to, from, 0)}>Set to 0</Button>
          <Button onClick={() => s.setWeight(layer, to, from, -w)}>Flip sign</Button>
        </div>
      </MicroSection>
      <MicroSection title="Live values (probe input)">
        <MicroValues
          values={[
            { label: 'Layer', value: `${layer + 1} → ${layer + 2}`, tone: 'violet' },
            { label: 'Source', value: srcName, tone: 'violet' },
            { label: 'Destination', value: dstName, tone: 'violet' },
            { label: 'Input activation aᵢ', value: aIn },
            { label: 'Weighted signal w·aᵢ', value: w * aIn },
            { label: 'Destination z_j', value: tr.z[layer][to] },
            { label: '∂ŷ/∂w (effect on prediction)', value: dy, tone: 'amber' },
            { label: '∂L/∂w (last mini-batch)', value: grad, tone: 'amber' },
            { label: 'Last update Δw', value: upd, digits: 6 },
          ]}
        />
      </MicroSection>
      <MicroSection title="Mathematical operation">
        <MicroFormula tex="z_j=\sum_i w_{ij}\,a_i+b_j" caption="The connection multiplies the incoming activation by its weight before it joins the destination neuron’s weighted sum." />
        <MicroFormula tex={`\\Delta w = ${OPTIMIZER_INFO[s.config.optimizer].tex.replace(/\\theta/g, 'w')}`} caption={`Training rule (${OPTIMIZER_INFO[s.config.optimizer].label}). ∂L/∂w = δ_j · a_i, where δ_j is the error signal arriving at the destination.`} />
      </MicroSection>
      <MicroSection title="Step by step">
        <MicroSteps
          steps={[
            <>Source emits a = {fmt(aIn, 3)}.</>,
            <>Multiply by w = {fmt(w, 3)} → contributes {fmt(w * aIn, 3)} to z.</>,
            <>Destination sums all contributions + bias: z = {fmt(tr.z[layer][to], 3)}.</>,
            <>Nudging w by +0.1 would change ŷ by ≈ {fmt(0.1 * dy, 4)}.</>,
          ]}
        />
      </MicroSection>
    </>
  );
}

export function NeuronInspector({ layer, index }: { layer: number; index: number }) {
  const s = useLive();
  const net = s.trainer.net;
  const x = s.trainer.input(s.probe);
  const tr = net.forward(x);
  if (layer === -1) {
    const f = s.config.features[index];
    if (!f) return <p className="muted">This input no longer exists.</p>;
    return (
      <>
        <MicroSection title="Input feature">
          <MicroFormula tex={`a^{(0)}_{${index + 1}} = ${FEATURES[f].tex}`} caption="Input neurons do no computation — they hold a feature of the data point." />
          <MicroValues values={[{ label: 'Value at probe', value: tr.a[0][index] }, { label: 'Probe point', value: `(${s.probe.x.toFixed(2)}, ${s.probe.y.toFixed(2)})`, tone: 'violet' }]} />
        </MicroSection>
        <MicroSection title="Outgoing weights">
          <WeightList values={Array.from({ length: net.layers[0].outSize }, (_, j) => net.layers[0].W[j * net.inputSize + index])} label={(j) => `→ h₁,${j + 1}`} onPick={(j) => s.select({ kind: 'weight', layer: 0, from: index, to: j })} />
        </MicroSection>
      </>
    );
  }
  const L = net.layers[layer];
  if (!L || index >= L.outSize) return <p className="muted">This neuron no longer exists.</p>;
  const act = ACTIVATIONS[L.activation];
  const z = tr.z[layer][index];
  const a = tr.a[layer + 1][index];
  const sens = outputSensitivity(net, tr)[layer][index];
  const abl = ablationEffect(net, x, layer, index);
  const isOut = layer === net.layers.length - 1;
  // Dead-neuron check over the training set.
  let active = 0;
  const n = Math.min(120, s.trainer.train.length);
  for (let k = 0; k < n; k++) if (Math.abs(net.forward(s.trainer.input(s.trainer.train[k])).a[layer + 1][index]) > 1e-6) active++;
  return (
    <>
      <MicroSection title="What it does">
        <p className="micro-text">
          {isOut ? 'The output neuron turns the last hidden layer into a probability for class 1. ' : `Hidden neuron ${index + 1} of layer ${layer + 1}. `}
          {act.description}
        </p>
        <FunctionPlot f={act.f} df={act.df} marker={z} height={110} />
      </MicroSection>
      <MicroSection title="Formula">
        <MicroFormula tex="a = f\Big(\textstyle\sum_i w_i a_i + b\Big)" caption={`f is ${act.label}:`} />
        <MicroFormula tex={act.tex} />
      </MicroSection>
      <MicroSection title="Live values (probe input)">
        <MicroValues
          values={[
            { label: 'Pre-activation z', value: z },
            { label: `Activation a = f(z)`, value: a },
            { label: "Local slope f'(z)", value: act.df(z), tone: 'violet' },
            { label: '∂ŷ/∂z (influence on output)', value: sens, tone: 'amber' },
            { label: 'Active on training points', value: `${Math.round((100 * active) / n)}%`, tone: active === 0 ? 'magenta' : 'green' },
            { label: 'Output if ablated', value: `${abl.before.toFixed(3)} → ${abl.after.toFixed(3)}`, tone: 'violet' },
          ]}
        />
        {active === 0 && <p className="warn">This neuron is dead: it outputs 0 for every training point, so it receives no gradient and can never recover.</p>}
      </MicroSection>
      <MicroSection title="Edit">
        <Slider label="Bias b" value={L.b[index]} min={-4} max={4} step={0.001} format={(v) => fmt(v)} onChange={(v) => s.setBias(layer, index, v)} />
        <Select label="Layer activation" value={L.activation} options={activationOptions} onChange={(v) => s.setLayerActivation(layer, v)} />
        {!isOut && (
          <Button variant={L.ablated[index] ? 'danger' : 'ghost'} onClick={() => s.toggleAblate(layer, index)}>
            {L.ablated[index] ? 'Restore neuron' : 'Ablate neuron (force a = 0)'}
          </Button>
        )}
      </MicroSection>
      <MicroSection title="Incoming weights">
        <WeightList values={Array.from(L.W.subarray(index * L.inSize, (index + 1) * L.inSize))} label={(i) => (layer === 0 ? FEATURES[s.config.features[i]].label : `h${layer},${i + 1}`)} onPick={(i) => s.select({ kind: 'weight', layer, from: i, to: index })} />
      </MicroSection>
    </>
  );
}

function WeightList({ values, label, onPick }: { values: number[]; label: (i: number) => string; onPick: (i: number) => void }) {
  const m = Math.max(1e-6, ...values.map(Math.abs));
  return (
    <ul className="weight-list">
      {values.map((v, i) => (
        <li key={i} onClick={() => onPick(i)}>
          <span>{label(i)}</span>
          <span className="bar">
            <i style={{ width: `${(50 * Math.abs(v)) / m}%`, left: v >= 0 ? '50%' : `${50 - (50 * Math.abs(v)) / m}%` }} className={v >= 0 ? 'pos' : 'neg'} />
          </span>
          <b className={v >= 0 ? 'cyan' : 'magenta'}>{fmt(v, 3)}</b>
        </li>
      ))}
    </ul>
  );
}
