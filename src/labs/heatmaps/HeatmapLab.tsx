import { useMemo, useState } from 'react';
import { inputAttribution } from '../../engine/analysis';
import { FEATURES } from '../../engine/datasets';
import { useMicroscope } from '../../state/microscope';
import { Button, Hint, Panel, Segmented, Stat } from '../../ui/controls';
import { Heatmap } from '../../ui/Heatmap';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { NeuronInspector, WeightInspector } from '../neural/Inspectors';
import { useTrainingLoop } from '../neural/NeuralLab';
import { useNeural } from '../neural/store';
import { getModel } from '../transformer/model';

const SAMPLES = 48;

export default function HeatmapLab() {
  useTrainingLoop();
  const version = useNeural((s) => s.version);
  const running = useNeural((s) => s.running);
  const setRunning = useNeural((s) => s.setRunning);
  const step = useNeural((s) => s.step);
  const trainer = useNeural((s) => s.trainer);
  const select = useNeural((s) => s.select);
  const setProbe = useNeural((s) => s.setProbe);
  const inspect = useMicroscope((s) => s.inspect);
  const [gradMode, setGradMode] = useState<'grad' | 'update'>('grad');
  const net = trainer.net;
  const features = trainer.opts.features;

  const samples = useMemo(() => {
    const pts = trainer.train.slice(0, SAMPLES);
    return [...pts].sort((a, b) => a.label - b.label);
  }, [trainer]);

  const derived = useMemo(() => {
    const hiddenCols: string[] = [];
    net.layers.forEach((l, li) => {
      for (let j = 0; j < l.outSize; j++) hiddenCols.push(li === net.layers.length - 1 ? 'ŷ' : `${li + 1}.${j + 1}`);
    });
    const acts = new Float64Array(samples.length * hiddenCols.length);
    const attr = new Float64Array(samples.length * features.length);
    const meanAbsAttr = new Float64Array(features.length);
    samples.forEach((p, r) => {
      const tr = net.forward(trainer.input(p));
      let c = 0;
      for (let l = 1; l < tr.a.length; l++) for (let j = 0; j < tr.a[l].length; j++) acts[r * hiddenCols.length + c++] = tr.a[l][j];
      const at = inputAttribution(net, tr);
      at.forEach((v, i) => {
        attr[r * features.length + i] = v;
        meanAbsAttr[i] += Math.abs(v) / samples.length;
      });
    });
    let offset = 0;
    const updates = net.layers.map((l) => {
      const u = trainer.lastUpdate.slice(offset, offset + l.W.length);
      offset += l.W.length + l.b.length;
      return u;
    });
    const gradNorms = net.layers.map((l) => Math.sqrt(l.dW.reduce((s, g) => s + g * g, 0) / l.dW.length));
    return { hiddenCols, acts, attr, meanAbsAttr, updates, gradNorms };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version, net, samples, trainer, features]);

  const featureLabels = features.map((f) => FEATURES[f].label);
  const srcLabels = (l: number) => (l === 0 ? featureLabels : Array.from({ length: net.layers[l].inSize }, (_, i) => `h${l}.${i + 1}`));
  const dstLabels = (l: number) => Array.from({ length: net.layers[l].outSize }, (_, j) => (l === net.layers.length - 1 ? 'ŷ' : `h${l + 1}.${j + 1}`));

  const pickWeight = (layer: number, to: number, from: number) => {
    select({ kind: 'weight', layer, from, to });
    inspect({ key: 'neural', kind: 'Connection inspector', title: `Weight w${to + 1},${from + 1} · layer ${layer + 1}`, body: <WeightInspector layer={layer} from={from} to={to} /> });
  };

  const maxGrad = Math.max(...derived.gradNorms, 1e-12);
  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Live network">
          <Hint>These matrices are the actual tensors of the network in Neural Core. Train it here and watch them change.</Hint>
          <div className="row gap">
            <Button variant="primary" onClick={() => setRunning(!running)}>
              {running ? '❚❚ Pause' : '▶ Train'}
            </Button>
            <Button onClick={() => step(25)}>+25 steps</Button>
          </div>
          <div className="row gap wrap">
            <Stat label="step" value={trainer.step} />
            <Stat label="train loss" value={trainer.latest.trainLoss.toFixed(4)} tone="cyan" />
            <Stat label="test acc" value={`${(trainer.latest.testAcc * 100).toFixed(1)}%`} tone="green" />
          </div>
        </Panel>
        <Panel title="Gradient magnitude by layer">
          <Hint>RMS of ∂L/∂W for the latest mini-batch. Shrinking bars toward the input signal vanishing gradients.</Hint>
          <div className="bars">
            {derived.gradNorms.map((g, i) => (
              <div key={i} className="bar-row">
                <span className="mono">W{i + 1}</span>
                <span className="bar">
                  <i className="amber-bar" style={{ width: `${(100 * g) / maxGrad}%`, left: 0 }} />
                </span>
                <b className="mono amber">{g.toExponential(2)}</b>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Feature importance">
          <Hint>Mean |gradient × input| over {samples.length} training points: how much each input feature moves the prediction.</Hint>
          <div className="bars">
            {featureLabels.map((f, i) => {
              const m = Math.max(...derived.meanAbsAttr, 1e-12);
              return (
                <div key={f} className="bar-row">
                  <span className="mono">{f}</span>
                  <span className="bar">
                    <i className="pos" style={{ width: `${(100 * derived.meanAbsAttr[i]) / m}%`, left: 0 }} />
                  </span>
                  <b className="mono cyan">{derived.meanAbsAttr[i].toFixed(3)}</b>
                </div>
              );
            })}
          </div>
        </Panel>
      </div>
      <div className="lab-stage padded">
        <div className="cards">
          {net.layers.map((l, li) => (
            <div className="card" key={`w${li}`}>
              <h4>
                Weight matrix W{li + 1} <span className="muted">({l.outSize}×{l.inSize})</span>
              </h4>
              <p className="sub">Row = destination neuron, column = source. Click a cell to inspect and edit that synapse.</p>
              <Heatmap data={l.W} rows={l.outSize} cols={l.inSize} rowLabels={dstLabels(li)} colLabels={srcLabels(li)} onCellClick={(r, c) => pickWeight(li, r, c)} maxSize={300} />
            </div>
          ))}
          {net.layers.map((l, li) => (
            <div className="card" key={`g${li}`}>
              <h4>
                {gradMode === 'grad' ? `Gradient ∂L/∂W${li + 1}` : `Last update ΔW${li + 1}`} <span className="muted">(latest mini-batch)</span>
              </h4>
              {li === 0 && (
                <Segmented
                  size="sm"
                  value={gradMode}
                  onChange={setGradMode}
                  options={[
                    { value: 'grad', label: 'Gradient' },
                    { value: 'update', label: 'Optimizer update' },
                  ]}
                />
              )}
              <Heatmap data={gradMode === 'grad' ? l.dW : derived.updates[li]} rows={l.outSize} cols={l.inSize} rowLabels={dstLabels(li)} colLabels={srcLabels(li)} onCellClick={(r, c) => pickWeight(li, r, c)} maxSize={300} />
            </div>
          ))}
          <div className="card wide">
            <h4>
              Activation matrix <span className="muted">({samples.length} training points × {derived.hiddenCols.length} neurons)</span>
            </h4>
            <p className="sub">Each row is one data point (class 0 on top, class 1 below), each column a neuron across all layers. Click a cell to send that point through the 3-D network and inspect the neuron.</p>
            <Heatmap
              data={derived.acts}
              rows={samples.length}
              cols={derived.hiddenCols.length}
              colLabels={derived.hiddenCols}
              rowLabels={samples.map((p) => `y=${p.label}`)}
              cell={Math.max(8, Math.min(22, Math.floor(760 / derived.hiddenCols.length)))}
              onCellClick={(r, c) => {
                const p = samples[r];
                setProbe({ x: p.x, y: p.y });
                let layer = 0;
                let idx = c;
                while (idx >= net.layers[layer].outSize) idx -= net.layers[layer++].outSize;
                select({ kind: 'neuron', layer, index: idx });
                inspect({ key: 'neural', kind: 'Neuron inspector', title: `Neuron ${idx + 1} · layer ${layer + 1}`, body: <NeuronInspector layer={layer} index={idx} /> });
              }}
            />
          </div>
          <div className="card">
            <h4>Attribution map (gradient × input)</h4>
            <p className="sub">Per data point, how each feature pushed the output up (cyan) or down (magenta).</p>
            <Heatmap data={derived.attr} rows={samples.length} cols={features.length} colLabels={featureLabels} cell={Math.max(10, Math.min(40, Math.floor(240 / features.length)))} />
          </div>
          <AttentionCard />
        </div>
      </div>
    </div>
  );
}

const SENTENCE = 'the cat sat on the mat because it was tired .';

function AttentionCard() {
  const inspect = useMicroscope((s) => s.inspect);
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const model = getModel();
  const tr = useMemo(() => model.run(SENTENCE), [model]);
  const h = tr.blocks[layer].heads[head];
  const T = tr.tokens.length;
  return (
    <div className="card wide">
      <h4>Token-to-token attention · transformer layer {layer + 1}, head {head + 1}</h4>
      <p className="sub">Row = query token, column = key token. Upper triangle is masked (a token cannot see the future). Open the Transformer Lab to explore every stage.</p>
      <div className="row gap wrap">
        <Segmented size="sm" value={String(layer)} onChange={(v) => setLayer(Number(v))} options={tr.blocks.map((_, i) => ({ value: String(i), label: `Layer ${i + 1}` }))} />
        <Segmented size="sm" value={String(head)} onChange={(v) => setHead(Number(v))} options={tr.blocks[0].heads.map((_, i) => ({ value: String(i), label: `Head ${i + 1}` }))} />
      </div>
      <Heatmap
        data={h.attn.data.map((v, k) => (k % T > Math.floor(k / T) ? NaN : v))}
        rows={T}
        cols={T}
        mode="sequential"
        range={1}
        rowLabels={tr.tokens}
        colLabels={tr.tokens}
        cell={30}
        onCellClick={(r, c, v) =>
          inspect({
            key: 'attn',
            kind: 'Attention weight',
            title: `“${tr.tokens[r]}” → “${tr.tokens[c]}”`,
            body: (
              <>
                <MicroSection title="Value">
                  <MicroValues
                    values={[
                      { label: 'Attention weight αᵢⱼ', value: Number.isFinite(v) ? v : 0 },
                      { label: 'Raw score qᵢ·kⱼ/√d', value: h.scores.data[r * T + c] },
                      { label: 'Query position', value: String(r), tone: 'violet' },
                      { label: 'Key position', value: String(c), tone: 'violet' },
                    ]}
                  />
                </MicroSection>
                <MicroSection title="Formula">
                  <MicroFormula tex="\alpha_{ij}=\frac{\exp(q_i\cdot k_j/\sqrt{d_k})}{\sum_{j'\le i}\exp(q_i\cdot k_{j'}/\sqrt{d_k})}" caption={c > r ? 'Masked: causal attention forbids looking at later tokens.' : `Fraction of “${tr.tokens[r]}”’s attention spent on “${tr.tokens[c]}”. Each row sums to 1.`} />
                </MicroSection>
              </>
            ),
          })
        }
        caption={`${T} tokens · hover for values, click to inspect`}
      />
    </div>
  );
}
