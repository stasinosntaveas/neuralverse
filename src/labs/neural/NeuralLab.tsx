import { useEffect, useRef, useState } from 'react';
import { activationOptions } from '../../engine/analysis';
import { DATASET_INFO, FEATURES, FEATURE_NAMES, type DatasetName } from '../../engine/datasets';
import { LOSS_TEX } from '../../engine/mlp';
import { OPTIMIZER_INFO, type OptimizerName } from '../../engine/optimizers';
import { useMicroscope } from '../../state/microscope';
import { PALETTE } from '../../ui/colors';
import { Button, Hint, Panel, Segmented, Select, Slider, Stat, Toggle } from '../../ui/controls';
import { LineChart } from '../../ui/LineChart';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';
import { DecisionCanvas } from './DecisionCanvas';
import { DecisionSurface } from './DecisionSurface';
import { NeuronInspector, WeightInspector } from './Inspectors';
import { NetworkScene } from './NetworkScene';
import { PRESETS, useNeural } from './store';

/** Drives training from requestAnimationFrame while running. */
export function useTrainingLoop() {
  const running = useNeural((s) => s.running);
  useEffect(() => {
    if (!running) return;
    let id = 0;
    const tick = () => {
      const s = useNeural.getState();
      if (!s.running) return;
      s.step(s.stepsPerFrame);
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [running]);
}

/** Mirrors the lab's selection into the AI Microscope. */
function useSelectionInspector() {
  const selection = useNeural((s) => s.selection);
  const inspect = useMicroscope((s) => s.inspect);
  useEffect(() => {
    if (!selection) return;
    if (selection.kind === 'weight') {
      const { layer, from, to } = selection;
      inspect({ key: 'neural', kind: 'Connection inspector', title: `Weight w${to + 1},${from + 1} · layer ${layer + 1}`, body: <WeightInspector layer={layer} from={from} to={to} /> });
    } else {
      const { layer, index } = selection;
      const n = useNeural.getState().trainer.net;
      const title = layer === -1 ? `Input feature ${index + 1}` : layer === n.layers.length - 1 ? 'Output neuron' : `Neuron ${index + 1} · hidden layer ${layer + 1}`;
      inspect({ key: 'neural', kind: 'Neuron inspector', title, body: <NeuronInspector layer={layer} index={index} /> });
    }
  }, [selection, inspect]);
  useEffect(
    () =>
      useMicroscope.subscribe((s, prev) => {
        if (prev.item?.key === 'neural' && s.item?.key !== 'neural') useNeural.getState().select(null);
      }),
    [],
  );
}

export default function NeuralLab() {
  useTrainingLoop();
  useSelectionInspector();
  const [view, setView] = useState<'network' | 'surface'>('network');
  const select = useNeural((s) => s.select);
  return (
    <div className="lab">
      <div className="lab-side">
        <PresetPanel />
        <DataPanel />
        <ArchitecturePanel />
        <TrainingPanel />
        <ExperimentPanel />
      </div>
      <div className="lab-stage">
        <Scene camera={view === 'network' ? [0, 0.5, 17] : [7, 7, 9]} onMissed={() => select(null)} key={view}>
          {view === 'network' ? <NetworkScene /> : <DecisionSurface />}
        </Scene>
        <Toolbar view={view} setView={setView} />
        <BottomDock />
        <Legend view={view} />
      </div>
    </div>
  );
}

function Toolbar({ view, setView }: { view: 'network' | 'surface'; setView: (v: 'network' | 'surface') => void }) {
  const running = useNeural((s) => s.running);
  const setRunning = useNeural((s) => s.setRunning);
  const step = useNeural((s) => s.step);
  const rebuild = useNeural((s) => s.rebuild);
  const speed = useNeural((s) => s.stepsPerFrame);
  const setSpeed = useNeural((s) => s.setSpeed);
  const showFields = useNeural((s) => s.showFields);
  const showPulses = useNeural((s) => s.showPulses);
  const toggleView = useNeural((s) => s.toggleView);
  useNeural((s) => s.version);
  const t = useNeural.getState().trainer;
  const m = t.latest;
  const error = useNeural((s) => s.error);
  return (
    <div className="toolbar">
      <div className="toolbar-group">
        <Button variant="primary" onClick={() => setRunning(!running)} title="Space">
          {running ? '❚❚ Pause' : '▶ Train'}
        </Button>
        <Button onClick={() => step(1)} title="One mini-batch">
          Step
        </Button>
        <Button onClick={() => step(50)}>+50</Button>
        <Button onClick={rebuild} title="Re-initialise weights">
          ↺ Reset
        </Button>
        <Segmented
          size="sm"
          value={String(speed)}
          onChange={(v) => setSpeed(Number(v))}
          options={[
            { value: '1', label: '1×' },
            { value: '2', label: '2×' },
            { value: '8', label: '8×' },
            { value: '30', label: '30×' },
          ]}
        />
      </div>
      <div className="toolbar-group metrics">
        <Stat label="epoch" value={t.epoch} />
        <Stat label="step" value={t.step} />
        <Stat label="train loss" value={m.trainLoss.toFixed(4)} tone="cyan" />
        <Stat label="test loss" value={m.testLoss.toFixed(4)} tone="magenta" />
        <Stat label="test acc" value={`${(m.testAcc * 100).toFixed(1)}%`} tone="green" />
      </div>
      <div className="toolbar-group">
        <Segmented
          size="sm"
          value={view}
          onChange={setView}
          options={[
            { value: 'network', label: 'Network' },
            { value: 'surface', label: 'Decision surface' },
          ]}
        />
        {view === 'network' && (
          <>
            <Toggle label="Fields" checked={showFields} onChange={() => toggleView('showFields')} />
            <Toggle label="Signals" checked={showPulses} onChange={() => toggleView('showPulses')} />
          </>
        )}
      </div>
      {error && <div className="toast error">{error}</div>}
    </div>
  );
}

function BottomDock() {
  useNeural((s) => s.version);
  const timeline = useNeural((s) => s.timeline);
  const scrub = useNeural((s) => s.scrub);
  const t = useNeural.getState().trainer;
  const hist = t.history;
  const snaps = t.snapshots;
  // On phones the dock starts collapsed so the 3-D network stays visible.
  const [open, setOpen] = useState(() => typeof window === 'undefined' || window.innerWidth > 820);
  return (
    <div className={`dock ${open ? '' : 'collapsed'}`}>
      <button className="dock-toggle" onClick={() => setOpen(!open)} aria-label="Toggle dock">
        {open ? '▾' : '▴'}
      </button>
      {open && (
        <>
          <div className="dock-card">
            <h4>Input space · drag the probe</h4>
            <DecisionCanvas />
          </div>
          <div className="dock-card grow">
            <h4>Loss</h4>
            <LineChart
              height={130}
              log
              series={[
                { name: 'train', color: PALETTE.cyan, values: hist.map((h) => h.trainLoss) },
                { name: 'test', color: PALETTE.magenta, values: hist.map((h) => h.testLoss) },
              ]}
            />
            <div className="timeline">
              <span className="muted">Training timeline</span>
              <input
                type="range"
                min={0}
                max={Math.max(0, snaps.length - 1)}
                value={timeline ?? Math.max(0, snaps.length - 1)}
                onChange={(e) => scrub(parseInt(e.target.value, 10))}
                aria-label="Training timeline"
              />
              <span className="tl-label">
                {timeline !== null ? (
                  <>
                    epoch {snaps[timeline]?.epoch ?? 0} ·{' '}
                    <button className="link" onClick={() => scrub(null)}>
                      back to live
                    </button>
                  </>
                ) : (
                  'live'
                )}
              </span>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function Legend({ view }: { view: string }) {
  return (
    <div className="legend-chip">
      {view === 'network' ? (
        <>
          <span className="sw cyan" /> positive <span className="sw magenta" /> negative <span className="sw amber" /> gradient flow · click anything to inspect
        </>
      ) : (
        <>height = ŷ(x₁, x₂) · cyan dots = class 1 (top), magenta = class 0 (floor)</>
      )}
    </div>
  );
}

function PresetPanel() {
  const active = useNeural((s) => s.activePreset);
  const apply = useNeural((s) => s.applyPreset);
  const preset = PRESETS.find((p) => p.id === active);
  return (
    <Panel title="Experiments">
      <div className="chips">
        {PRESETS.map((p) => (
          <button key={p.id} className={`chip ${p.id === active ? 'on' : ''}`} onClick={() => apply(p)}>
            {p.title}
          </button>
        ))}
      </div>
      {preset && <Hint>{preset.lesson}</Hint>}
    </Panel>
  );
}

function DataPanel() {
  const config = useNeural((s) => s.config);
  const setConfig = useNeural((s) => s.setConfig);
  return (
    <Panel title="Data">
      <Select<DatasetName> label="Dataset" value={config.dataset} options={(Object.keys(DATASET_INFO) as DatasetName[]).map((d) => ({ value: d, label: DATASET_INFO[d].label }))} onChange={(dataset) => setConfig({ dataset })} />
      <Hint>{DATASET_INFO[config.dataset].description}</Hint>
      <Slider label="Noise" value={config.noise} min={0} max={0.4} step={0.01} onChange={(noise) => setConfig({ noise })} />
      <span className="ctl-label">Input features</span>
      <div className="chips">
        {FEATURE_NAMES.map((f) => {
          const on = config.features.includes(f);
          return (
            <button
              key={f}
              className={`chip mono ${on ? 'on' : ''}`}
              onClick={() => {
                const features = on ? config.features.filter((x) => x !== f) : [...config.features, f];
                if (features.length) setConfig({ features: FEATURE_NAMES.filter((x) => features.includes(x)) });
              }}
            >
              <Tex tex={FEATURES[f].tex} />
            </button>
          );
        })}
      </div>
    </Panel>
  );
}

function ArchitecturePanel() {
  const config = useNeural((s) => s.config);
  const setConfig = useNeural((s) => s.setConfig);
  const hidden = config.layers.slice(0, -1);
  const out = config.layers[config.layers.length - 1];
  const setHidden = (h: typeof hidden) => setConfig({ layers: [...h, out] });
  const params = useNeural.getState().trainer.net.numParams();
  return (
    <Panel title="Architecture" actions={<span className="muted mono">{params} params</span>}>
      {hidden.map((l, i) => (
        <div className="layer-row" key={i}>
          <span className="mono">H{i + 1}</span>
          <button className="icon-btn" onClick={() => setHidden(hidden.map((x, k) => (k === i ? { ...x, size: Math.max(1, x.size - 1) } : x)))} aria-label="Remove neuron">
            −
          </button>
          <b className="mono">{l.size}</b>
          <button className="icon-btn" onClick={() => setHidden(hidden.map((x, k) => (k === i ? { ...x, size: Math.min(16, x.size + 1) } : x)))} aria-label="Add neuron">
            +
          </button>
          <select value={l.activation} onChange={(e) => setHidden(hidden.map((x, k) => (k === i ? { ...x, activation: e.target.value as typeof l.activation } : x)))}>
            {activationOptions.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <button className="icon-btn" onClick={() => setHidden(hidden.filter((_, k) => k !== i))} aria-label="Remove layer">
            ×
          </button>
        </div>
      ))}
      <div className="row gap">
        <Button onClick={() => hidden.length < 6 && setHidden([...hidden, { size: 4, activation: hidden[hidden.length - 1]?.activation ?? 'tanh' }])} disabled={hidden.length >= 6}>
          + Hidden layer
        </Button>
        <span className="muted mono">out: 1 · σ</span>
      </div>
    </Panel>
  );
}

function TrainingPanel() {
  const config = useNeural((s) => s.config);
  const setConfig = useNeural((s) => s.setConfig);
  return (
    <Panel title="Optimisation">
      <Select<OptimizerName> label="Optimizer" value={config.optimizer} options={(Object.keys(OPTIMIZER_INFO) as OptimizerName[]).map((o) => ({ value: o, label: OPTIMIZER_INFO[o].label }))} onChange={(optimizer) => setConfig({ optimizer })} />
      <div className="formula-chip">
        <Tex tex={OPTIMIZER_INFO[config.optimizer].tex} />
      </div>
      <Slider label="Learning rate η" value={config.lr} min={0.0003} max={5} log format={(v) => (v < 0.01 ? v.toExponential(1) : v.toFixed(3))} onChange={(lr) => setConfig({ lr })} />
      <Slider label="Batch size" value={config.batchSize} min={1} max={64} step={1} format={(v) => String(v)} onChange={(batchSize) => setConfig({ batchSize: Math.round(batchSize) })} />
      <Slider label="L2 regularisation λ" value={config.l2} min={0} max={0.05} step={0.0005} format={(v) => v.toFixed(4)} onChange={(l2) => setConfig({ l2 })} />
      <Select label="Loss" value={config.loss} options={[{ value: 'bce', label: 'Binary cross-entropy' }, { value: 'mse', label: 'Mean squared error' }]} onChange={(loss) => setConfig({ loss })} />
      <div className="formula-chip">
        <Tex tex={LOSS_TEX[config.loss]} />
      </div>
    </Panel>
  );
}

function ExperimentPanel() {
  const exportJSON = useNeural((s) => s.exportJSON);
  const importJSON = useNeural((s) => s.importJSON);
  const file = useRef<HTMLInputElement>(null);
  const download = () => {
    const blob = new Blob([exportJSON()], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'experiment.neuralverse.json';
    a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <Panel title="Experiment file">
      <Hint>Save the architecture, hyper-parameters and current weights, or load a saved experiment.</Hint>
      <div className="row gap">
        <Button onClick={download}>⇩ Export</Button>
        <Button onClick={() => file.current?.click()}>⇧ Import</Button>
        <input
          ref={file}
          type="file"
          accept=".json,application/json"
          hidden
          onChange={async (e) => {
            const f = e.target.files?.[0];
            if (f) importJSON(await f.text());
            e.target.value = '';
          }}
        />
      </div>
    </Panel>
  );
}
