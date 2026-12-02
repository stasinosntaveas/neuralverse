import { useEffect, useMemo, useState } from 'react';
import { tokenize } from '../../engine/corpus';
import { topK, type TransformerTrace } from '../../engine/transformer';
import { useMicroscope } from '../../state/microscope';
import { PALETTE } from '../../ui/colors';
import { Button, Hint, Panel, Segmented, Stat } from '../../ui/controls';
import { Heatmap } from '../../ui/Heatmap';
import { LineChart } from '../../ui/LineChart';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';
import { getModel } from './model';
import { STEPS, TARGET_EPOCHS, useTransformer } from './store';
import { HEAD_COLORS, TransformerScene } from './TransformerScene';

const EXAMPLES = ['The cat sat on the mat because it was tired.', 'the queen walked to the', 'the boy said he was', 'a rabbit lives in the', 'the girl gave the dog some'];

export default function TransformerLab() {
  const sentence = useTransformer((s) => s.sentence);
  const setSentence = useTransformer((s) => s.setSentence);
  const step = useTransformer((s) => s.step);
  const setStep = useTransformer((s) => s.setStep);
  const layer = useTransformer((s) => s.layer);
  const setLayer = useTransformer((s) => s.setLayer);
  const head = useTransformer((s) => s.head);
  const setHead = useTransformer((s) => s.setHead);
  const version = useTransformer((s) => s.version);
  const epochs = useTransformer((s) => s.epochs);
  const losses = useTransformer((s) => s.losses);
  const training = useTransformer((s) => s.training);
  const train = useTransformer((s) => s.train);
  const [draft, setDraft] = useState(sentence);
  const model = getModel();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const tr = useMemo(() => model.run(sentence), [sentence, version, model]);
  const unknown = tr.tokens.filter((t) => model.vocab.id(t) === 0);

  useEffect(() => {
    if (useTransformer.getState().epochs === 0) train(TARGET_EPOCHS);
  }, [train]);

  const info = STEPS.find((s) => s.id === step)!;
  const params = model.cfg.nLayers * (3 * model.cfg.dModel * model.cfg.dModel + model.cfg.dModel ** 2 + 2 * model.cfg.dModel * model.cfg.dFF) + model.vocab.size * model.cfg.dModel * 2;

  const generate = () => {
    let s = sentence;
    for (let i = 0; i < 8; i++) {
      const p = model.predictNext(s, 1)[0];
      s = `${s.replace(/\s*$/, '')} ${p.token}`;
      if (p.token === '.') break;
    }
    setSentence(s);
    setDraft(s);
  };

  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Input">
          <form
            className="row gap"
            onSubmit={(e) => {
              e.preventDefault();
              if (tokenize(draft).length) setSentence(draft);
            }}
          >
            <input type="text" value={draft} onChange={(e) => setDraft(e.target.value)} aria-label="Sentence" style={{ flex: 1, minWidth: 0 }} maxLength={240} />
            <Button variant="primary">Run</Button>
          </form>
          <div className="chips">
            {EXAMPLES.map((e) => (
              <button
                key={e}
                className="chip"
                onClick={() => {
                  setDraft(e);
                  setSentence(e);
                }}
              >
                {e.length > 26 ? `${e.slice(0, 24)}…` : e}
              </button>
            ))}
          </div>
          {unknown.length > 0 && <p className="warn">Not in the vocabulary (mapped to &lt;unk&gt;): {Array.from(new Set(unknown)).join(', ')}</p>}
          <Button onClick={generate} disabled={training}>
            ✦ Continue the sentence (greedy)
          </Button>
        </Panel>
        <Panel title="Pipeline">
          <ol className="pipeline">
            {STEPS.map((s) => (
              <li key={s.id}>
                <button className={s.id === step ? 'on' : ''} onClick={() => setStep(s.id)}>
                  <span className="n">{s.n}</span>
                  {s.title}
                </button>
              </li>
            ))}
          </ol>
        </Panel>
        <Panel title={info.title}>
          <div className="formula-chip">
            <Tex tex={info.tex} />
          </div>
          <Hint>{info.text}</Hint>
          <div className="row gap wrap">
            <Segmented size="sm" value={String(layer)} onChange={(v) => setLayer(Number(v))} options={tr.blocks.map((_, i) => ({ value: String(i), label: `Layer ${i + 1}` }))} />
            <Segmented
              size="sm"
              value={String(head)}
              onChange={(v) => setHead(Number(v))}
              options={tr.blocks[0].heads.map((_, i) => ({ value: String(i), label: <span style={{ color: HEAD_COLORS[i] }}>H{i + 1}</span> }))}
            />
          </div>
        </Panel>
        <Panel title="The model">
          <div className="row gap wrap">
            <Stat label="d_model" value={model.cfg.dModel} />
            <Stat label="heads" value={model.cfg.nHeads} />
            <Stat label="layers" value={model.cfg.nLayers} />
            <Stat label="vocab" value={model.vocab.size} />
            <Stat label="params" value={params.toLocaleString()} />
          </div>
          <Hint>
            A real GPT-style decoder (pre-LayerNorm, causal attention, GELU FFN) running in your browser. Its embedding, attention and FFN weights are random and frozen; the output layer is trained here on a 400-sentence corpus, so predictions reflect the corpus while the attention patterns are those of an untrained model.
          </Hint>
          <div className="row gap">
            <Stat label="readout epochs" value={`${epochs}`} tone="amber" />
            <Stat label="next-token loss" value={losses.length ? losses[losses.length - 1].toFixed(3) : '—'} tone="cyan" />
          </div>
          {losses.length > 1 && <LineChart height={90} series={[{ name: 'cross-entropy', color: PALETTE.amber, values: losses }]} />}
          <Button onClick={() => train(40)} disabled={training}>
            {training ? 'Training…' : 'Train 40 more epochs'}
          </Button>
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[0, 1.5, 36]} target={[0, -2.6, 0]} bloom={0.7}>
          <TransformerScene tr={tr} />
        </Scene>
        <StepDetail tr={tr} />
      </div>
    </div>
  );
}

function StepDetail({ tr }: { tr: TransformerTrace }) {
  const step = useTransformer((s) => s.step);
  const layer = useTransformer((s) => s.layer);
  const head = useTransformer((s) => s.head);
  const query = useTransformer((s) => s.query);
  const setQuery = useTransformer((s) => s.setQuery);
  const inspect = useMicroscope((s) => s.inspect);
  const [open, setOpen] = useState(true);
  const T = tr.tokens.length;
  const q = query ?? T - 1;
  const blk = tr.blocks[layer];
  const h = blk.heads[head];
  const model = getModel();
  const cell = (cols: number) => Math.max(6, Math.min(24, Math.floor(520 / cols)));
  const attnInspect = (hh: number) => (r: number, c: number) => {
    const H = blk.heads[hh];
    inspect({
      key: 'attn',
      kind: 'Attention weight',
      title: `“${tr.tokens[r]}” attends to “${tr.tokens[c]}”`,
      body: (
        <>
          <MicroSection title="Values">
            <MicroValues
              values={[
                { label: 'Layer / head', value: `${layer + 1} / ${hh + 1}`, tone: 'violet' },
                { label: 'Score qᵢ·kⱼ/√dₖ', value: H.scores.data[r * T + c] },
                { label: 'Attention αᵢⱼ', value: c > r ? 0 : H.attn.data[r * T + c] },
              ]}
            />
          </MicroSection>
          <MicroSection title="Formula">
            <MicroFormula tex="\alpha_{ij}=\mathrm{softmax}_j\Big(\frac{q_i\cdot k_j}{\sqrt{d_k}}\Big),\quad j\le i" caption={c > r ? 'Masked: tokens cannot attend to the future.' : 'Each row of the attention matrix sums to 1.'} />
          </MicroSection>
        </>
      ),
    });
  };
  const masked = (m: { data: Float64Array }) => Array.from(m.data, (v, k) => (k % T > Math.floor(k / T) ? NaN : v));
  let body: React.ReactNode = null;
  switch (step) {
    case 'tokens':
      body = (
        <div className="token-table">
          {tr.tokens.map((t, i) => (
            <div key={i} className={model.vocab.id(t) === 0 ? 'unk' : ''}>
              <b>{t}</b>
              <span>id {tr.ids[i]}</span>
            </div>
          ))}
        </div>
      );
      break;
    case 'embed':
      body = <Heatmap data={tr.embed.data} rows={T} cols={tr.embed.cols} rowLabels={tr.tokens} cell={cell(tr.embed.cols)} caption="E[id] — one row per token" />;
      break;
    case 'pos':
      body = (
        <div className="row gap wrap">
          <Heatmap data={tr.pos.data} rows={T} cols={tr.pos.cols} rowLabels={tr.tokens} cell={cell(tr.pos.cols * 2)} caption="PE — sinusoids, low dims oscillate fast" />
          <Heatmap data={tr.x0.data} rows={T} cols={tr.x0.cols} cell={cell(tr.x0.cols * 2)} caption="x₀ = e + PE" />
        </div>
      );
      break;
    case 'qkv':
      body = (
        <div className="row gap wrap">
          {(['Q', 'K', 'V'] as const).map((n) => (
            <Heatmap key={n} data={h[n].data} rows={T} cols={h[n].cols} rowLabels={n === 'Q' ? tr.tokens : undefined} cell={14} caption={`${n} (layer ${layer + 1}, head ${head + 1})`} />
          ))}
        </div>
      );
      break;
    case 'attn':
      body = (
        <div className="row gap wrap">
          <Heatmap data={masked(h.attn)} rows={T} cols={T} mode="sequential" range={1} rowLabels={tr.tokens} colLabels={tr.tokens} cell={20} onCellClick={attnInspect(head)} caption="softmax(QKᵀ/√d) — rows: queries" />
          <Heatmap data={Array.from(h.scores.data)} rows={T} cols={T} rowLabels={tr.tokens} cell={14} caption="raw scores (masked = hatched)" />
        </div>
      );
      break;
    case 'heads':
      body = (
        <div className="row gap wrap">
          {blk.heads.map((H, i) => (
            <div key={i} className="head-col">
              <span style={{ color: HEAD_COLORS[i] }}>Head {i + 1}</span>
              <Heatmap data={masked(H.attn)} rows={T} cols={T} mode="sequential" range={1} cell={14} onCellClick={attnInspect(i)} caption=" " />
            </div>
          ))}
        </div>
      );
      break;
    case 'ffn':
      body = <Heatmap data={blk.ffnAct.data} rows={T} cols={blk.ffnAct.cols} rowLabels={tr.tokens} cell={cell(blk.ffnAct.cols)} caption={`GELU hidden activations (${blk.ffnAct.cols} units) · layer ${layer + 1}`} />;
      break;
    case 'resid': {
      const stages = [tr.x0, ...tr.blocks.flatMap((b) => [b.resid1, b.resid2])];
      const names = ['x₀', ...tr.blocks.flatMap((_, i) => [`L${i + 1}+attn`, `L${i + 1}+ffn`])];
      const norms = stages.flatMap((m) => tr.tokens.map((_, t) => Math.hypot(...m.data.slice(t * m.cols, (t + 1) * m.cols))));
      body = (
        <div className="row gap wrap">
          <Heatmap data={norms} rows={stages.length} cols={T} mode="sequential" rowLabels={names} colLabels={tr.tokens} cell={30} caption="‖x‖ of the residual stream after each sub-layer" />
          <Heatmap data={blk.ln2.data} rows={T} cols={blk.ln2.cols} cell={8} caption="LayerNorm output (each row: mean 0, var 1)" />
        </div>
      );
      break;
    }
    case 'logits': {
      const preds = topK(tr.probs, q, model.vocab, 10);
      body = (
        <div className="probs">
          <span className="muted">P(next token | “{tr.tokens.slice(0, q + 1).join(' ')}”)</span>
          {preds.map((p) => (
            <div key={p.token} className="bar-row">
              <span className="mono">{p.token}</span>
              <span className="bar">
                <i className="pos" style={{ width: `${p.p * 100}%`, left: 0 }} />
              </span>
              <b className="mono cyan">{(p.p * 100).toFixed(1)}%</b>
            </div>
          ))}
        </div>
      );
      break;
    }
  }
  return (
    <div className={`overlay-card detail ${open ? '' : 'collapsed'}`}>
      <div className="row gap" style={{ justifyContent: 'space-between' }}>
        <h4>
          Step {STEPS.find((s) => s.id === step)!.n} · {STEPS.find((s) => s.id === step)!.title}
          {query !== null && (
            <>
              {' '}
              · query “{tr.tokens[q]}”{' '}
              <button className="link" onClick={() => setQuery(null)}>
                clear
              </button>
            </>
          )}
        </h4>
        <button className="icon-btn" onClick={() => setOpen(!open)} aria-label="Toggle detail">
          {open ? '▾' : '▴'}
        </button>
      </div>
      {open && <div className="detail-body">{body}</div>}
    </div>
  );
}
