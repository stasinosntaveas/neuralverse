import { Html, Line } from '@react-three/drei';
import { useMemo, useState } from 'react';
import * as THREE from 'three';
import { LEXICON, type Category } from '../../engine/corpus';
import { analogy, learnEmbeddings, nearest, project3d, tsne, vectorOf } from '../../engine/embeddings';
import { cosine } from '../../engine/linalg';
import { useMicroscope } from '../../state/microscope';
import { Button, Hint, Panel, Segmented, Stat } from '../../ui/controls';
import { Heatmap } from '../../ui/Heatmap';
import { MicroFormula, MicroSection, MicroValues } from '../../ui/Microscope';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';
import { getCorpus } from '../transformer/model';

const CAT_COLORS: Record<Category | 'other', string> = {
  animal: '#22e4ff',
  person: '#ffb547',
  food: '#3dffa8',
  place: '#b59bff',
  feeling: '#ff3dbb',
  animalVerb: '#7fb8ff',
  object: '#ffe17a',
  other: '#8a94b8',
};
const SPREAD = 2.4;
const ANALOGIES: [string, string, string][] = [
  ['king', 'man', 'woman'],
  ['girl', 'boy', 'king'],
  ['boy', 'man', 'woman'],
  ['queen', 'woman', 'man'],
];

export default function EmbeddingLab() {
  const space = useMemo(() => learnEmbeddings(getCorpus(), 16), []);
  const proj = useMemo(() => project3d(space), [space]);
  const [method, setMethod] = useState<'tsne' | 'pca'>('tsne');
  const coords = useMemo(() => {
    if (method === 'pca') return space.words.map((_, i) => Array.from(proj.points.data.slice(i * 3, i * 3 + 3)));
    return tsne(space.vectors, 3, 8, 600).map((v) => Array.from(v));
  }, [method, space, proj]);
  const scale = useMemo(() => (SPREAD * 2) / Math.max(...coords.flat().map(Math.abs)), [coords]);
  const inspect = useMicroscope((s) => s.inspect);
  const [selected, setSelected] = useState<string>('cat');
  const [a, setA] = useState('king');
  const [b, setB] = useState('man');
  const [c, setC] = useState('woman');
  const [result, setResult] = useState<{ word: string; sim: number }[] | null>(null);
  const pos = (w: string) => {
    const p = coords[space.words.indexOf(w)];
    return new THREE.Vector3(p[0] * scale, p[1] * scale, p[2] * scale);
  };
  const nn = useMemo(() => nearest(space, vectorOf(space, selected)!, 6, [selected]), [space, selected]);

  const order = useMemo(() => {
    const rank = (w: string) => {
      const cat = space.categories[space.words.indexOf(w)];
      return cat ? Object.keys(LEXICON).indexOf(cat) : 99;
    };
    return [...space.words].sort((x, y) => rank(x) - rank(y) || x.localeCompare(y));
  }, [space]);
  const simMatrix = useMemo(() => order.flatMap((x) => order.map((y) => cosine(vectorOf(space, x)!, vectorOf(space, y)!))), [order, space]);

  const pick = (w: string) => {
    setSelected(w);
    const v = vectorOf(space, w)!;
    const near = nearest(space, v, 6, [w]);
    inspect({
      key: 'embedding',
      kind: 'Embedding inspector',
      title: `“${w}”`,
      body: (
        <>
          <MicroSection title={`${space.dim}-d vector`}>
            <Heatmap data={v} rows={1} cols={space.dim} cell={22} />
          </MicroSection>
          <MicroSection title="Nearest neighbours (cosine)">
            <MicroValues values={near.map((n) => ({ label: n.word, value: n.sim, digits: 3 }))} />
          </MicroSection>
          <MicroSection title="How it was learned">
            <MicroFormula tex="\mathrm{PPMI}(w,c)=\max\Big(0,\log\frac{P(w,c)}{P(w)P_{0.75}(c)}\Big)" caption="Co-occurrence counts within ±2 words, re-weighted by pointwise mutual information, then factorised (truncated SVD)." />
            <MicroFormula tex="\cos(u,v)=\frac{u\cdot v}{\|u\|\,\|v\|}" />
          </MicroSection>
        </>
      ),
    });
  };

  const solve = () => setResult(analogy(space, a, b, c, 5));
  const arrow = result && vectorOf(space, a) && vectorOf(space, b) && vectorOf(space, c) ? [pos(b), pos(a), pos(c), pos(result[0].word)] : null;

  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Word embeddings">
          <Hint>
            {space.words.length} words, each a {space.dim}-d vector learned purely from which words appear near each other in the {getCorpus().length}-sentence corpus (PPMI + SVD).
          </Hint>
          <Segmented
            size="sm"
            value={method}
            onChange={setMethod}
            options={[
              { value: 'tsne', label: 't-SNE (local structure)' },
              { value: 'pca', label: 'PCA (global axes)' },
            ]}
          />
          <Hint>{method === 'tsne' ? 'Exact t-SNE (perplexity 8) computed in your browser: preserves neighbourhoods, distorts global distances.' : 'Linear projection onto the three directions of largest variance.'}</Hint>
          <div className="row gap wrap">
            {Array.from(proj.explained).map((e, i) => (
              <Stat key={i} label={`PC${i + 1} var.`} value={`${(e * 100).toFixed(1)}%`} tone="violet" />
            ))}
          </div>
          <div className="chips">
            {(Object.keys(LEXICON) as Category[]).map((k) => (
              <span key={k} className="chip" style={{ borderColor: CAT_COLORS[k], color: CAT_COLORS[k] }}>
                {k === 'animalVerb' ? 'verbs' : k}
              </span>
            ))}
          </div>
        </Panel>
        <Panel title={`Nearest to “${selected}”`}>
          <div className="bars">
            {nn.map((n) => (
              <div key={n.word} className="bar-row" onClick={() => pick(n.word)} style={{ cursor: 'pointer' }}>
                <span className="mono">{n.word}</span>
                <span className="bar">
                  <i className="pos" style={{ width: `${Math.max(0, n.sim) * 100}%`, left: 0 }} />
                </span>
                <b className="mono cyan">{n.sim.toFixed(3)}</b>
              </div>
            ))}
          </div>
          <Hint>Click any word in 3-D to select it.</Hint>
        </Panel>
        <Panel title="Vector arithmetic">
          <div className="formula-chip">
            <Tex tex="\vec{a}-\vec{b}+\vec{c}\approx\;?" />
          </div>
          <div className="analogy">
            <WordSelect words={space.words} value={a} onChange={setA} />−
            <WordSelect words={space.words} value={b} onChange={setB} />+
            <WordSelect words={space.words} value={c} onChange={setC} />
          </div>
          <div className="row gap wrap">
            <Button variant="primary" onClick={solve}>
              Solve
            </Button>
            {ANALOGIES.map(([x, y, z]) => (
              <button
                key={x + y + z}
                className="chip"
                onClick={() => {
                  setA(x);
                  setB(y);
                  setC(z);
                  setResult(analogy(space, x, y, z, 5));
                }}
              >
                {x} − {y} + {z}
              </button>
            ))}
          </div>
          {result && (
            <div className="bars">
              {result.map((r) => (
                <div key={r.word} className="bar-row">
                  <span className="mono">{r.word}</span>
                  <span className="bar">
                    <i className="pos" style={{ width: `${Math.max(0, r.sim) * 100}%`, left: 0 }} />
                  </span>
                  <b className="mono cyan">{r.sim.toFixed(3)}</b>
                </div>
              ))}
            </div>
          )}
          <Hint>Analogies work only along relationships the corpus actually encodes (here gender, royalty and age for people). Elsewhere results land in the right category rather than on an exact word: an honest limit of a 400-sentence corpus.</Hint>
        </Panel>
        <Panel title="Cosine similarity matrix">
          <Heatmap data={simMatrix} rows={order.length} cols={order.length} cell={4} range={1} caption="words grouped by category · hover for pairs" rowLabels={order} colLabels={order} />
        </Panel>
      </div>
      <div className="lab-stage">
        <Scene camera={[0, 2, 14]} autoRotate bloom={1}>
          {space.words.map((w, i) => {
            const cat = space.categories[i] ?? 'other';
            const p = pos(w);
            const on = w === selected;
            const near = nn.some((n) => n.word === w);
            return (
              <group key={w} position={p}>
                <mesh
                  onClick={(e) => {
                    e.stopPropagation();
                    pick(w);
                  }}
                  onPointerOver={() => (document.body.style.cursor = 'pointer')}
                  onPointerOut={() => (document.body.style.cursor = '')}
                >
                  <sphereGeometry args={[on ? 0.16 : 0.1, 20, 20]} />
                  <meshBasicMaterial color={new THREE.Color(CAT_COLORS[cat]).multiplyScalar(on ? 3 : 1.8)} toneMapped={false} />
                </mesh>
                <Html center position={[0, 0.28, 0]} style={{ pointerEvents: 'none' }} zIndexRange={[10, 0]}>
                  <span className={`word-label ${on ? 'on' : near ? 'near' : ''}`} style={{ color: CAT_COLORS[cat] }}>
                    {w}
                  </span>
                </Html>
              </group>
            );
          })}
          {nn.map((n) => (
            <Line key={n.word} points={[pos(selected), pos(n.word)]} color="#ffffff" transparent opacity={0.2 + 0.6 * Math.max(0, n.sim)} lineWidth={1.5} />
          ))}
          {arrow && (
            <>
              <Line points={[arrow[0], arrow[1]]} color="#ffb547" lineWidth={3} dashed dashSize={0.15} gapSize={0.08} />
              <Line points={[arrow[2], arrow[2].clone().add(arrow[1].clone().sub(arrow[0]))]} color="#ffb547" lineWidth={3} />
              <Line points={[arrow[2].clone().add(arrow[1].clone().sub(arrow[0])), arrow[3]]} color="#3dffa8" lineWidth={2} dashed dashSize={0.1} gapSize={0.08} />
            </>
          )}
        </Scene>
        <div className="legend-chip">{method === 'tsne' ? 't-SNE' : 'PCA'} projection of learned word vectors · amber = analogy offset (a − b) applied to c · green = nearest result</div>
      </div>
    </div>
  );
}

function WordSelect({ words, value, onChange }: { words: string[]; value: string; onChange: (w: string) => void }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {words.map((w) => (
        <option key={w} value={w}>
          {w}
        </option>
      ))}
    </select>
  );
}
