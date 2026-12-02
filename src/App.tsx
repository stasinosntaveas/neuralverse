import { Suspense, useEffect, useState } from 'react';
import { LABS, labById } from './labs/registry';
import { useMicroscope } from './state/microscope';
import { Microscope } from './ui/Microscope';

function useHashRoute(): [string, (id: string) => void] {
  const read = () => window.location.hash.replace(/^#\/?/, '') || 'neural';
  const [id, setId] = useState(read);
  useEffect(() => {
    const on = () => setId(read());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return [id, (next) => (window.location.hash = `/${next}`)];
}

export default function App() {
  const [route, go] = useHashRoute();
  const lab = labById(route);
  const close = useMicroscope((s) => s.close);
  const hasItem = useMicroscope((s) => s.item !== null);
  const [showIntro, setShowIntro] = useState(() => {
    try {
      return localStorage.getItem('nv.intro') !== 'seen';
    } catch {
      return true;
    }
  });
  useEffect(() => {
    close();
  }, [lab.id, close]);
  const LabView = lab.component;
  return (
    <div className={`app ${hasItem ? 'micro-open' : ''}`}>
      <header className="topbar">
        <a className="brand" href="#/neural" aria-label="NeuralVerse home">
          <span className="brand-mark" aria-hidden />
          <span className="brand-name">
            NEURAL<b>VERSE</b>
          </span>
        </a>
        <nav className="lab-tabs" aria-label="Laboratories">
          {LABS.map((l) => (
            <button key={l.id} className={l.id === lab.id ? 'on' : ''} onClick={() => go(l.id)} title={l.tagline}>
              <span className="glyph" aria-hidden>
                {l.glyph}
              </span>
              <span className="tab-label">{l.short}</span>
            </button>
          ))}
        </nav>
        <div className="lab-title">
          <b>{lab.title}</b>
          <span>{lab.tagline}</span>
        </div>
      </header>
      <main className="workspace">
        <Suspense fallback={<div className="loading">Initialising {lab.title}…</div>}>
          <LabView key={lab.id} />
        </Suspense>
        <Microscope />
      </main>
      {showIntro && (
        <div className="intro" role="dialog" aria-modal="true" aria-label="Welcome">
          <div className="intro-card">
            <span className="brand-mark big" aria-hidden />
            <h1>
              NEURAL<b>VERSE</b>
            </h1>
            <p className="lead">An interactive laboratory for seeing how artificial intelligence actually works.</p>
            <ul>
              <li>
                <b>Everything is real.</b> Every number, curve, particle and heatmap comes from computation running in your browser — forward passes, back-propagation, optimizers, attention.
              </li>
              <li>
                <b>Everything is inspectable.</b> Click any neuron, synapse, matrix cell or token to open it in the AI Microscope.
              </li>
              <li>
                <b>Everything is editable.</b> Change a weight, a learning rate or an activation and watch the consequences immediately.
              </li>
            </ul>
            <button
              className="btn btn-primary big"
              onClick={() => {
                setShowIntro(false);
                try {
                  localStorage.setItem('nv.intro', 'seen');
                } catch {
                  /* storage unavailable: show the intro again next time */
                }
              }}
            >
              Enter the laboratory
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
