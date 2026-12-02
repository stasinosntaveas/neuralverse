import type { ReactNode } from 'react';
import { useMicroscope } from '../state/microscope';
import { fmt } from './colors';
import { Tex } from './Tex';

/** The right-hand inspector panel: "no mysterious AI components — everything is inspectable". */
export function Microscope() {
  const item = useMicroscope((s) => s.item);
  const close = useMicroscope((s) => s.close);
  if (!item) {
    return (
      <aside className="microscope empty" aria-label="AI Microscope">
        <div className="micro-empty">
          <div className="micro-lens" aria-hidden />
          <h4>AI Microscope</h4>
          <p>Click any neuron, connection, matrix cell, token or attention line to inspect what it does, its formula and its live values.</p>
        </div>
      </aside>
    );
  }
  return (
    <aside className="microscope" aria-label="AI Microscope">
      <header className="micro-head">
        <div>
          <span className="micro-kind">{item.kind}</span>
          <h3>{item.title}</h3>
        </div>
        <button className="icon-btn" onClick={close} aria-label="Close inspector">
          ×
        </button>
      </header>
      <div className="micro-body">{item.body}</div>
    </aside>
  );
}

export function MicroSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="micro-section">
      <h5>{title}</h5>
      {children}
    </section>
  );
}

export interface MicroValue {
  label: ReactNode;
  value: number | string;
  tone?: 'cyan' | 'magenta' | 'amber' | 'violet' | 'green';
  digits?: number;
}

export function MicroValues({ values }: { values: MicroValue[] }) {
  return (
    <dl className="micro-values">
      {values.map((v, i) => {
        const tone = v.tone ?? (typeof v.value === 'number' ? (v.value >= 0 ? 'cyan' : 'magenta') : undefined);
        return (
          <div key={i} className="mv">
            <dt>{v.label}</dt>
            <dd className={tone}>{typeof v.value === 'number' ? fmt(v.value, v.digits ?? 4) : v.value}</dd>
          </div>
        );
      })}
    </dl>
  );
}

export function MicroFormula({ tex, caption }: { tex: string; caption?: ReactNode }) {
  return (
    <div className="micro-formula">
      <Tex tex={tex} block />
      {caption && <p>{caption}</p>}
    </div>
  );
}

export function MicroSteps({ steps }: { steps: ReactNode[] }) {
  return (
    <ol className="micro-steps">
      {steps.map((s, i) => (
        <li key={i}>{s}</li>
      ))}
    </ol>
  );
}
