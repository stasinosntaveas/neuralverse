import { Suspense, useState, type ComponentType, type ReactNode } from 'react';

/** A lab composed of several sub-experiments, switched from a slim secondary navigation bar. */
export function SubLabs({ items, initial }: { items: { id: string; label: ReactNode; component: ComponentType }[]; initial?: string }) {
  const [id, setId] = useState(initial ?? items[0].id);
  const Active = (items.find((i) => i.id === id) ?? items[0]).component;
  return (
    <div className="sublabs">
      <nav className="subnav" aria-label="Experiments">
        {items.map((i) => (
          <button key={i.id} className={i.id === id ? 'on' : ''} onClick={() => setId(i.id)}>
            {i.label}
          </button>
        ))}
      </nav>
      <Suspense fallback={<div className="loading">Loading…</div>}>
        <Active key={id} />
      </Suspense>
    </div>
  );
}
