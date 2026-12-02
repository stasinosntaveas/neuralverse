import type { ReactNode } from 'react';
import { create } from 'zustand';

/** Anything in any lab can be opened in the AI Microscope. */
export interface InspectItem {
  /** Stable key so labs can tell whether their own selection is being shown. */
  key: string;
  kind: string;
  title: string;
  /** Live content. Usually a component that subscribes to the lab's store so values update while training. */
  body: ReactNode;
}

interface MicroscopeState {
  item: InspectItem | null;
  inspect: (item: InspectItem) => void;
  close: () => void;
}

export const useMicroscope = create<MicroscopeState>((set) => ({
  item: null,
  inspect: (item) => set({ item }),
  close: () => set({ item: null }),
}));
