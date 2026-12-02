import { create } from 'zustand';
import { IMG, makeShape, makeShapesDataset, SHAPE_CLASSES, TinyCNN, argmax, type Image } from '../../engine/cnn';
import { Rng } from '../../engine/rng';

const cnn = new TinyCNN(6, 4);
const train: Image[] = makeShapesDataset(480, 1);
const test: Image[] = makeShapesDataset(120, 77);
const rng = new Rng(5);
const sampleRng = new Rng(123);

export function getCnn(): TinyCNN {
  return cnn;
}

interface VisionState {
  epoch: number;
  history: { loss: number; acc: number; testAcc: number }[];
  training: boolean;
  version: number;
  image: Float64Array;
  camClass: number | null;
  train: (epochs: number) => void;
  setImage: (img: Float64Array) => void;
  randomSample: (label?: number) => void;
  setCamClass: (c: number | null) => void;
}

export function testAccuracy(): number {
  return test.filter((im) => argmax(cnn.forward(im.pixels).probs) === im.label).length / test.length;
}

export const useVision = create<VisionState>((set, get) => ({
  epoch: 0,
  history: [],
  training: false,
  version: 0,
  image: makeShape(2, new Rng(31)).pixels,
  camClass: null,
  train: (epochs) => {
    if (get().training) return;
    set({ training: true });
    let left = epochs;
    const tick = () => {
      const lr = get().epoch < 10 ? 0.05 : 0.02;
      const r = cnn.trainEpoch(train, lr, 16, rng);
      left--;
      set((s) => ({ epoch: s.epoch + 1, history: [...s.history, { ...r, testAcc: testAccuracy() }], version: s.version + 1 }));
      if (left > 0) setTimeout(tick, 16);
      else set({ training: false });
    };
    setTimeout(tick, 16);
  },
  setImage: (image) => set((s) => ({ image, version: s.version + 1 })),
  randomSample: (label) => set((s) => ({ image: makeShape(label ?? sampleRng.int(SHAPE_CLASSES.length), sampleRng).pixels, version: s.version + 1 })),
  setCamClass: (camClass) => set({ camClass }),
}));

export const EMPTY = () => new Float64Array(IMG * IMG);
