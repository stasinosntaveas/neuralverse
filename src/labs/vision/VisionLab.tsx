import { useEffect, useMemo, useRef } from 'react';
import { CLASSIC_KERNELS, convolve, IMG, SHAPE_CLASSES, argmax } from '../../engine/cnn';
import { PALETTE, css, sequential } from '../../ui/colors';
import { Button, Hint, Panel, Stat } from '../../ui/controls';
import { Heatmap } from '../../ui/Heatmap';
import { LineChart } from '../../ui/LineChart';
import { Scene } from '../../ui/Scene';
import { Tex } from '../../ui/Tex';
import { EMPTY, getCnn, useVision } from './store';
import { VisionScene } from './VisionScene';

export default function VisionLab() {
  const version = useVision((s) => s.version);
  const image = useVision((s) => s.image);
  const epoch = useVision((s) => s.epoch);
  const history = useVision((s) => s.history);
  const training = useVision((s) => s.training);
  const train = useVision((s) => s.train);
  const camClass = useVision((s) => s.camClass);
  const setCamClass = useVision((s) => s.setCamClass);
  const cnn = getCnn();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const tr = useMemo(() => cnn.forward(image), [image, version, cnn]);
  const pred = argmax(tr.probs);
  const cam = useMemo(() => (camClass === null ? null : cnn.gradCam(tr, camClass)), [tr, camClass, cnn]);

  useEffect(() => {
    if (useVision.getState().epoch === 0) train(12);
  }, [train]);

  const last = history[history.length - 1];
  return (
    <div className="lab">
      <div className="lab-side">
        <Panel title="Draw a shape">
          <DrawPad />
          <Hint>Draw a circle, square, triangle or cross. Every stroke re-runs the network.</Hint>
        </Panel>
        <Panel title="Prediction">
          <div className="bars">
            {SHAPE_CLASSES.map((c, i) => (
              <div key={c} className="bar-row">
                <span className="mono">{c}</span>
                <span className="bar">
                  <i className="pos" style={{ width: `${tr.probs[i] * 100}%`, left: 0 }} />
                </span>
                <b className={`mono ${i === pred ? 'cyan' : 'muted'}`}>{(tr.probs[i] * 100).toFixed(1)}%</b>
              </div>
            ))}
          </div>
          <span className="ctl-label">Grad-CAM: where did it look?</span>
          <div className="chips">
            <button className={`chip ${camClass === null ? 'on' : ''}`} onClick={() => setCamClass(null)}>
              off
            </button>
            {SHAPE_CLASSES.map((c, i) => (
              <button key={c} className={`chip ${camClass === i ? 'on' : ''}`} onClick={() => setCamClass(i)}>
                {c}
              </button>
            ))}
          </div>
          <div className="formula-chip">
            <Tex tex="\mathrm{CAM}^c=\mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big),\ \alpha_k^c=\tfrac{1}{Z}\sum_{ij}\tfrac{\partial y^c}{\partial A^k_{ij}}" />
          </div>
        </Panel>
        <Panel title="Training (in your browser)">
          <div className="row gap wrap">
            <Stat label="epoch" value={epoch} />
            <Stat label="train acc" value={last ? `${(last.acc * 100).toFixed(1)}%` : '—'} tone="cyan" />
            <Stat label="test acc" value={last ? `${(last.testAcc * 100).toFixed(1)}%` : '—'} tone="green" />
          </div>
          {history.length > 1 && (
            <LineChart
              height={100}
              series={[
                { name: 'loss', color: PALETTE.amber, values: history.map((h) => h.loss) },
                { name: 'test acc', color: PALETTE.green, values: history.map((h) => h.testAcc) },
              ]}
            />
          )}
          <Button onClick={() => train(5)} disabled={training}>
            {training ? 'Training…' : 'Train 5 more epochs'}
          </Button>
          <Hint>
            Conv(6 × 3×3) → ReLU → MaxPool 2×2 → Dense → Softmax, trained with hand-written back-propagation on 480 procedurally generated shapes. Click any feature map in 3-D to inspect it.
          </Hint>
        </Panel>
        <ClassicKernels image={image} />
      </div>
      <div className="lab-stage">
        <Scene camera={[-3, 2.5, 18]} target={[-0.8, 0, 0]} bloom={0.6}>
          <VisionScene tr={tr} cam={cam} />
        </Scene>
        <div className="legend-chip">left → right: image → learned kernels → feature maps → pooled maps → class probabilities</div>
      </div>
    </div>
  );
}

function DrawPad() {
  const ref = useRef<HTMLCanvasElement>(null);
  const image = useVision((s) => s.image);
  const setImage = useVision((s) => s.setImage);
  const randomSample = useVision((s) => s.randomSample);
  const SIZE = 192;
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext('2d')!;
    const c = SIZE / IMG;
    for (let i = 0; i < IMG * IMG; i++) {
      ctx.fillStyle = css(sequential(image[i]));
      ctx.fillRect((i % IMG) * c, Math.floor(i / IMG) * c, c, c);
    }
  }, [image]);
  const paint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.type === 'pointermove' && e.buttons !== 1) return;
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * IMG;
    const py = ((e.clientY - r.top) / r.height) * IMG;
    const next = Float64Array.from(useVision.getState().image);
    for (let y = 0; y < IMG; y++)
      for (let x = 0; x < IMG; x++) {
        const d = Math.hypot(x + 0.5 - px, y + 0.5 - py);
        const v = Math.max(0, 1 - Math.max(0, d - 0.45) / 0.8);
        next[y * IMG + x] = Math.min(1, next[y * IMG + x] + v);
      }
    setImage(next);
  };
  return (
    <div className="drawpad">
      <canvas ref={ref} width={SIZE} height={SIZE} onPointerDown={paint} onPointerMove={paint} aria-label="Drawing pad" />
      <div className="row gap wrap">
        <Button onClick={() => setImage(EMPTY())}>Clear</Button>
        {SHAPE_CLASSES.map((c, i) => (
          <Button key={c} onClick={() => randomSample(i)}>
            {c}
          </Button>
        ))}
      </div>
    </div>
  );
}

function ClassicKernels({ image }: { image: Float64Array }) {
  const names = Object.keys(CLASSIC_KERNELS);
  return (
    <Panel title="Classic kernels (for comparison)">
      <Hint>Hand-designed filters applied to your drawing with the same convolution the CNN uses.</Hint>
      <div className="kernel-grid">
        {names.map((n) => (
          <div key={n} className="kernel-cell">
            <span>{n}</span>
            <Heatmap data={convolve(image, IMG, Float64Array.from(CLASSIC_KERNELS[n]))} rows={IMG - 2} cols={IMG - 2} cell={5} caption=" " />
          </div>
        ))}
      </div>
    </Panel>
  );
}
