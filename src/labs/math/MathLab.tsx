import { lazy } from 'react';
import { SubLabs } from '../../ui/SubLabs';

export default function MathLab() {
  return (
    <SubLabs
      items={[
        { id: 'race', label: 'Gradient descent & optimizers', component: lazy(() => import('./OptimizerRace')) },
        { id: 'network', label: 'Your network’s loss landscape', component: lazy(() => import('./NetworkLandscape')) },
        { id: 'loss', label: 'Loss functions', component: lazy(() => import('./LossFunctions')) },
        { id: 'activation', label: 'Activation functions', component: lazy(() => import('./ActivationExplorer')) },
      ]}
    />
  );
}
