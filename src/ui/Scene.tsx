import { OrbitControls, Sparkles, Stars } from '@react-three/drei';
import { Canvas } from '@react-three/fiber';
import { Bloom, EffectComposer, Vignette } from '@react-three/postprocessing';
import { Suspense, type ReactNode } from 'react';

/**
 * Shared cinematic 3D stage: deep-space background, drifting particles, orbit camera and bloom.
 * Every lab renders its own scientific objects inside it.
 */
export function Scene({
  children,
  camera = [0, 1.5, 14],
  fov = 45,
  autoRotate = false,
  target = [0, 0, 0],
  bloom = 0.9,
  onMissed,
}: {
  children: ReactNode;
  camera?: [number, number, number];
  fov?: number;
  autoRotate?: boolean;
  target?: [number, number, number];
  bloom?: number;
  onMissed?: () => void;
}) {
  return (
    <Canvas
      className="scene"
      dpr={[1, 2]}
      camera={{ position: camera, fov, near: 0.1, far: 400 }}
      gl={{ antialias: true, powerPreference: 'high-performance' }}
      onPointerMissed={onMissed}
    >
      <color attach="background" args={['#04050d']} />
      <fog attach="fog" args={['#04050d', 30, 90]} />
      <ambientLight intensity={0.35} />
      <pointLight position={[10, 12, 10]} intensity={60} color="#8b5cff" />
      <pointLight position={[-12, -6, 8]} intensity={40} color="#22e4ff" />
      <Suspense fallback={null}>
        <Stars radius={120} depth={60} count={2500} factor={3} saturation={0} fade speed={0.4} />
        <Sparkles count={70} scale={[28, 16, 18]} size={2.2} speed={0.25} opacity={0.35} color="#7fb8ff" />
        {children}
      </Suspense>
      <OrbitControls makeDefault enableDamping dampingFactor={0.08} autoRotate={autoRotate} autoRotateSpeed={0.4} target={target} minDistance={3} maxDistance={60} />
      <EffectComposer multisampling={0}>
        <Bloom intensity={bloom} luminanceThreshold={0.25} luminanceSmoothing={0.3} mipmapBlur />
        <Vignette eskil={false} offset={0.25} darkness={0.75} />
      </EffectComposer>
    </Canvas>
  );
}
