'use client';

import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { sampleGeometry, samples } from '../lib/samples';

const HOME_CAMERA_POS = [3.1, 2.05, 5.45];
const HOME_DISTANCE = Math.hypot(...HOME_CAMERA_POS);

export default function Viewport({ geometry, color, wire, grid, spin, reset, onThumbs, onZoom }) {
  const hostRef = useRef(null);
  const apiRef = useRef(null);
  const onThumbsRef = useRef(onThumbs);
  const onZoomRef = useRef(onZoom);
  const [error, setError] = useState('');

  onThumbsRef.current = onThumbs;
  onZoomRef.current = onZoom;

  useEffect(() => {
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
      });
    } catch {
      setError('Enable WebGL in your browser to open the 3D viewport.');
      return;
    }

    const host = hostRef.current;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    host.appendChild(renderer.domElement);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.13;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#191c20');
    scene.fog = new THREE.FogExp2('#191c20', 0.069);

    const camera = new THREE.PerspectiveCamera(33, 1, 0.02, 100);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.minDistance = 2.8;
    controls.maxDistance = 15;
    controls.maxPolarAngle = Math.PI * 0.51;

    camera.position.set(...HOME_CAMERA_POS);
    controls.target.set(0, 0, 0);
    controls.update();
    controls.saveState();

    function resetCamera() {
      controls.reset();
    }

    const room = new RoomEnvironment();
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTarget = pmrem.fromScene(room, 0.04);
    scene.environment = envTarget.texture;
    room.dispose();
    pmrem.dispose();

    const light = new THREE.DirectionalLight(0xffebd9, 2.5);
    light.position.set(-3, 6, 5);
    scene.add(light);

    const emptyGeometry = new THREE.BufferGeometry();
    const mesh = new THREE.Mesh(
      emptyGeometry,
      new THREE.MeshStandardMaterial({ roughness: 0.38, metalness: 0.12 }),
    );
    scene.add(mesh);

    const floor = new THREE.GridHelper(80, 170, '#444a52', '#383d44');
    scene.add(floor);

    const shadowCanvas = document.createElement('canvas');
    shadowCanvas.width = 128;
    shadowCanvas.height = 128;
    const shadowCtx = shadowCanvas.getContext('2d');
    const grad = shadowCtx.createRadialGradient(64, 64, 0, 64, 64, 64);
    grad.addColorStop(0, 'rgba(0,0,0,.75)');
    grad.addColorStop(1, 'transparent');
    shadowCtx.fillStyle = grad;
    shadowCtx.fillRect(0, 0, 128, 128);

    const shadowMap = new THREE.CanvasTexture(shadowCanvas);
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(4.8, 4.8),
      new THREE.MeshBasicMaterial({ map: shadowMap, transparent: true, depthWrite: false }),
    );
    shadow.rotation.x = -Math.PI / 2;
    scene.add(shadow);

    // Render crisp sample library thumbnails offscreen before showing the live scene.
    const thumbnails = [];
    renderer.setSize(200, 150);
    camera.aspect = 4 / 3;
    camera.updateProjectionMatrix();
    floor.visible = false;
    shadow.visible = false;
    scene.background = new THREE.Color('#24272b');
    camera.position.multiplyScalar(0.93);

    for (let i = 0; i < samples.length; i++) {
      const sampleGeo = sampleGeometry(i);
      mesh.geometry = sampleGeo;
      mesh.material.color.set(samples[i].color);
      renderer.render(scene, camera);
      thumbnails.push(renderer.domElement.toDataURL('image/png'));
      sampleGeo.dispose();
    }

    mesh.geometry = emptyGeometry;
    onThumbsRef.current(thumbnails);
    scene.background = new THREE.Color('#191c20');
    floor.visible = true;
    shadow.visible = true;
    resetCamera();

    function fit() {
      const w = host.clientWidth;
      const h = host.clientHeight;
      if (w <= 0 || h <= 0) return;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }

    fit();
    const resizeObserver = new ResizeObserver(fit);
    resizeObserver.observe(host);

    apiRef.current = { mesh, floor, shadow, controls, resetCamera };

    let frameId = 0;
    function renderLoop() {
      frameId = requestAnimationFrame(renderLoop);
      controls.update();
      renderer.render(scene, camera);
    }
    renderLoop();

    let lastZoom = 100;
    const handleZoomChange = () => {
      const dist = camera.position.distanceTo(controls.target);
      if (!(dist > 0)) return;
      const pct = Math.round((100 * HOME_DISTANCE) / dist);
      if (pct !== lastZoom) {
        lastZoom = pct;
        onZoomRef.current(pct);
      }
    };
    controls.addEventListener('change', handleZoomChange);

    return () => {
      cancelAnimationFrame(frameId);
      resizeObserver.disconnect();
      controls.removeEventListener('change', handleZoomChange);
      controls.dispose();
      envTarget.dispose();
      [floor, shadow, mesh].forEach(obj => obj.material.dispose());
      emptyGeometry.dispose();
      floor.geometry.dispose();
      shadow.geometry.dispose();
      shadowMap.dispose();
      renderer.dispose();
      host.replaceChildren();
      apiRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!apiRef.current || !geometry) return;
    const { mesh, floor, shadow, resetCamera } = apiRef.current;
    const hasColors = !!geometry.attributes.color;
    mesh.geometry = geometry;
    mesh.material.color.set(hasColors ? '#ffffff' : color || '#ffffff');
    mesh.material.vertexColors = hasColors;
    mesh.material.needsUpdate = true;

    geometry.computeBoundingBox();
    floor.position.y = geometry.boundingBox.min.y - 0.04;
    shadow.position.y = floor.position.y + 0.009;
    resetCamera();
    onZoomRef.current(100);
  }, [geometry, color, reset]);

  useEffect(() => {
    if (!apiRef.current) return;
    apiRef.current.mesh.material.wireframe = wire;
    apiRef.current.floor.visible = grid;
    apiRef.current.controls.autoRotate = spin;
  }, [wire, grid, spin]);

  return <div ref={hostRef} className="render-host">{error && <p>{error}</p>}</div>;
}
