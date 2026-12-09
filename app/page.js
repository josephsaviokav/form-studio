'use client';

import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  Box,
  Boxes,
  Check,
  ChevronRight,
  CircleHelp,
  Cpu,
  Download,
  Expand,
  Focus,
  Grid2X2,
  Layers3,
  Library,
  MousePointer2,
  PanelTop,
  Plus,
  RefreshCw,
  RotateCw,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import Viewport from './Viewport';
import { sampleGeometry, samples } from '../lib/samples';
import {
  checkGpuServer,
  downloadModel,
  reconstruct,
  reconstructGpu,
} from '../lib/model';

const ACCEPTED_MIME = ['image/png', 'image/jpeg', 'image/webp'];
const MAX_PHOTO_BYTES = 12 * 1024 * 1024;

function Tool({ title, onClick, active, children }) {
  return (
    <button
      type="button"
      className={`iconbtn ${active ? 'selected' : ''}`}
      title={title}
      aria-label={title}
      aria-pressed={typeof active === 'boolean' ? active : undefined}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

function Logo() {
  return (
    <svg viewBox="0 0 38 38" width="38" height="38" fill="none" aria-hidden="true">
      <path d="m18 2 15 8-15 8L3 10z" fill="#ff813e" />
      <path d="m3 14 15 8 15-8v7l-15 8-15-8z" fill="#ff7536" />
      <path d="m3 25 15 8v5L3 30z" fill="#f07839" />
    </svg>
  );
}

export default function Page() {
  const [sampleIdx, setSampleIdx] = useState(0);
  const [geometry, setGeometry] = useState(null);
  const [modelName, setModelName] = useState('Torus Knot');
  const [thumbs, setThumbs] = useState([]);
  const [wire, setWire] = useState(false);
  const [grid, setGrid] = useState(true);
  const [spin, setSpin] = useState(false);
  const [resetTick, setResetTick] = useState(0);
  const [zoom, setZoom] = useState(100);
  const [focusView, setFocusView] = useState(false);
  const [activeNav, setActiveNav] = useState('workspace');

  const [photos, setPhotos] = useState([null, null, null, null, null]);
  const [layout, setLayout] = useState('top');
  const [quality, setQuality] = useState('standard');
  const [engine, setEngine] = useState('cpu');
  const [gpuInfo, setGpuInfo] = useState(null);
  const [gpuChecking, setGpuChecking] = useState(true);
  const [useDepth, setUseDepth] = useState(true);
  const [depthStrength, setDepthStrength] = useState(0.55);
  const [modelMeta, setModelMeta] = useState(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [dragTarget, setDragTarget] = useState(-1);

  const [modal, setModal] = useState('');
  const [exportFormat, setExportFormat] = useState('glb');
  const [exportName, setExportName] = useState('Torus Knot');
  const [heightMM, setHeightMM] = useState('100');
  const [saving, setSaving] = useState(false);
  const [exportError, setExportError] = useState('');

  const fileInputRef = useRef(null);
  const targetSlotRef = useRef(-1);
  const urlsRef = useRef(new Set());
  const libraryRef = useRef(null);
  const dialogRef = useRef(null);

  const modalTitleId = useId();
  const angles = layout === 'top' ? ['Front', 'Right', 'Top', 'Back', 'Bottom'] : ['Front', 'Right', 'Back', 'Left', 'Bottom'];
  const photoCount = photos.filter(Boolean).length;
  const readyToGenerate = photos.slice(0, 3).every(Boolean);

  const refreshGpuStatus = useCallback(async (quiet = false) => {
    if (!quiet) setGpuChecking(true);
    const info = await checkGpuServer();
    setGpuInfo(info);
    setEngine(prev => {
      if (info && prev === 'cpu') return 'gpu';
      if (!info) return 'cpu';
      return prev;
    });
    if (!quiet) setGpuChecking(false);
    return info;
  }, []);

  useEffect(() => {
    setGeometry(sampleGeometry(0));
    refreshGpuStatus();
    const onFocus = () => refreshGpuStatus(true);
    window.addEventListener('focus', onFocus);
    const urls = urlsRef.current;
    return () => {
      window.removeEventListener('focus', onFocus);
      urls.forEach(u => URL.revokeObjectURL(u));
      urls.clear();
    };
  }, [refreshGpuStatus]);

  useEffect(() => () => {
    geometry?.dispose();
  }, [geometry]);

  // Escape exits expanded viewport only when no native modal <dialog> is open.
  useEffect(() => {
    const onKeyDown = e => {
      if (e.key === 'Escape' && !modal && focusView) {
        setFocusView(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [modal, focusView]);

  // Sync native <dialog> top-layer modal open/close state.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (modal && !dialog.open) {
      dialog.showModal();
    } else if (!modal && dialog.open) {
      dialog.close();
    }
  }, [modal]);

  // Fallback light-dismiss for browsers lacking <dialog closedby="any"> (e.g. Safari).
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const outside = e => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = e => { pressedOutside = dialog.open && outside(e); };
    const onUp = e => { if (pressedOutside && dialog.open && outside(e)) dialog.close(); };

    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  function revokeUrl(url) {
    if (!url) return;
    URL.revokeObjectURL(url);
    urlsRef.current.delete(url);
  }

  function selectSample(index) {
    setGeometry(sampleGeometry(index));
    setSampleIdx(index);
    setModelName(samples[index].name);
    setModelMeta(null);
    setError('');
    setWire(false);
  }

  function choosePhotos(slot = -1) {
    targetSlotRef.current = slot;
    if (fileInputRef.current) {
      fileInputRef.current.multiple = slot < 0;
      fileInputRef.current.click();
    }
  }

  async function addPhotos(files, at = -1) {
    if (busy || !files?.length) return;
    const next = [...photos];
    let problem = '';

    for (const file of files) {
      const k = at >= 0 ? at : next.findIndex(p => !p);
      if (k < 0) {
        problem = 'All five views are filled.';
        break;
      }
      if (!ACCEPTED_MIME.includes(file.type) || file.size > MAX_PHOTO_BYTES) {
        problem = 'Choose a JPG, PNG or WebP image under 12 MB.';
        continue;
      }
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.src = url;
      try {
        await img.decode();
      } catch {
        URL.revokeObjectURL(url);
        problem = 'This image could not be opened.';
        continue;
      }
      if (next[k]?.url) revokeUrl(next[k].url);
      urlsRef.current.add(url);
      next[k] = { url, name: file.name };
      if (at >= 0) break;
    }

    setPhotos(next);
    setError(problem);
  }

  function removePhoto(index) {
    setPhotos(prev => {
      const target = prev[index];
      if (target?.url) revokeUrl(target.url);
      return prev.map((p, j) => (j === index ? null : p));
    });
  }

  function handleLayoutChange(nextLayout) {
    setLayout(nextLayout);
    setPhotos(([front, right, third, fourth, bottom]) => {
      if (nextLayout === 'top') {
        if (fourth?.url) revokeUrl(fourth.url);
        return [front, right, null, third, bottom];
      }
      if (third?.url) revokeUrl(third.url);
      return [front, right, fourth, null, bottom];
    });
    setError('');
  }

  async function generateModel() {
    setBusy(true);
    setError('');
    const activeUrls = photos.filter(Boolean).map(p => p.url);
    const derivedName = photos[0]?.name?.replace(/\.[^.]+$/, '') || 'Reconstructed object';

    try {
      if (engine === 'gpu') {
        if (photos[4] && !gpuInfo?.supports_bottom_view) {
          throw new Error('Restart the updated local GPU backend and refresh its status to use a bottom photo.');
        }
        const result = await reconstructGpu(activeUrls, {
          quality,
          layout,
          useDepth,
          depthStrength,
          hasBottom: Boolean(photos[4]),
        });
        setGeometry(result.geometry);
        setModelMeta(result.meta);
      } else {
        await new Promise(resolve => setTimeout(resolve, 35));
        const geom = await reconstruct(activeUrls, quality, layout, Boolean(photos[4]));
        setGeometry(geom);
        setModelMeta({
          vertices: geom.getAttribute('position')?.count || 0,
          triangles: (geom.index?.count || geom.getAttribute('position')?.count || 0) / 3,
          device: 'cpu-browser',
        });
      }
      setSampleIdx(-1);
      setModelName(derivedName);
      setWire(false);
    } catch (err) {
      setError(err.message || 'Model generation failed.');
    } finally {
      setBusy(false);
    }
  }

  function openExportModal() {
    setExportError('');
    setExportName(modelName);
    setModal('export');
  }

  async function handleExport() {
    setSaving(true);
    setExportError('');
    try {
      const activeColor = sampleIdx >= 0 ? samples[sampleIdx].color : '#ffffff';
      await downloadModel(geometry, activeColor, exportName || modelName, exportFormat, Number(heightMM));
      setModal('');
    } catch (err) {
      setExportError(err.message || 'Export failed.');
    } finally {
      setSaving(false);
    }
  }

  const gpuAvailable = Boolean(gpuInfo);
  const usingGpu = engine === 'gpu' && gpuAvailable;

  return (
    <>
      <header>
        <a
          href="#top"
          className="brand"
          aria-label="Form Studio home"
          onClick={e => {
            e.preventDefault();
            setActiveNav('workspace');
            window.scrollTo({ top: 0, behavior: 'smooth' });
          }}
        >
          <Logo />
          <strong>
            Form<span>Studio</span>
          </strong>
        </a>

        <nav aria-label="Workspace">
          <button
            type="button"
            className={activeNav === 'workspace' ? 'navactive' : ''}
            onClick={() => {
              setActiveNav('workspace');
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
          >
            <PanelTop aria-hidden="true" /> Workspace
          </button>
          <button
            type="button"
            className={activeNav === 'library' ? 'navactive' : ''}
            onClick={() => {
              setActiveNav('library');
              libraryRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }}
          >
            <Library aria-hidden="true" /> Library
          </button>
        </nav>

        <div className="headright">
          <button type="button" className="help" onClick={() => setModal('guide')}>
            <CircleHelp aria-hidden="true" /> Quick guide
          </button>
          <div className="avatar" title="Local workspace" aria-hidden="true">
            FS
          </div>
        </div>
      </header>

      <main id="top">
        <div className="crumb">
          Workspace <ChevronRight size={13} aria-hidden="true" /> <b>Reconstruction</b>
        </div>

        <div className="intro">
          <div>
            <h1>Reconstruction studio</h1>
            <p>Turn reference photos into a watertight 3D model you can explore and export.</p>
          </div>
          <button type="button" className="export" onClick={openExportModal} disabled={!geometry}>
            <Download size={16} aria-hidden="true" /> Export model
          </button>
        </div>

        <div className="workspace">
          <section className={`viewer panel ${focusView ? 'fullscreen' : ''}`} aria-label="3D Viewport">
            <div className="panelbar">
              <h2>
                <Box className="accent" aria-hidden="true" /> 3D viewport
              </h2>
              <div className="viewtools">
                <button type="button" className={`mode ${!wire ? 'on' : ''}`} onClick={() => setWire(false)}>
                  <Box aria-hidden="true" /> Solid
                </button>
                <button type="button" className={`mode ${wire ? 'on' : ''}`} onClick={() => setWire(true)}>
                  <Boxes aria-hidden="true" /> Wireframe
                </button>
                <span className="tool-divider" aria-hidden="true" />
                <Tool
                  title={focusView ? 'Exit expanded view' : 'Expand viewport'}
                  onClick={() => setFocusView(prev => !prev)}
                >
                  {focusView ? <X aria-hidden="true" /> : <Expand aria-hidden="true" />}
                </Tool>
              </div>
            </div>

            <div className="canvas">
              <Viewport
                geometry={geometry}
                color={samples[sampleIdx]?.color}
                wire={wire}
                grid={grid}
                spin={spin}
                reset={resetTick}
                onThumbs={setThumbs}
                onZoom={setZoom}
              />

              <div className="viewtag">
                <span className="tag-dot" aria-hidden="true" /> Perspective
              </div>

              <div className="sidecontrols">
                <Tool title="Toggle grid" active={grid} onClick={() => setGrid(prev => !prev)}>
                  <Grid2X2 aria-hidden="true" />
                </Tool>
                <Tool title="Auto rotate" active={spin} onClick={() => setSpin(prev => !prev)}>
                  <RotateCw aria-hidden="true" />
                </Tool>
                <Tool title="Reset view" onClick={() => setResetTick(prev => prev + 1)}>
                  <Focus aria-hidden="true" />
                </Tool>
              </div>

              <div className="objectlabel">
                <small>{sampleIdx >= 0 ? 'SAMPLE MODEL' : usingGpu || modelMeta?.device === 'cuda' ? 'GPU RECONSTRUCTION' : 'GENERATED MODEL'}</small>
                <h3>{modelName}</h3>
                {modelMeta && (
                  <p className="meshstats">
                    {modelMeta.triangles.toLocaleString()} tris
                    {modelMeta.watertight ? ' · Watertight 3MF ready' : ''}
                  </p>
                )}
              </div>

              <div className="axes" role="img" aria-label="3D axes: X right, Y up, Z forward">
                <svg viewBox="0 0 56 52" aria-hidden="true">
                  <g fill="none" strokeWidth="1.5">
                    <path d="M26 31V9" stroke="#9bd8a0" />
                    <path d="m26 31 18 9" stroke="#ee8f7f" />
                    <path d="m26 31-17 9" stroke="#88ace3" />
                  </g>
                  <g fontSize="9" fontFamily="monospace">
                    <text x="23" y="8" fill="#9bd8a0">Y</text>
                    <text x="45" y="44" fill="#ee8f7f">X</text>
                    <text x="2" y="45" fill="#88ace3">Z</text>
                  </g>
                </svg>
              </div>
            </div>

            <div className="viewfoot">
              <span>
                <MousePointer2 aria-hidden="true" /> Drag to orbit <span className="sep" aria-hidden="true">·</span> Scroll to zoom
              </span>
              <span>{zoom}%</span>
            </div>
          </section>

          <aside className="panel inputs">
            <div className="panelbar">
              <h2>
                <SlidersHorizontal className="accent" aria-hidden="true" /> Model setup
              </h2>
              <button
                type="button"
                className={`gpupill ${gpuAvailable ? 'online' : 'offline'}`}
                onClick={() => refreshGpuStatus(false)}
                disabled={gpuChecking}
                title={
                  gpuAvailable
                    ? `${gpuInfo.gpu_name || 'CUDA GPU'} connected (${gpuInfo.vram_mb || '?'} MB VRAM). Click to recheck.`
                    : 'Local Python CUDA server not detected on port 8000. Click to retry.'
                }
              >
                <Cpu size={12} aria-hidden="true" />
                {gpuChecking
                  ? 'Checking GPU…'
                  : gpuAvailable
                    ? gpuInfo.gpu_name?.replace('NVIDIA GeForce ', '') || 'GPU ready'
                    : 'CPU fallback'}
                <RefreshCw size={11} aria-hidden="true" />
              </button>
            </div>

            <div className="formarea">
              <div className="fieldtitle">
                <h3>Reference photos</h3>
                <small>{photoCount} / 5</small>
              </div>

              <div className="settings">
                <label htmlFor="capture">Photo angles</label>
                <select
                  id="capture"
                  disabled={busy}
                  value={layout}
                  onChange={e => handleLayoutChange(e.target.value)}
                >
                  <option value="top">Include top view</option>
                  <option value="side">Side views</option>
                </select>
              </div>

              <p>
                {layout === 'top'
                  ? 'Add front, right and top photos. In the top photo, point the object’s front toward the bottom edge. Back and bottom are optional.'
                  : 'Add front, right and back photos. Left and bottom are optional.'} For Bottom, roll the object upside down and keep its front edge toward the bottom of the photo.
              </p>

              <button
                type="button"
                disabled={busy}
                className={`drop ${dragTarget === -2 ? 'drag' : ''}`}
                onClick={() => choosePhotos(-1)}
                onDragOver={e => {
                  e.preventDefault();
                  setDragTarget(-2);
                }}
                onDragLeave={() => setDragTarget(-1)}
                onDrop={e => {
                  e.preventDefault();
                  setDragTarget(-1);
                  addPhotos([...e.dataTransfer.files]);
                }}
              >
                <div className="uploadicon">
                  <Upload aria-hidden="true" />
                </div>
                <b>Drop your photos here</b>
                <span>
                  or <u>browse files</u>
                </span>
                <small>JPG, PNG, WEBP · 12 MB each</small>
              </button>

              <input
                hidden
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={e => {
                  addPhotos([...(e.target.files || [])], targetSlotRef.current);
                  e.target.value = '';
                }}
              />

              <div className="slots">
                {angles.map((angle, i) => (
                  <div
                    key={angle}
                    className={dragTarget === i ? 'slot-drag' : ''}
                    onDragOver={e => {
                      e.preventDefault();
                      setDragTarget(i);
                    }}
                    onDragLeave={() => setDragTarget(-1)}
                    onDrop={e => {
                      e.preventDefault();
                      setDragTarget(-1);
                      addPhotos([...e.dataTransfer.files], i);
                    }}
                  >
                    <button
                      type="button"
                      disabled={busy}
                      title={`Upload ${angle} view`}
                      aria-label={`Upload ${angle} view`}
                      onClick={() => choosePhotos(i)}
                    >
                      {photos[i] ? (
                        <img src={photos[i].url} alt={`${angle} reference`} />
                      ) : (
                        <Plus aria-hidden="true" />
                      )}
                    </button>
                    {photos[i] && (
                      <button
                        type="button"
                        disabled={busy}
                        className="remove"
                        aria-label={`Remove ${angle}`}
                        onClick={() => removePhoto(i)}
                      >
                        <X aria-hidden="true" />
                      </button>
                    )}
                    <small>{angle}</small>
                  </div>
                ))}
              </div>

              <div className="settings">
                <label htmlFor="engine">Compute engine</label>
                <select
                  id="engine"
                  disabled={busy}
                  value={engine}
                  onChange={e => setEngine(e.target.value)}
                >
                  <option value="gpu" disabled={!gpuAvailable}>
                    {gpuAvailable ? 'Local GPU (CUDA + AI)' : 'Local GPU (Offline)'}
                  </option>
                  <option value="cpu">Browser CPU (Basic)</option>
                </select>
              </div>

              {!gpuAvailable && !gpuChecking && (
                <p className="enginehint">
                  GPU server offline on port 8000. Run <code>npm run gpu</code> and click{' '}
                  <b>CPU fallback</b> to connect.
                </p>
              )}

              <div className="settings">
                <label htmlFor="quality">Mesh quality</label>
                <select
                  id="quality"
                  disabled={busy}
                  value={quality}
                  onChange={e => setQuality(e.target.value)}
                >
                  <option value="draft">Draft</option>
                  <option value="standard">Standard</option>
                  <option value="high">High</option>
                </select>
              </div>

              {usingGpu && (
                <div className="settings depthrow">
                  <label htmlFor="use-depth">AI depth carving</label>
                  <div className="depthcontrols">
                    <input
                      id="use-depth"
                      type="checkbox"
                      disabled={busy}
                      checked={useDepth}
                      onChange={e => setUseDepth(e.target.checked)}
                    />
                    {useDepth && (
                      <select
                        aria-label="Concavity strength"
                        disabled={busy}
                        value={depthStrength}
                        onChange={e => setDepthStrength(Number(e.target.value))}
                      >
                        <option value={0.35}>Subtle</option>
                        <option value={0.55}>Balanced</option>
                        <option value={0.8}>Strong</option>
                      </select>
                    )}
                  </div>
                </div>
              )}

              <button
                type="button"
                className="generate"
                disabled={busy || !readyToGenerate}
                onClick={generateModel}
              >
                {busy ? (
                  <progress className="loading-spinner" aria-label="Generating 3D model" />
                ) : (
                  <Sparkles aria-hidden="true" />
                )}
                {busy
                  ? usingGpu
                    ? 'Running GPU pipeline…'
                    : 'Generating mesh…'
                  : 'Generate model'}
              </button>

              {error && (
                <p className="error" role="alert">
                  {error}
                </p>
              )}
            </div>
          </aside>
        </div>

        <section className="library" ref={libraryRef}>
          <div className="libhead">
            <h2>
              <Layers3 aria-hidden="true" /> Sample library
            </h2>
            <span>{samples.length} models</span>
          </div>
          <div className="cards">
            {samples.map((s, i) => (
              <button
                type="button"
                key={s.name}
                className={`sample ${sampleIdx === i ? 'active' : ''}`}
                onClick={() => selectSample(i)}
                disabled={busy}
              >
                <div className="thumb">{thumbs[i] && <img src={thumbs[i]} alt="" />}</div>
                <div>
                  <b>{s.name}</b>
                  <small>{s.kind}</small>
                </div>
                {sampleIdx === i ? (
                  <span className="check" aria-hidden="true">
                    <Check />
                  </span>
                ) : (
                  <ChevronRight className="open" aria-hidden="true" />
                )}
              </button>
            ))}
          </div>
        </section>

        <footer>
          <span>
            <span className={`statusdot ${gpuAvailable ? 'online' : ''}`} aria-hidden="true" />{' '}
            {gpuAvailable
              ? `Local CUDA backend · ${gpuInfo.gpu_name}`
              : 'Local workspace · Browser mode'}
          </span>
          <span>
            Form Studio <span className="sep" aria-hidden="true">/</span> v1.1
          </span>
        </footer>
      </main>

      <dialog
        ref={dialogRef}
        closedby="any"
        aria-labelledby={modalTitleId}
        className="dialog panel"
        onClose={() => setModal('')}
      >
        <div className="panelbar">
          <h1 id={modalTitleId} className="dialog-heading">
            {modal === 'guide' ? <CircleHelp aria-hidden="true" /> : <Download aria-hidden="true" />}
            {modal === 'guide' ? 'Quick guide' : 'Export model'}
          </h1>
          <Tool title="Close dialog" onClick={() => setModal('')}>
            <X aria-hidden="true" />
          </Tool>
        </div>

        <div className="dialogbody">
          {modal === 'guide' ? (
            <>
              <h2>Photograph your object</h2>
              <p>
                Take level front and right photos, then either shoot straight down (front facing the bottom edge) or add back and left views. For an underside photo, roll the object upside down from left to right and keep its front edge toward the bottom of the frame. With the Local CUDA backend running, AI segmentation handles real-world backgrounds cleanly.
              </p>
              <h2>GPU reconstruction</h2>
              <p>
                The RTX 2050 pipeline runs RMBG-1.4 foreground masking, Depth Anything V2 concavity estimation, continuous SDF Marching Cubes, and Taubin smoothing to build watertight meshes.
              </p>
              <h2>Export your mesh</h2>
              <p>
                Choose GLB for a colored web model or 3MF for a verified watertight 3D print mesh. Enter the measured object height in millimeters to set its scale.
              </p>
              <button
                type="button"
                className="generate guide-close"
                autoFocus
                onClick={() => setModal('')}
              >
                Got it
              </button>
            </>
          ) : (
            <>
              <div className="formats" role="group" aria-label="Export format">
                {['glb', '3mf'].map(f => (
                  <button
                    type="button"
                    key={f}
                    aria-pressed={exportFormat === f}
                    className={exportFormat === f ? 'active' : ''}
                    onClick={() => setExportFormat(f)}
                  >
                    {f.toUpperCase()} <small>{f === 'glb' ? 'Web model' : 'Print mesh'}</small>
                  </button>
                ))}
              </div>

              <label htmlFor="export-name">
                File name
                <input
                  id="export-name"
                  type="text"
                  autoFocus
                  value={exportName}
                  onChange={e => setExportName(e.target.value)}
                />
              </label>

              <label htmlFor="export-height">
                Object height (mm)
                <input
                  id="export-height"
                  type="number"
                  min="0.01"
                  step="any"
                  value={heightMM}
                  onChange={e => setHeightMM(e.target.value)}
                />
              </label>

              {exportError && (
                <p role="alert" className="error">
                  {exportError}
                </p>
              )}

              <button
                type="button"
                className="generate"
                disabled={saving || !(Number(heightMM) > 0)}
                onClick={handleExport}
              >
                <Download aria-hidden="true" />
                {saving ? 'Preparing…' : `Download .${exportFormat}`}
              </button>
            </>
          )}
        </div>
      </dialog>
    </>
  );
}
