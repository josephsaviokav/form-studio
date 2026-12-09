import * as THREE from 'three';
import { zipSync, strToU8 } from 'fflate';

export const DEFAULT_GPU_ENDPOINT =
  process.env.NEXT_PUBLIC_GPU_API_URL || 'http://127.0.0.1:8000';

/**
 * Probe the local Python/CUDA reconstruction server.
 * Returns health metadata or null if the server is offline.
 */
export async function checkGpuServer(endpoint = DEFAULT_GPU_ENDPOINT) {
  try {
    const res = await fetch(`${endpoint}/health`, {
      method: 'GET',
      signal: AbortSignal.timeout(2500),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return data?.ok ? data : null;
  } catch {
    return null;
  }
}

/**
 * Reconstruct a watertight, depth-guided 3D model using the local CUDA server.
 */
export async function reconstructGpu(
  urls,
  {
    quality = 'standard',
    layout = 'side',
    useDepth = true,
    depthStrength = 0.55,
    hasBottom = false,
    endpoint = DEFAULT_GPU_ENDPOINT,
  } = {},
) {
  if (!Array.isArray(urls) || urls.length < 3 || urls.length > 5 || (hasBottom && urls.length < 4)) {
    throw new Error('Add three to five views to build a model.');
  }

  const formData = new FormData();
  const blobs = await Promise.all(urls.map(url => fetch(url).then(r => r.blob())));
  blobs.forEach((blob, idx) => {
    const ext = blob.type === 'image/png' ? 'png' : blob.type === 'image/webp' ? 'webp' : 'jpg';
    formData.append('files', blob, `view-${idx}.${ext}`);
  });
  formData.append('has_bottom', String(hasBottom || urls.length === 5));
  formData.append('quality', String(quality));
  formData.append('layout', String(layout));
  formData.append('use_depth', String(Boolean(useDepth)));
  formData.append('depth_strength', String(depthStrength));

  const res = await fetch(`${endpoint}/reconstruct`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    let message = `GPU server returned HTTP ${res.status}.`;
    try {
      const payload = await res.json();
      if (payload?.detail) message = payload.detail;
    } catch {
      // Ignore non-JSON error payloads.
    }
    throw new Error(message);
  }

  let meta = null;
  const rawMeta = res.headers.get('X-Reconstruction-Meta');
  if (rawMeta) {
    try {
      meta = JSON.parse(rawMeta);
    } catch {
      meta = null;
    }
  }

  const buffer = await res.arrayBuffer();
  const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
  const gltf = await new GLTFLoader().parseAsync(buffer, '');

  let extracted = null;
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse(obj => {
    if (!extracted && obj.isMesh && obj.geometry) {
      extracted = obj.geometry.clone();
      extracted.applyMatrix4(obj.matrixWorld);
    }
    if (obj.isMesh) {
      obj.geometry?.dispose();
      if (Array.isArray(obj.material)) {
        obj.material.forEach(mat => mat?.dispose());
      } else {
        obj.material?.dispose();
      }
    }
  });

  if (!extracted) {
    throw new Error('The GPU server returned a GLB file without mesh geometry.');
  }
  if (!extracted.getAttribute('normal')) {
    extracted.computeVertexNormals();
  }
  extracted.computeBoundingBox();

  return { geometry: extracted, meta };
}

async function silhouette(url) {
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    throw new Error('One of the photos could not be read. Try a JPEG, PNG or WebP image.');
  }

  const ratio = Math.min(1, 700 / Math.max(image.width, image.height));
  const w = Math.max(1, Math.round(image.width * ratio));
  const h = Math.max(1, Math.round(image.height * ratio));
  if (Math.min(w, h) < 12) {
    throw new Error('Use a larger photo with the entire object in frame.');
  }

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, w, h);
  const pixels = ctx.getImageData(0, 0, w, h).data;

  const border = [];
  for (let x = 0; x < w; x++) border.push(4 * x, 4 * ((h - 1) * w + x));
  for (let y = 1; y < h - 1; y++) border.push(4 * y * w, 4 * (y * w + w - 1));

  const median = values => values.sort((a, b) => a - b)[values.length >> 1];
  const transparent = border.filter(i => pixels[i + 3] < 32).length > border.length / 2;
  const bg = [0, 1, 2].map(c => median(border.map(i => pixels[i + c])));
  const distance = i => Math.hypot(pixels[i] - bg[0], pixels[i + 1] - bg[1], pixels[i + 2] - bg[2]);
  const threshold = Math.min(95, Math.max(28, 2.6 * median(border.map(distance))));

  const mask = new Uint8Array(w * h);
  for (let i = 0; i < mask.length; i++) {
    mask[i] = pixels[4 * i + 3] > 64 && (transparent || distance(4 * i) > threshold) ? 1 : 0;
  }

  // Keep the main connected silhouette to suppress background speckles.
  const queue = new Int32Array(w * h);
  let main = [];
  for (let p = 0; p < mask.length; p++) {
    if (mask[p] !== 1) continue;
    let count = 1;
    queue[0] = p;
    mask[p] = 2;
    for (let j = 0; j < count; j++) {
      const k = queue[j];
      const x = k % w;
      const y = (k - x) / w;
      if (x > 0 && mask[k - 1] === 1) { mask[k - 1] = 2; queue[count++] = k - 1; }
      if (x < w - 1 && mask[k + 1] === 1) { mask[k + 1] = 2; queue[count++] = k + 1; }
      if (y > 0 && mask[k - w] === 1) { mask[k - w] = 2; queue[count++] = k - w; }
      if (y < h - 1 && mask[k + w] === 1) { mask[k + w] = 2; queue[count++] = k + w; }
    }
    if (count > main.length) main = queue.slice(0, count);
  }

  if (main.length < w * h * 0.008 || main.length > w * h * 0.94) {
    throw new Error('The object outline was unclear. Use a plain, contrasting background and leave space around the object.');
  }

  mask.fill(0);
  let x0 = w, x1 = 0, y0 = h, y1 = 0;
  for (const p of main) {
    mask[p] = 1;
    const x = p % w;
    const y = Math.floor(p / w);
    x0 = Math.min(x, x0);
    x1 = Math.max(x, x1);
    y0 = Math.min(y, y0);
    y1 = Math.max(y, y1);
  }

  return { w, pixels, mask, x0, y0, x1, y1, aspect: (x1 - x0 + 1) / (y1 - y0 + 1) };
}

const directions = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const faces = [
  [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
  [[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]],
  [[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]],
  [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
  [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
  [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
];

/**
 * Browser-only CPU fallback reconstruction using visual-hull voxel carving.
 */
export async function reconstruct(urls, quality = 'standard', layout = 'side', hasBottom = false) {
  if (!Array.isArray(urls) || urls.length < 3 || urls.length > 5 || (hasBottom && urls.length < 4)) {
    throw new Error('Add three to five views to build a model.');
  }
  const photos = await Promise.all(urls.map(silhouette));
  const overhead = layout === 'top';
  const viewNames = (overhead ? ['front', 'right', 'top', 'back', 'bottom'] : ['front', 'right', 'back', 'left', 'bottom']).slice(0, photos.length);
  if (hasBottom) viewNames[photos.length - 1] = 'bottom';
  const back = photos[viewNames.indexOf('back')];
  const width = back ? (photos[0].aspect + back.aspect) / 2 : photos[0].aspect;
  const depth = viewNames.includes('left') ? (photos[1].aspect + photos[3].aspect) / 2 : photos[1].aspect;
  const resolution = ({ draft: 40, high: 112 })[String(quality).toLowerCase()] || 76;
  const step = Math.max(width, depth, 1) / resolution;
  const counts = [width, 1, depth].map(v => Math.max(4, Math.round(v / step)));
  const [nx, ny, nz] = counts;
  const occupied = new Uint8Array(nx * ny * nz);
  const id = (x, y, z) => x + nx * (y + ny * z);

  // Precompute separable projection offsets so carving needs only mask lookups.
  const projections = photos.map((p, i) => {
    const view = viewNames[i];
    const column = (x, z) => view === 'right' ? 1 - z : (view === 'back' || view === 'bottom') ? 1 - x : view === 'left' ? z : x;
    const row = (y, z) => (view === 'top' || view === 'bottom') ? z : 1 - y;
    const px = u => Math.round(p.x0 + u * (p.x1 - p.x0));
    const py = v => Math.round(p.y0 + v * (p.y1 - p.y0)) * p.w;
    const columns = Int32Array.from({ length: nx * nz }, (_, k) =>
      px(column((k % nx + 0.5) / nx, (Math.floor(k / nx) + 0.5) / nz))
    );
    const rows = Int32Array.from({ length: ny * nz }, (_, k) =>
      py(row((k % ny + 0.5) / ny, (Math.floor(k / ny) + 0.5) / nz))
    );
    return { columns, rows, pixel: (x, y, z) => px(column(x, z)) + py(row(y, z)) };
  });

  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        occupied[id(x, y, z)] = photos.every((_, i) => {
          const projection = projections[i];
          return photos[i].mask[projection.columns[x + nx * z] + projection.rows[y + ny * z]];
        }) ? 1 : 0;
      }
    }
  }

  const vertices = [];
  const triangles = [];
  const neighbors = [];
  const lookup = new Map();

  function vertex(x, y, z) {
    const key = x + (nx + 1) * (y + (ny + 1) * z);
    if (lookup.has(key)) return lookup.get(key);
    const idx = vertices.length / 3;
    lookup.set(key, idx);
    vertices.push(x, y, z);
    neighbors.push(new Set());
    return idx;
  }

  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        if (!occupied[id(x, y, z)]) continue;
        directions.forEach(([dx, dy, dz], f) => {
          const a = x + dx;
          const b = y + dy;
          const c = z + dz;
          if (a >= 0 && a < nx && b >= 0 && b < ny && c >= 0 && c < nz && occupied[id(a, b, c)]) return;
          const face = faces[f].map(([i, j, k]) => vertex(x + i, y + j, z + k));
          triangles.push(face[0], face[1], face[2], face[0], face[2], face[3]);
          face.forEach((v, i) => {
            const n = face[(i + 1) % 4];
            neighbors[v].add(n);
            neighbors[n].add(v);
          });
        });
      }
    }
  }

  if (!triangles.length) {
    throw new Error('The outlines did not overlap. Retake the views at the same height.');
  }

  let points = new Float32Array(vertices);
  for (let pass = 0; pass < 4; pass++) {
    const next = new Float32Array(points);
    neighbors.forEach((ns, v) => {
      for (const n of ns) {
        for (let a = 0; a < 3; a++) {
          next[3 * v + a] += (0.5 * (points[3 * n + a] - points[3 * v + a])) / ns.size;
        }
      }
    });
    points = next;
  }

  const geom = new THREE.BufferGeometry();
  geom.setIndex(triangles);
  geom.setAttribute('position', new THREE.BufferAttribute(points, 3));
  geom.computeVertexNormals();

  const normals = geom.getAttribute('normal');
  const colors = [];
  const color = new THREE.Color();
  for (let v = 0; v < points.length / 3; v++) {
    const weights = {front: normals.getZ(v), right: normals.getX(v), top: normals.getY(v),
      back: -normals.getZ(v), left: -normals.getX(v), bottom: -normals.getY(v)};
    let r = 0, g = 0, b = 0, total = 0;
    photos.forEach((photo, i) => {
      const p = projections[i].pixel(points[3 * v] / nx, points[3 * v + 1] / ny, points[3 * v + 2] / nz);
      if (!photo.mask[p]) return;
      const weight = 0.03 + Math.max(0, weights[viewNames[i]]) ** 3;
      color.setRGB(
        photo.pixels[p * 4] / 255,
        photo.pixels[p * 4 + 1] / 255,
        photo.pixels[p * 4 + 2] / 255,
        THREE.SRGBColorSpace,
      );
      r += color.r * weight;
      g += color.g * weight;
      b += color.b * weight;
      total += weight;
    });
    colors.push(...(total ? [r / total, g / total, b / total] : [0.4, 0.4, 0.4]));
  }

  geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geom.scale(width / nx, 1 / ny, depth / nz);
  geom.center();
  geom.computeBoundingBox();
  const size = geom.boundingBox.getSize(new THREE.Vector3());
  const scale = 3 / Math.max(size.x, size.y, size.z);
  geom.scale(scale, scale, scale);
  return geom;
}

function printPackage(geometry, height) {
  if (!Number.isFinite(height) || height <= 0) {
    throw new Error('Enter a positive print height in millimetres.');
  }
  geometry.computeBoundingBox();
  const bounds = geometry.boundingBox;
  const dy = bounds.max.y - bounds.min.y;
  if (!(dy > 0)) {
    throw new Error('The model has no printable height.');
  }
  const scale = height / dy;
  const pos = geometry.getAttribute('position');
  const index = geometry.index;
  const vertices = [];
  const lookup = new Map();
  const remap = [];

  for (let i = 0; i < pos.count; i++) {
    // Z is vertical on the print bed. Rotate around X to preserve winding.
    const xyz = [
      pos.getX(i) * scale,
      -pos.getZ(i) * scale,
      (pos.getY(i) - bounds.min.y) * scale,
    ];
    const key = [pos.getX(i), pos.getY(i), pos.getZ(i)]
      .map(v => Math.round((v / dy) * 1e7))
      .join(',');
    if (!lookup.has(key)) {
      lookup.set(key, vertices.length);
      vertices.push(xyz);
    }
    remap[i] = lookup.get(key);
  }

  const tris = [];
  const edges = new Map();
  const links = new Map();
  const triVertexCount = index?.count ?? pos.count;

  for (let i = 0; i < triVertexCount; i += 3) {
    const face = [0, 1, 2].map(j => remap[index ? index.getX(i + j) : i + j]);
    if (new Set(face).size < 3) continue;
    tris.push(face);
    face.forEach((a, j) => {
      const b = face[(j + 1) % 3];
      const c = face[(j + 2) % 3];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      const [count, balance] = edges.get(key) || [0, 0];
      edges.set(key, [count + 1, balance + (a < b ? 1 : -1)]);
      if (!links.has(a)) links.set(a, new Map());
      links.get(a).set(b, c);
    });
  }

  const invalidVertex = ring => {
    const first = ring.keys().next().value;
    let v = first;
    let n = 0;
    do {
      v = ring.get(v);
      n++;
    } while (v !== first && v !== undefined && n <= ring.size);
    return v !== first || n !== ring.size;
  };

  if (
    !tris.length ||
    [...edges.values()].some(([n, b]) => n !== 2 || b !== 0) ||
    [...links.values()].some(invalidVertex)
  ) {
    throw new Error('This mesh has an open or pinched surface. Try clearer photos or GPU reconstruction before exporting for print.');
  }

  const model =
    '<?xml version="1.0" encoding="UTF-8"?>' +
    '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">' +
    '<resources><object id="1" type="model"><mesh><vertices>' +
    vertices.map(([x, y, z]) => `<vertex x="${x.toFixed(6)}" y="${y.toFixed(6)}" z="${z.toFixed(6)}"/>`).join('') +
    '</vertices><triangles>' +
    tris.map(([a, b, c]) => `<triangle v1="${a}" v2="${b}" v3="${c}"/>`).join('') +
    '</triangles></mesh></object></resources><build><item objectid="1"/></build></model>';

  const files = {
    '[Content_Types].xml':
      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
      '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>' +
      '</Types>',
    '_rels/.rels':
      '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
      '<Relationship Target="/3D/3dmodel.model" Id="model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>' +
      '</Relationships>',
    '3D/3dmodel.model': model,
  };

  return new Blob(
    [zipSync(Object.fromEntries(Object.entries(files).map(([key, v]) => [key, strToU8(v)])))],
    { type: 'model/3mf' },
  );
}

export async function downloadModel(geometry, color, name, format, heightMM) {
  const ext = String(format).toLowerCase().replace(/^\./, '');
  let blob;

  if (ext === '3mf') {
    blob = printPackage(geometry, Number(heightMM));
  } else if (ext === 'glb') {
    const vertexColors = !!geometry.getAttribute('color');
    const material = new THREE.MeshStandardMaterial({
      color: vertexColors ? 0xffffff : color,
      vertexColors,
      roughness: 0.48,
      metalness: 0.08,
    });
    try {
      const mesh = new THREE.Mesh(geometry, material);
      mesh.name = String(name);
      if (heightMM !== undefined && heightMM !== null) {
        const height = Number(heightMM);
        geometry.computeBoundingBox();
        const modelHeight = geometry.boundingBox.max.y - geometry.boundingBox.min.y;
        if (!Number.isFinite(height) || height <= 0 || !(modelHeight > 0)) {
          throw new Error('Enter a positive model height in millimetres.');
        }
        mesh.scale.setScalar(height / (1000 * modelHeight));
      }
      const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
      const binary = await new GLTFExporter().parseAsync(mesh, { binary: true });
      blob = new Blob([binary], { type: 'model/gltf-binary' });
    } finally {
      material.dispose();
    }
  } else {
    throw new Error('Choose GLB or 3MF to export.');
  }

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${String(name || 'object').replace(/[^\w.-]+/g, '-') || 'object'}.${ext}`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
