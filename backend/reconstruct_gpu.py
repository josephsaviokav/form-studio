"""GPU-accelerated multi-view 3D reconstruction pipeline for Form Studio.

Uses 4 GB-VRAM-friendly models on PyTorch CUDA:
  1. AI background segmentation (briaai/RMBG-1.4) with alpha/border fallback
  2. AI monocular depth estimation (depth-anything/Depth-Anything-V2-Small-hf)
  3. Continuous 3D Signed Distance Field (SDF) visual-hull + depth concavity fusion
  4. Lewiner Marching Cubes + Taubin smoothing + strict 3MF-manifold verification
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

# Keep HuggingFace / PyTorch caches on the workspace drive rather than C:\.
_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_CACHE_DIR / "torch"))
os.environ.setdefault("TMPDIR", str(_CACHE_DIR / "tmp"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F
import trimesh


QUALITY_RESOLUTIONS = {
    "draft": 96,
    "standard": 152,
    "high": 208,
}

VIEW_CONFIGS = {
    "top": ["front", "right", "top", "back", "bottom"],
    "side": ["front", "right", "back", "left", "bottom"],
}


@dataclass
class PreparedView:
    view_name: str
    rgb_crop: np.ndarray        # (H, W, 3) uint8
    mask_crop: np.ndarray       # (H, W) bool
    sdf_crop: np.ndarray        # (H, W) float32 in normalized physical units
    depth_crop: np.ndarray | None  # (H, W) float32 normalized [0, 1] (0=near, 1=far)
    pad_px: int
    aspect: float


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, num_features = ndimage.label(mask)
    if num_features <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    return labeled == best


def _clean_ai_mask(mask: np.ndarray) -> np.ndarray:
    """Remove isolated segmentation noise while preserving handles and through-holes."""
    foreground = _largest_component(mask)
    gaps = ndimage.binary_fill_holes(foreground) & ~foreground
    labels, count = ndimage.label(gaps)
    if count == 0:
        return foreground
    # Only repair enclosed specks of one or two pixels at segmentation resolution.
    small = np.bincount(labels.ravel()) <= 2
    small[0] = False
    return foreground | small[labels]


def _border_fallback_mask(rgba: np.ndarray) -> np.ndarray:
    """Fallback segmentation matching the browser border-color heuristic."""
    h, w, _ = rgba.shape
    border_pixels = np.concatenate([
        rgba[0, :, :],
        rgba[h - 1, :, :],
        rgba[1:h - 1, 0, :],
        rgba[1:h - 1, w - 1, :],
    ], axis=0)
    transparent = np.mean(border_pixels[:, 3] < 32) > 0.5
    if transparent:
        mask = rgba[:, :, 3] > 64
    else:
        bg = np.median(border_pixels[:, :3], axis=0)
        dist_border = np.linalg.norm(border_pixels[:, :3].astype(np.float32) - bg, axis=1)
        thresh = float(np.clip(2.6 * np.median(dist_border), 28.0, 95.0))
        dist_all = np.linalg.norm(rgba[:, :, :3].astype(np.float32) - bg, axis=2)
        mask = (rgba[:, :, 3] > 64) & (dist_all > thresh)
    return _largest_component(mask)


def _extract_first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            found = _extract_first_tensor(item)
            if found is not None:
                return found
    if isinstance(output, dict):
        for key in ("logits", "pred_masks", "predicted_depth"):
            if key in output and isinstance(output[key], torch.Tensor):
                return output[key]
        for val in output.values():
            found = _extract_first_tensor(val)
            if found is not None:
                return found
    raise RuntimeError("Unexpected model output structure.")


class GPURecontructor:
    """Lazy-loading manager for 4 GB-VRAM segmentation and depth models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._seg_model = None
        self._seg_error: str | None = None
        self._depth_processor = None
        self._depth_model = None
        self._depth_error: str | None = None

    def status(self) -> dict[str, Any]:
        gpu_name = None
        vram_mb = None
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_mb = round(props.total_memory / (1024 * 1024))
        return {
            "ok": True,
            "supports_bottom_view": True,
            "device": self.device.type,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "segmentation_loaded": self._seg_model is not None,
            "depth_loaded": self._depth_model is not None,
            "segmentation_error": self._seg_error,
            "depth_error": self._depth_error,
        }

    def _ensure_segmentation(self) -> None:
        if self._seg_model is not None or self._seg_error is not None:
            return
        try:
            from transformers import AutoModelForImageSegmentation, PreTrainedModel

            # RMBG-1.4 omits post_init(), leaving PreTrainedModel.all_tied_weights_keys unset in transformers 5.x.
            added_attr = False
            if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
                PreTrainedModel.all_tied_weights_keys = {}
                added_attr = True
            try:
                try:
                    model = AutoModelForImageSegmentation.from_pretrained(
                        "briaai/RMBG-1.4",
                        trust_remote_code=True,
                    )
                except Exception:
                    model = AutoModelForImageSegmentation.from_pretrained(
                        "briaai/RMBG-1.4",
                        trust_remote_code=True,
                        local_files_only=True,
                    )
            finally:
                if added_attr and hasattr(PreTrainedModel, "all_tied_weights_keys"):
                    delattr(PreTrainedModel, "all_tied_weights_keys")
            model.all_tied_weights_keys = {}
            model.eval()
            model.to(self.device, dtype=self.dtype)
            self._seg_model = model
        except Exception as exc:  # pragma: no cover - runtime fallback
            self._seg_error = f"RMBG-1.4 unavailable ({exc}); using fallback masking."

    def _ensure_depth(self) -> None:
        if self._depth_model is not None or self._depth_error is not None:
            return
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            model_id = "depth-anything/Depth-Anything-V2-Small-hf"
            try:
                self._depth_processor = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForDepthEstimation.from_pretrained(
                    model_id,
                    dtype=self.dtype,
                )
            except Exception:
                self._depth_processor = AutoImageProcessor.from_pretrained(
                    model_id,
                    local_files_only=True,
                )
                model = AutoModelForDepthEstimation.from_pretrained(
                    model_id,
                    dtype=self.dtype,
                    local_files_only=True,
                )
            model.eval()
            model.to(self.device)
            self._depth_model = model
        except Exception as exc:  # pragma: no cover - runtime fallback
            self._depth_error = f"Depth-Anything-V2 unavailable ({exc}); using silhouette SDF only."

    def segment_image(self, img_rgba: Image.Image) -> np.ndarray:
        """Return clean boolean foreground mask for an RGBA image."""
        rgba_np = np.asarray(img_rgba, dtype=np.uint8)
        h, w, _ = rgba_np.shape
        border_alpha = np.concatenate([
            rgba_np[0, :, 3],
            rgba_np[h - 1, :, 3],
            rgba_np[:, 0, 3],
            rgba_np[:, w - 1, 3],
        ])
        if np.mean(border_alpha < 32) > 0.5:
            mask = rgba_np[:, :, 3] > 64
            return _largest_component(mask)

        self._ensure_segmentation()
        if self._seg_model is None:
            return _border_fallback_mask(rgba_np)

        rgb_img = img_rgba.convert("RGB")
        resized = rgb_img.resize((1024, 1024), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        tensor = (tensor - 0.5).to(device=self.device, dtype=self.dtype)

        with torch.inference_mode():
            out = self._seg_model(tensor)
            pred = _extract_first_tensor(out).float()
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            pmin = float(pred.min())
            pmax = float(pred.max())
            if pmax - pmin > 1e-4:
                pred = (pred - pmin) / (pmax - pmin)
            prob = pred.detach().cpu().numpy()

        return _clean_ai_mask(prob > 0.5)

    def estimate_depth(self, img_rgb: Image.Image) -> np.ndarray | None:
        """Return relative distance map in [0, 1] (0=near, 1=far) matching image size."""
        self._ensure_depth()
        if self._depth_model is None or self._depth_processor is None:
            return None

        w, h = img_rgb.size
        inputs = self._depth_processor(images=img_rgb, return_tensors="pt")
        inputs = {
            k: v.to(device=self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            outputs = self._depth_model(**inputs)
            depth = outputs.predicted_depth.float()
            if depth.ndim == 3:
                depth = depth.unsqueeze(1)
            depth = F.interpolate(depth, size=(h, w), mode="bicubic", align_corners=False)[0, 0]
            disp = depth.detach().cpu().numpy()
        return disp

    def _prepare_view(
        self,
        raw_bytes: bytes,
        view_name: str,
        use_depth: bool,
    ) -> PreparedView:
        from io import BytesIO

        img = Image.open(BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img).convert("RGBA")
        max_dim = max(img.size)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            new_size = (max(16, round(img.width * scale)), max(16, round(img.height * scale)))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        w, h = img.size
        if min(w, h) < 16:
            raise ValueError("Use larger photos with the entire object clearly visible.")

        mask = self.segment_image(img)
        area = int(mask.sum())
        total = w * h
        if area < total * 0.006 or area > total * 0.96:
            raise ValueError(
                f"Could not isolate a clear object outline in the {view_name} photo."
            )

        disp = self.estimate_depth(img.convert("RGB")) if use_depth else None

        ys, xs = np.nonzero(mask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        cw = x1 - x0 + 1
        ch = y1 - y0 + 1
        aspect = cw / float(ch)

        pad = max(12, round(0.08 * max(cw, ch)))
        rgba_np = np.asarray(img, dtype=np.uint8)

        # Pad the tight crop with background so 2D SDF stays negative around all borders.
        crop_h = ch + 2 * pad
        crop_w = cw + 2 * pad
        mask_crop = np.zeros((crop_h, crop_w), dtype=bool)
        rgb_crop = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)

        src_x0 = max(0, x0 - pad)
        src_x1 = min(w - 1, x1 + pad)
        src_y0 = max(0, y0 - pad)
        src_y1 = min(h - 1, y1 + pad)
        dst_x0 = pad - (x0 - src_x0)
        dst_y0 = pad - (y0 - src_y0)
        sh = src_y1 - src_y0 + 1
        sw = src_x1 - src_x0 + 1

        mask_crop[dst_y0:dst_y0 + sh, dst_x0:dst_x0 + sw] = mask[src_y0:src_y1 + 1, src_x0:src_x1 + 1]
        rgb_crop[dst_y0:dst_y0 + sh, dst_x0:dst_x0 + sw] = rgba_np[src_y0:src_y1 + 1, src_x0:src_x1 + 1, :3]

        dist_in = ndimage.distance_transform_edt(mask_crop)
        dist_out = ndimage.distance_transform_edt(~mask_crop)
        # Signed distance normalized by crop height (1.0 = full object height).
        sdf_crop = ((dist_in - dist_out) / float(ch)).astype(np.float32)

        depth_crop: np.ndarray | None = None
        if disp is not None:
            fg_disp = disp[mask]
            p2, p98 = np.percentile(fg_disp, [2.0, 98.0])
            denom = max(float(p98 - p2), 1e-5)
            rel_dist = np.clip((p98 - disp) / denom, 0.0, 1.0).astype(np.float32)
            # Smooth depth noise gently before carving.
            rel_dist = ndimage.gaussian_filter(rel_dist, sigma=1.4)
            depth_crop = np.ones((crop_h, crop_w), dtype=np.float32)
            depth_crop[dst_y0:dst_y0 + sh, dst_x0:dst_x0 + sw] = rel_dist[src_y0:src_y1 + 1, src_x0:src_x1 + 1]

        return PreparedView(
            view_name=view_name,
            rgb_crop=rgb_crop,
            mask_crop=mask_crop,
            sdf_crop=sdf_crop,
            depth_crop=depth_crop,
            pad_px=pad,
            aspect=aspect,
        )

    def reconstruct(
        self,
        images: list[bytes],
        quality: str = "standard",
        layout: str = "side",
        use_depth: bool = True,
        depth_strength: float = 0.55,
        has_bottom: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        if len(images) < 3 or len(images) > 5 or (has_bottom and len(images) < 4):
            raise ValueError("Add three to five views to build a model.")
        if layout not in VIEW_CONFIGS:
            raise ValueError("Invalid layout mode.")

        view_names = VIEW_CONFIGS[layout][:len(images)]
        if has_bottom:
            view_names[-1] = "bottom"
        resolution = QUALITY_RESOLUTIONS.get(str(quality).lower(), 152)

        with self._lock:
            views = [
                self._prepare_view(raw, name, use_depth=use_depth)
                for raw, name in zip(images, view_names)
            ]

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            overhead = layout == "top"
            back_view = views[3] if (overhead and "back" in view_names) else (views[2] if not overhead else None)
            width = (views[0].aspect + back_view.aspect) * 0.5 if back_view else views[0].aspect
            depth_dim = (
                (views[1].aspect + views[3].aspect) * 0.5
                if "left" in view_names
                else views[1].aspect
            )

            step = max(width, depth_dim, 1.0) / float(resolution)
            nx = max(12, round(width / step))
            ny = max(12, round(1.0 / step))
            nz = max(12, round(depth_dim / step))

            # Add a 2-voxel negative margin on all 6 sides so Marching Cubes is strictly closed.
            pad_v = 2
            gx, gy, gz = nx + 2 * pad_v, ny + 2 * pad_v, nz + 2 * pad_v
            xs = (torch.arange(gx, device=self.device, dtype=torch.float32) - pad_v + 0.5) / nx
            ys = (torch.arange(gy, device=self.device, dtype=torch.float32) - pad_v + 0.5) / ny
            zs = (torch.arange(gz, device=self.device, dtype=torch.float32) - pad_v + 0.5) / nz

            sdf_hull = torch.full((gx, gy, gz), 1e6, device=self.device, dtype=torch.float32)

            def norm_coords(u: torch.Tensor, v: torch.Tensor, view: PreparedView) -> torch.Tensor:
                ch, cw = view.sdf_crop.shape
                p = float(view.pad_px)
                px = p + u * (cw - 1.0 - 2.0 * p)
                py = p + v * (ch - 1.0 - 2.0 * p)
                xn = 2.0 * px / max(cw - 1.0, 1.0) - 1.0
                yn = 2.0 * py / max(ch - 1.0, 1.0) - 1.0
                return torch.stack([xn, yn], dim=-1)

            # Evaluate 3D visual-hull SDF slice-by-slice along Z to keep peak VRAM low.
            with torch.inference_mode():
                xg, yg = torch.meshgrid(xs, ys, indexing="ij")  # (gx, gy)
                for view in views:
                    sdf_scale = depth_dim if view.view_name in ("top", "bottom") else 1.0
                    sdf_tex = (
                        torch.from_numpy(view.sdf_crop * sdf_scale).to(self.device)[None, None, :, :]
                    )
                    for z_start in range(0, gz, 16):
                        z_end = min(gz, z_start + 16)
                        z_slice = zs[z_start:z_end]  # (sz,)
                        sz = z_slice.shape[0]
                        x3 = xg[:, :, None].expand(gx, gy, sz)
                        y3 = yg[:, :, None].expand(gx, gy, sz)
                        z3 = z_slice[None, None, :].expand(gx, gy, sz)

                        if view.view_name == "front":
                            u, v = x3, 1.0 - y3
                        elif view.view_name == "right":
                            u, v = 1.0 - z3, 1.0 - y3
                        elif view.view_name == "back":
                            u, v = 1.0 - x3, 1.0 - y3
                        elif view.view_name == "left":
                            u, v = z3, 1.0 - y3
                        elif view.view_name == "bottom":
                            u, v = 1.0 - x3, z3
                        else:  # top
                            u, v = x3, z3

                        grid = norm_coords(u, v, view).permute(2, 0, 1, 3)  # (sz, gx, gy, 2)
                        tex_rep = sdf_tex.expand(sz, 1, -1, -1)
                        sampled = F.grid_sample(
                            tex_rep, grid, mode="bilinear", padding_mode="border", align_corners=True
                        )[:, 0, :, :]  # (sz, gx, gy)
                        sdf_hull[:, :, z_start:z_end] = torch.minimum(
                            sdf_hull[:, :, z_start:z_end],
                            sampled.permute(1, 2, 0),
                        )

                if float(sdf_hull.max()) <= 0.0:
                    raise ValueError(
                        "The outlines did not overlap. Retake the views aligned at the same height."
                    )

                # Depth-guided concavity carving using calibrated AI monocular depth.
                depth_strength = float(np.clip(depth_strength, 0.0, 1.0))
                if use_depth and depth_strength > 0.0:
                    sdf_hull = self._apply_depth_carving(
                        sdf_hull, views, xs, ys, zs, width, depth_dim, norm_coords, depth_strength
                    )

                sdf_np = sdf_hull.detach().cpu().numpy()

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # Force boundary shell negative and avoid exact-zero vertices for Marching Cubes.
        sdf_np[0, :, :] = -0.1
        sdf_np[-1, :, :] = -0.1
        sdf_np[:, 0, :] = -0.1
        sdf_np[:, -1, :] = -0.1
        sdf_np[:, :, 0] = -0.1
        sdf_np[:, :, -1] = -0.1
        near_zero = np.abs(sdf_np) < 1e-6
        if np.any(near_zero):
            sdf_np[near_zero] = -1e-6

        verts, faces, _, _ = marching_cubes(
            sdf_np,
            level=0.0,
            spacing=(width / nx, 1.0 / ny, depth_dim / nz),
            method="lewiner",
        )

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh = self._clean_and_verify_manifold(mesh)

        # Center and scale max dimension to 3.0 to match Form Studio's viewport.
        bounds = mesh.bounds
        center = (bounds[0] + bounds[1]) * 0.5
        mesh.apply_translation(-center)
        extent = float(np.max(bounds[1] - bounds[0]))
        if extent <= 0:
            raise ValueError("Generated mesh had zero extent.")
        scale = 3.0 / extent
        mesh.apply_scale(scale)

        # Compute vertex coordinates in normalized [0, 1]^3 object space for color lookup.
        box_min = np.array([
            (pad_v - 0.5) * (width / nx) - center[0],
            (pad_v - 0.5) * (1.0 / ny) - center[1],
            (pad_v - 0.5) * (depth_dim / nz) - center[2],
        ]) * scale
        box_size = np.array([width, 1.0, depth_dim]) * scale
        norm_pts = (mesh.vertices - box_min) / np.maximum(box_size, 1e-6)

        vcols_linear = self._sample_vertex_colors(norm_pts, mesh.vertex_normals, views)
        # glTF COLOR_0 is linear; convert to uint8 linear bytes or keep float RGB via color factor.
        # Trimesh writes normalized uint8 directly to COLOR_0 without extra gamma conversion.
        rgba_u8 = np.empty((len(vcols_linear), 4), dtype=np.uint8)
        rgba_u8[:, :3] = np.clip(np.round(vcols_linear * 255.0), 0, 255).astype(np.uint8)
        rgba_u8[:, 3] = 255
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=rgba_u8)

        glb_bytes = trimesh.exchange.gltf.export_glb(mesh)
        meta = {
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "manifold_3mf": True,
            "grid": [nx, ny, nz],
            "device": self.device.type,
            "segmentation_model": "briaai/RMBG-1.4" if self._seg_model is not None else "fallback",
            "depth_model": (
                "depth-anything/Depth-Anything-V2-Small-hf"
                if (use_depth and self._depth_model is not None)
                else "disabled"
            ),
        }
        return glb_bytes, meta

    def _apply_depth_carving(
        self,
        sdf_hull: torch.Tensor,
        views: list[PreparedView],
        xs: torch.Tensor,
        ys: torch.Tensor,
        zs: torch.Tensor,
        width: float,
        depth_dim: float,
        norm_coords,
        depth_strength: float,
    ) -> torch.Tensor:
        """Calibrate relative AI depth against the visual hull and carve concavities safely."""
        gx, gy, gz = sdf_hull.shape
        inside = sdf_hull > 0.0

        for view in views:
            if view.depth_crop is None:
                continue

            name = view.view_name
            if name == "front":
                # Ray goes from z=1 (near) toward z=0 (far) along axis 2 reversed.
                ray_dim = 2
                d_vals = 1.0 - zs
                axis_extent = depth_dim
                u_coords = xs[:, None].expand(gx, gy)
                v_coords = (1.0 - ys)[None, :].expand(gx, gy)
            elif name == "back":
                ray_dim = 2
                d_vals = zs
                axis_extent = depth_dim
                u_coords = (1.0 - xs)[:, None].expand(gx, gy)
                v_coords = (1.0 - ys)[None, :].expand(gx, gy)
            elif name == "right":
                ray_dim = 0
                d_vals = 1.0 - xs
                axis_extent = width
                u_coords = (1.0 - zs)[None, :].expand(gy, gz)
                v_coords = (1.0 - ys)[:, None].expand(gy, gz)
            elif name == "left":
                ray_dim = 0
                d_vals = xs
                axis_extent = width
                u_coords = zs[None, :].expand(gy, gz)
                v_coords = (1.0 - ys)[:, None].expand(gy, gz)
            else:  # top or bottom
                ray_dim = 1
                d_vals = ys if name == "bottom" else 1.0 - ys
                axis_extent = 1.0
                u_coords = (1.0 - xs if name == "bottom" else xs)[:, None].expand(gx, gz)
                v_coords = zs[None, :].expand(gx, gz)

            has_hit = inside.any(dim=ray_dim)
            if int(has_hit.sum()) < 16:
                continue

            # Broadcast ray depth coordinate to find hull front & back along the ray.
            shape = [1, 1, 1]
            shape[ray_dim] = len(d_vals)
            d_grid = d_vals.view(*shape).expand_as(sdf_hull)

            hull_front = torch.where(inside, d_grid, torch.full_like(d_grid, 1e6)).amin(dim=ray_dim)
            hull_back = torch.where(inside, d_grid, torch.full_like(d_grid, -1e6)).amax(dim=ray_dim)
            hull_thick = (hull_back - hull_front).clamp(min=0.0)

            depth_tex = torch.from_numpy(view.depth_crop).to(self.device)[None, None, :, :]
            grid_2d = norm_coords(u_coords, v_coords, view)[None, :, :, :]
            rel_depth = F.grid_sample(
                depth_tex, grid_2d, mode="bilinear", padding_mode="border", align_corners=True
            )[0, 0]

            valid = has_hit & (hull_thick > 0.10) & (rel_depth < 0.99)
            if int(valid.sum()) < 24:
                continue

            rd_v = rel_depth[valid]
            hf_v = hull_front[valid]
            ht_v = hull_thick[valid]

            hf_std = float(hf_v.std())
            if hf_std >= 0.025:
                # Calibrate affine mapping z_pred = a * rel_depth + b against hull_front.
                rd_mean = rd_v.mean()
                hf_mean = hf_v.mean()
                var_rd = float(((rd_v - rd_mean) ** 2).mean())
                if var_rd > 1e-5:
                    cov = float(((rd_v - rd_mean) * (hf_v - hf_mean)).mean())
                    slope = float(np.clip(cov / var_rd, 0.12, 0.90))
                else:
                    slope = float(0.40 * ht_v.median())
                # Anchor so protruding features are never sliced off.
                offset = float(torch.quantile(hf_v - slope * rd_v, 0.15))
            else:
                # Flat hull face (e.g. top view of an open bowl/cup): scale concavity safely.
                slope = float(0.45 * depth_strength * ht_v.median())
                offset = float(hf_v.median() - slope * torch.quantile(rd_v, 0.10))

            z_pred = slope * rel_depth + offset
            # Only carve inward concavities (> hull_front + margin) and preserve back wall thickness.
            min_wall = 0.08
            max_carve = torch.minimum(hull_back - min_wall, hull_front + 0.65 * hull_thick)
            z_target = torch.clamp(z_pred, min=hull_front, max=torch.maximum(hull_front, max_carve))

            # Blend smoothly using depth_strength and skip thin areas.
            effective_target = hull_front + depth_strength * (z_target - hull_front)
            carve_active = has_hit & (hull_thick > 0.12) & (effective_target > hull_front + 0.012)
            if not bool(carve_active.any()):
                continue

            target_3d = effective_target.unsqueeze(ray_dim).expand_as(sdf_hull)
            active_3d = carve_active.unsqueeze(ray_dim).expand_as(sdf_hull)
            sdf_depth = (d_grid - target_3d) * axis_extent
            sdf_hull = torch.where(active_3d, torch.minimum(sdf_hull, sdf_depth), sdf_hull)

        return sdf_hull

    def _clean_and_verify_manifold(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Keep main closed component, smooth without shrinkage, and guarantee 3MF manifoldness."""
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()

        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            watertight_parts = [c for c in components if c.is_watertight and len(c.faces) > 0]
            pool = watertight_parts if watertight_parts else components
            best = max(pool, key=lambda c: len(c.faces))
            # Keep major separate parts only if they are significant and watertight.
            kept = [c for c in pool if c is best or (c.is_watertight and len(c.faces) > 0.08 * len(best.faces))]
            mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else best

        if not mesh.is_watertight:
            trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_winding(mesh)
        if mesh.volume < 0:
            mesh.invert()
        trimesh.repair.fix_normals(mesh)

        # Save verified pre-smoothing mesh in case smoothing collapses a tiny edge.
        pre_smooth = mesh.copy()
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=10)
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        if mesh.volume < 0:
            mesh.invert()

        if not self._is_3mf_manifold(mesh):
            if self._is_3mf_manifold(pre_smooth):
                mesh = pre_smooth
            else:
                raise ValueError(
                    "Generated surface could not be verified watertight for 3MF export. "
                    "Try clearer photos or a higher quality preset."
                )
        return mesh

    @staticmethod
    def _is_3mf_manifold(mesh: trimesh.Trimesh) -> bool:
        """Exact mirror of Form Studio's 3MF printPackage manifold & edge-ring validation."""
        verts = mesh.vertices
        faces = mesh.faces
        if len(faces) == 0 or len(verts) == 0:
            return False
        dy = float(verts[:, 1].max() - verts[:, 1].min())
        if dy <= 0:
            return False

        # Weld at the same 1e7/dy tolerance used by printPackage in lib/model.js.
        quant = np.round((verts / dy) * 1e7).astype(np.int64)
        _, inverse = np.unique(quant, axis=0, return_inverse=True)

        edges: dict[tuple[int, int], list[int]] = {}
        links: dict[int, dict[int, int]] = {}
        tri_count = 0

        for f in faces:
            a, b, c = int(inverse[f[0]]), int(inverse[f[1]]), int(inverse[f[2]])
            if a == b or b == c or a == c:
                continue
            tri_count += 1
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                key = (u, v) if u < v else (v, u)
                entry = edges.get(key)
                delta = 1 if u < v else -1
                if entry is None:
                    edges[key] = [1, delta]
                else:
                    entry[0] += 1
                    entry[1] += delta
                links.setdefault(u, {})[v] = w

        if tri_count == 0:
            return False
        for count, balance in edges.values():
            if count != 2 or balance != 0:
                return False
        for ring in links.values():
            first = next(iter(ring))
            cur = first
            steps = 0
            while True:
                cur = ring.get(cur)
                steps += 1
                if cur is None or cur == first or steps > len(ring):
                    break
            if cur != first or steps != len(ring):
                return False
        return True

    @staticmethod
    def _sample_vertex_colors(
        norm_pts: np.ndarray,
        normals: np.ndarray,
        views: list[PreparedView],
    ) -> np.ndarray:
        """Project vertices onto views and blend sRGB->linear colors without background bleed."""
        x = np.clip(norm_pts[:, 0], 0.0, 1.0)
        y = np.clip(norm_pts[:, 1], 0.0, 1.0)
        z = np.clip(norm_pts[:, 2], 0.0, 1.0)

        nx, ny, nz = normals[:, 0], normals[:, 1], normals[:, 2]
        n_verts = len(norm_pts)
        r_acc = np.zeros(n_verts, dtype=np.float32)
        g_acc = np.zeros(n_verts, dtype=np.float32)
        b_acc = np.zeros(n_verts, dtype=np.float32)
        w_acc = np.zeros(n_verts, dtype=np.float32)

        for view in views:
            if view.view_name == "front":
                u, v, n_dot = x, 1.0 - y, nz
            elif view.view_name == "right":
                u, v, n_dot = 1.0 - z, 1.0 - y, nx
            elif view.view_name == "back":
                u, v, n_dot = 1.0 - x, 1.0 - y, -nz
            elif view.view_name == "left":
                u, v, n_dot = z, 1.0 - y, -nx
            elif view.view_name == "bottom":
                u, v, n_dot = 1.0 - x, z, -ny
            else:  # top
                u, v, n_dot = x, z, ny

            ch, cw = view.rgb_crop.shape[:2]
            p = float(view.pad_px)
            px = np.clip(np.round(p + u * (cw - 1.0 - 2.0 * p)), 0, cw - 1).astype(np.int32)
            py = np.clip(np.round(p + v * (ch - 1.0 - 2.0 * p)), 0, ch - 1).astype(np.int32)

            # Snap pixels that fall slightly outside the mask onto the nearest foreground pixel.
            _, nearest_idx = ndimage.distance_transform_edt(~view.mask_crop, return_indices=True)
            sy = nearest_idx[0, py, px]
            sx = nearest_idx[1, py, px]
            rgb = view.rgb_crop[sy, sx].astype(np.float32) / 255.0

            # Convert sRGB to linear RGB to match glTF COLOR_0 & Three.js BufferAttribute.
            linear = np.where(
                rgb <= 0.04045,
                rgb / 12.92,
                np.power((rgb + 0.055) / 1.055, 2.4),
            )

            weight = 0.03 + np.power(np.maximum(0.0, n_dot), 3.0)
            r_acc += linear[:, 0] * weight
            g_acc += linear[:, 1] * weight
            b_acc += linear[:, 2] * weight
            w_acc += weight

        w_safe = np.maximum(w_acc, 1e-6)
        return np.stack([r_acc / w_safe, g_acc / w_safe, b_acc / w_safe], axis=1)
