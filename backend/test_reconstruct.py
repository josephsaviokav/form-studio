"""Verification tests for Form Studio's GPU 3D reconstruction pipeline."""

from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageDraw
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruct_gpu import GPURecontructor  # noqa: E402


def _make_cup_views() -> list[bytes]:
    """Generate 4 synthetic views (front, right, top, back) of a colored flanged cup on a textured background."""
    views: list[bytes] = []

    def encode(img: Image.Image) -> bytes:
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # Create a subtle gradient studio background to test AI segmentation + fallback.
    def make_bg(size: tuple[int, int] = (384, 384)) -> Image.Image:
        w, h = size
        y = np.linspace(215, 240, h, dtype=np.uint8)[:, None]
        x = np.linspace(218, 238, w, dtype=np.uint8)[None, :]
        arr = np.stack([(x + y) // 2, np.broadcast_to(y, (h, w)), np.broadcast_to(x, (h, w))], axis=2)
        return Image.fromarray(arr, mode="RGB")

    # Front view: rounded tapered cup silhouette in terracotta orange with handle on right.
    front = make_bg()
    df = ImageDraw.Draw(front)
    df.rounded_rectangle([118, 86, 256, 300], radius=22, fill=(215, 98, 52))
    df.arc([234, 130, 294, 242], start=-90, end=90, fill=(215, 98, 52), width=22)
    views.append(encode(front))

    # Right view: cup body + handle in center.
    right = make_bg()
    dr = ImageDraw.Draw(right)
    dr.rounded_rectangle([122, 86, 262, 300], radius=22, fill=(205, 92, 48))
    dr.rounded_rectangle([176, 132, 208, 240], radius=12, fill=(235, 128, 80))
    views.append(encode(right))

    # Top view: circular rim + darker inner hollow + handle pointing right, front toward bottom.
    top = make_bg()
    dt = ImageDraw.Draw(top)
    dt.ellipse([118, 118, 260, 260], fill=(220, 108, 60))
    dt.ellipse([142, 142, 236, 236], fill=(95, 42, 24))
    dt.rounded_rectangle([244, 174, 294, 204], radius=10, fill=(215, 98, 52))
    views.append(encode(top))

    # Back view: mirrored handle on left.
    back = make_bg()
    db = ImageDraw.Draw(back)
    db.rounded_rectangle([128, 86, 266, 300], radius=22, fill=(210, 95, 50))
    db.arc([90, 130, 150, 242], start=90, end=270, fill=(210, 95, 50), width=22)
    views.append(encode(back))

    return views


def _make_alpha_sphere_views() -> list[bytes]:
    """Generate 3 transparent-PNG views of a blue sphere-like object (side layout)."""
    views: list[bytes] = []
    for rgb in ((55, 135, 225), (48, 125, 210), (62, 142, 230)):
        img = Image.new("RGBA", (320, 320), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse([64, 64, 256, 256], fill=(*rgb, 255))
        buf = BytesIO()
        img.save(buf, format="PNG")
        views.append(buf.getvalue())
    return views


def run_tests() -> None:
    rec = GPURecontructor()
    status = rec.status()
    print("Status:", status, flush=True)
    assert status["ok"] is True
    assert status["device"] == "cuda", f"Expected CUDA GPU, got {status}"

    # Test 1: 4-view top-layout cup with AI depth carving.
    cup_views = _make_cup_views()
    glb_bytes, meta = rec.reconstruct(
        cup_views, quality="standard", layout="top", use_depth=True, depth_strength=0.55
    )
    print("Cup meta:", meta, flush=True)
    assert meta["device"] == "cuda"
    assert meta["segmentation_model"] == "briaai/RMBG-1.4", f"Segmentation fallback hit: {rec.status()}"
    assert meta["depth_model"] == "depth-anything/Depth-Anything-V2-Small-hf", f"Depth fallback hit: {rec.status()}"
    assert meta["watertight"] is True
    assert meta["manifold_3mf"] is True
    assert meta["triangles"] > 5000

    loaded = trimesh.load(BytesIO(glb_bytes), file_type="glb", force="mesh")
    assert loaded.is_watertight, "Exported GLB must be watertight"
    assert GPURecontructor._is_3mf_manifold(loaded), "Exported GLB must pass 3MF manifold check"
    assert loaded.visual.vertex_colors is not None and len(loaded.visual.vertex_colors) == len(loaded.vertices)

    # Test 2: 3-view transparent side-layout sphere.
    sphere_views = _make_alpha_sphere_views()
    glb_sphere, meta_sphere = rec.reconstruct(
        sphere_views, quality="draft", layout="side", use_depth=False
    )
    print("Sphere meta:", meta_sphere)
    loaded_sphere = trimesh.load(BytesIO(glb_sphere), file_type="glb", force="mesh")
    assert GPURecontructor._is_3mf_manifold(loaded_sphere)

    print("ALL GPU RECONSTRUCTION TESTS PASSED!", flush=True)


def run_http_smoke_test() -> None:
    env = {
        **os.environ,
        "FORM_STUDIO_GPU_PORT": "8011",
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    server_path = str(Path(__file__).resolve().parent / "server.py")
    proc = subprocess.Popen(
        [sys.executable, "-u", server_path],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(120):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"FastAPI server exited early ({proc.returncode}):\n{out}")
            try:
                resp = urllib.request.urlopen("http://127.0.0.1:8011/health", timeout=2)
                health = json.loads(resp.read().decode("utf-8"))
                print("HTTP /health:", health, flush=True)
                assert health["ok"] is True and health["device"] == "cuda"
                break
            except Exception:
                time.sleep(0.25)
        else:
            proc.terminate()
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"FastAPI server failed to respond on /health.\n{out}")

        boundary = uuid.uuid4().hex
        parts = []
        for idx, raw in enumerate(_make_cup_views()):
            parts.append(
                f'--{boundary}\r\n'
                f'Content-Disposition: form-data; name="files"; filename="view-{idx}.png"\r\n'
                f'Content-Type: image/png\r\n\r\n'.encode("utf-8")
                + raw
                + b"\r\n"
            )
        for key, val in (
            ("quality", "draft"),
            ("layout", "top"),
            ("use_depth", "true"),
            ("depth_strength", "0.55"),
        ):
            parts.append(
                f'--{boundary}\r\n'
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n{val}\r\n'.encode("utf-8")
            )
        body = b"".join(parts) + f"--{boundary}--\r\n".encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:8011/reconstruct",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        resp = urllib.request.urlopen(req, timeout=120)
        glb = resp.read()
        meta = json.loads(resp.headers["X-Reconstruction-Meta"])
        print("HTTP /reconstruct:", resp.status, len(glb), meta, flush=True)
        assert resp.status == 200
        assert glb[:4] == b"glTF"
        assert meta["watertight"] is True and meta["manifold_3mf"] is True
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    run_tests()
    run_http_smoke_test()
    print("ALL HTTP + GPU END-TO-END TESTS PASSED!", flush=True)
