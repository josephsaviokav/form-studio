"""Local FastAPI server exposing RTX 2050 CUDA 3D reconstruction for Form Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_CACHE_DIR / "torch"))
os.environ.setdefault("TMPDIR", str(_CACHE_DIR / "tmp"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from reconstruct_gpu import GPURecontructor


app = FastAPI(title="Form Studio GPU Reconstruction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Reconstruction-Meta"],
)


@app.middleware("http")
async def add_pna_header(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

reconstructor = GPURecontructor()


@app.get("/health")
def health() -> dict:
    return reconstructor.status()


@app.post("/reconstruct")
async def reconstruct_endpoint(
    files: Annotated[list[UploadFile], File(...)],
    quality: Annotated[str, Form()] = "standard",
    layout: Annotated[str, Form()] = "side",
    has_bottom: Annotated[bool, Form()] = False,
    use_depth: Annotated[bool, Form()] = True,
    depth_strength: Annotated[float, Form()] = 0.55,
) -> Response:
    if len(files) < 3 or len(files) > 5:
        raise HTTPException(status_code=400, detail="Provide 3 to 5 reference images.")

    raw_images: list[bytes] = []
    for upload in files:
        data = await upload.read()
        if not data or len(data) > 16 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image size for {upload.filename or 'upload'}.",
            )
        raw_images.append(data)

    try:
        glb_bytes, meta = reconstructor.reconstruct(
            raw_images,
            quality=quality,
            has_bottom=has_bottom,
            layout=layout,
            use_depth=use_depth,
            depth_strength=depth_strength,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GPU reconstruction failed: {exc}") from exc

    return Response(
        content=glb_bytes,
        media_type="model/gltf-binary",
        headers={"X-Reconstruction-Meta": json.dumps(meta)},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("FORM_STUDIO_GPU_PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
