# Form Studio

Form Studio turns three to five photos of an object into a colored 3D mesh. Capture the object from known angles, generate its shape, then rotate it in the browser and export it for a website or a 3D printer. The Next.js workspace includes a browser reconstruction engine and an optional Python service for AI-assisted reconstruction on a local NVIDIA GPU.

<img width="1511" height="721" alt="Screenshot 2026-12-09 220818" src="https://github.com/user-attachments/assets/fb7a772e-22c1-4b89-b753-1a098ce3cc32" />


## Run locally

The browser workflow requires Node.js **20.9 or newer**, npm, and a browser with WebGL enabled. Open PowerShell in the `form-studio` project directory, alongside `package.json`, and run:

```powershell
npm.cmd ci
npm.cmd run dev -- --hostname 127.0.0.1 --port 4173
```

Open [Form Studio on localhost](http://127.0.0.1:4173). Select a model in the **Sample library** to try the viewer and export controls immediately. To reconstruct your own photos without setting up Python, choose **Browser CPU (Basic)**. Press **Ctrl+C** in the terminal to stop the server. On macOS or Linux, use `npm` in place of `npm.cmd`.

## From photos to a model

### 1. Capture and upload the views

Choose **Photo angles** before adding files. The first three slots in either layout are required. Each accepts one JPG, PNG, or WebP image up to 12 MB. Use the individual slots if the filenames are out of order.

| Capture layout | First three photos, in order | Optional views | When to use it |
| --- | --- | --- | --- |
| Include top view | Front, right, top | Back, bottom | The overhead image describes the footprint and openings visible from above. |
| Side views | Front, right, back | Left, bottom | Useful when the available photos were all taken at object height. |

The bottom slot works independently of the fourth slot. For an underside photo, roll the object upside down from left to right with its front edge still toward the bottom of the frame. The browser uses the mirrored underside projection for outline and color. The local AI engine can also estimate the depth of visible recesses.

Keep the full object in frame against a plain, contrasting background. For side views, keep the camera level at a consistent distance and turn the object by quarter turns. For the top view, shoot straight down with the **front of the object facing the bottom edge of the image**. This orientation lets the overhead outline line up with the side views.

### 2. Choose an engine and generate

| Engine | How it builds the mesh | Where the photos go |
| --- | --- | --- |
| **Browser CPU (Basic)** | Extracts foreground outlines, intersects their projected volumes, smooths the surface, and samples photo colors onto its vertices. | Processing runs in the browser tab. |
| **Local GPU (CUDA + AI)** | Uses foreground segmentation and optional depth estimates to refine the shape, extracts a surface with Marching Cubes, then smooths and checks the mesh. | The browser sends the images to the configured Python service, which defaults to loopback. |

Start with **Standard** mesh quality, then click **Generate model**. **Draft** is useful for checking photo order and alignment. **High** uses a finer reconstruction grid. On the GPU engine, **AI depth carving** estimates recesses that outlines alone cannot describe. Compare **Subtle**, **Balanced**, and **Strong** against a visible feature, such as the rim of an opening.

<img width="1477" height="697" alt="Screenshot 2026-12-09 220754" src="https://github.com/user-attachments/assets/868c2126-2178-4ec2-aa13-640cdc17234e" />


### 3. Inspect the result

Drag to orbit and scroll to zoom. Switch between **Solid** and **Wireframe** to inspect the colored surface and its triangles. The viewport also supports a grid, auto-rotation, view reset, and an expanded view.

Check the model from an angle between two input photos. A round flange can match its front and right outlines while looking square from above. A top photo helps resolve that ambiguity. Hidden cavities, reflective surfaces, and fine details can still be inaccurate. Scaling the export to a measured height fixes the overall scale; other dimensions remain estimates.

<img width="846" height="556" alt="Screenshot 2026-12-09 220805" src="https://github.com/user-attachments/assets/1c4bbcf4-53a0-43f1-94ae-2bbde503b40b" />


### 4. Export at physical scale

Click **Export model**, choose a format, and enter the object's measured height in millimetres.

| Format | Output | Intended use |
| --- | --- | --- |
| **GLB** | Binary glTF mesh with photo-derived vertex colors and scale expressed in metres. | Interactive web previews and 3D applications. |
| **3MF** | Mesh in millimetres, oriented with Z up. The exporter checks for open and pinched surfaces. | Import into a slicer, inspect the layers, and choose print settings. |

## Optional local GPU setup

The Windows GPU script expects a Python virtual environment at `backend/.venv`. The development environment uses Python 3.11. For CUDA acceleration, use a compatible NVIDIA GPU and driver. The pinned dependency file selects CUDA 12.6 PyTorch wheels.

From the project directory, create the environment and install the Python dependencies once:

```powershell
py -3.11 -m venv backend/.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

With the frontend running, start the service in a second PowerShell terminal:

```powershell
npm.cmd run gpu
```

Check the [backend health response](http://127.0.0.1:8000/health). In **Model setup**, click the status badge to refresh detection, then select **Local GPU (CUDA + AI)**. The first AI run can download the RMBG-1.4 segmentation and Depth Anything V2 Small model weights. By default, the backend caches them in `.cache/` under the project directory. Press **Ctrl+C** in the backend terminal to stop it.

If you change the backend port, set `FORM_STUDIO_GPU_PORT` for the Python service and `NEXT_PUBLIC_GPU_API_URL` for the frontend to the corresponding base URL. Restart the development server or rebuild the static frontend after changing its endpoint.

## Build and validate

- **Production frontend** — Run `npm.cmd run build` in the project directory. Next.js writes a static site to `out/` for deployment on a static host. Deploy or run the optional Python service separately if GPU reconstruction is needed.
- **Backend smoke test** — With the Python dependencies installed, run `.\backend\.venv\Scripts\python.exe backend/test_reconstruct.py`. The script uses synthetic views to exercise reconstruction, then starts a temporary API server on port 8011 and checks the returned GLB and mesh metadata.

## Project layout

| Path | Responsibility |
| --- | --- |
| [app/page.js](app/page.js) | Workspace, photo slots, engine settings, sample selection, and export dialog. |
| [app/Viewport.js](app/Viewport.js) | Three.js rendering, orbit controls, grid, wireframe, and thumbnails. |
| [lib/model.js](lib/model.js) | Browser reconstruction, local API client, GLB export, and 3MF validation and packaging. |
| [lib/samples.js](lib/samples.js) | Built-in sample geometries. |
| [backend/server.py](backend/server.py) | FastAPI service exposing `GET /health` and `POST /reconstruct`. |
| [backend/reconstruct_gpu.py](backend/reconstruct_gpu.py) | Foreground segmentation, depth estimation, surface extraction, and mesh cleanup. |
