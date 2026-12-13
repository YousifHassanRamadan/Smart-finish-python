# Smart Finish AI backend

Private local FastAPI service for room-photo analysis and image-to-image interior redesign. The ASP.NET Core backend is the only intended caller; browsers must call .NET, never this service.

## Local models

- **Room captioning:** `Salesforce/blip-image-captioning-base`, a downloadable BLIP image-captioning model. The model card lists BSD-3-Clause licensing. Its caption is combined with image-derived color palette analysis and deterministic style guidance to produce typed room and design metadata. [Model card](https://huggingface.co/Salesforce/blip-image-captioning-base).
- **Image redesign:** `stable-diffusion-v1-5/stable-diffusion-v1-5` through Hugging Face Diffusers img2img. The model card lists CreativeML OpenRAIL-M. Review and comply with that license and use restrictions before deployment. [Model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

The service calls no paid AI API. First inference downloads model weights from Hugging Face unless they are already cached. Set `HF_HOME` to choose a model cache directory. BLIP runs on CPU. Stable Diffusion uses CUDA when available with sequential CPU offload for low-VRAM GPUs; it uses CPU otherwise. CPU-only generation is much slower. Hugging Face documents that sequential offload reduces GPU memory use at a speed cost. [Diffusers memory guide](https://huggingface.co/docs/diffusers/optimization/memory).

For the 4 GB GPU setup the loader selects the repository's FP16 variants (`variant="fp16"`), enables sequential CPU offload, attention slicing, and VAE slicing/tiling, and generates at 512×512. The selected FP16 model weights total about 2.74 GB on disk (UNet 1.72 GB, text encoder 246 MB, VAE 167 MB, safety checker 608 MB); the larger full-precision weight variants are not requested on CUDA.

**Local GPU verification (12 December 2026):** actual image-to-image inference succeeded on an NVIDIA GeForce RTX 3050 Ti Laptop GPU (4,096 MiB, driver 610.91, compute capability 8.6) in a machine with 15.3 GB RAM. Python 3.11.6 and PyTorch `2.9.1+cu128` / TorchVision `0.24.1+cu128` passed a CUDA FP16 matrix-multiplication check. With 20 requested steps and img2img strength `0.68` (13 effective denoising steps), the 512×512 run on the real apartment photograph below completed in 30.62 seconds after an 800.63-second one-time model download/load; a warm repeat completed in 15.22 seconds with a 1.39-second model load. PyTorch reported peak CUDA allocation of 1,202.1 MiB and peak reserved memory of 1,248 MiB. The generated image was opened and visually inspected. The model is licensed under CreativeML OpenRAIL-M; read its use restrictions before deployment. [Model card and license](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

The test input is “Empty room in apartment.jpg,” by aismallard, sourced from Wikimedia Commons under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The file is saved as `artifacts/gpu_test_input.jpg`; attribution is recorded in `artifacts/gpu_test_input-attribution.txt`; the generated output is `artifacts/gpu_generated_room.png`. The room structure is retained with a minimal Scandinavian furnishing redesign. If the generated image is treated as an adaptation of the CC BY-SA input, share it under the same or a compatible license. Diffusion output may alter details and should be reviewed by a user.

The model prompt preserves room layout and includes selected style/material/furniture guidance. As with any image-to-image diffusion model, the output may alter fine room details and must be reviewed by a user. Marketplace selection ranks only the IDs and descriptions supplied by .NET; it returns selected IDs without prices, SKUs, links, or invented catalog records. .NET must revalidate those IDs and return current catalog details from SQL Server.

## Install and run on Windows

Python 3.11 is recommended. Install dependencies into an isolated environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

For the verified Windows/Python 3.11 setup, install the official CUDA 12.8 wheels listed by the [PyTorch previous versions page](https://pytorch.org/get-started/previous-versions/):

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install --no-deps Pillow==12.3.0
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Create a private service key in `.env` (do not commit or share it). `.env.example` lists configuration options. Use a random value with at least 32 characters and set the exact same value in the .NET server’s User Secrets as `AI:ApiKey`. The app defaults `HF_HOME` to the project’s `models` directory, whose Hugging Face cache is `models/hub`.

```powershell
Copy-Item .env.example .env
# Replace SERVICE_API_KEY in .env with a random secret.
$env:LOCAL_FILES_ONLY = 'true'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HOST = '127.0.0.1'
$env:PORT = '8000'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For the existing local model cache, keep `LOCAL_FILES_ONLY=true` and the offline flags enabled. This prevents a missing or mislocated model from silently triggering a download; startup/readiness or inference should fail with the missing local model reported instead.

The API binds to loopback by default. For container or remote deployment, bind only to a private network, require the bearer key, and place an authenticated TLS reverse proxy between .NET and this service. Never expose the key to the browser or logs. The readiness endpoint reports model-load state; models load lazily on the first relevant request.

Interactive OpenAPI: `http://127.0.0.1:8000/docs`.

## Endpoints and schemas

Health endpoints are public and reveal only service/model status:

- `GET /health/live` — process liveness.
- `GET /health/ready` — `ok` after both models have loaded; otherwise `not_ready` (models are lazy-loaded).

All `/api/v1` routes require `Authorization: Bearer <SERVICE_API_KEY>`.

### `POST /api/v1/rooms/analyze`

Content type: `multipart/form-data`; field `image` is a PNG/JPEG/WebP room photo, maximum 10 MB and 20 million pixels.

Response schema (`RoomAnalysis`): `caption`, `room_type`, `palette` (hex colors), `lighting_recommendations`, `material_recommendations`, and `furniture_suggestions`, plus `status` and `model`.

Real response from the local HTTP smoke request using `artifacts/sample_room.png`:

```json
{
  "status": "succeeded",
  "model": "Salesforce/blip-image-captioning-base",
  "analysis": {
    "caption": "a room with a bed and a window",
    "room_type": "bedroom",
    "palette": ["#F2F2EE", "#E8E2D8", "#BFD6DB", "#B3987B", "#897059"],
    "lighting_recommendations": ["layered recessed lighting", "minimal pendant"],
    "material_recommendations": ["polished stone", "brushed metal", "smooth oak"],
    "furniture_suggestions": ["clean-lined sofa", "sculptural side table", "low-profile storage"]
  }
}
```

### `POST /api/v1/designs/creative`

Content type: `multipart/form-data` with `image` and `request_json` (JSON `CreativeDesignRequest`).

```json
{"style":"scandinavian","design_notes":"keep the window clear"}
```

Supported styles: `modern`, `minimalist`, `scandinavian`, `industrial`, `bohemian`, `traditional`, `coastal`, `japandi`, `contemporary`, and `mid-century modern`.

### `POST /api/v1/designs/marketplace`

Content type: `multipart/form-data` with `image` and `request_json` (JSON `MarketplaceDesignRequest`). .NET should query its active/available catalog and pass only actual product candidates.

```json
{
  "style":"modern",
  "design_notes":"use warm wood accents",
  "products":[
    {"id":"82d237f6-55bc-4aa8-a8b6-a5a9752de5d1","name":"Oak side table","description":"Solid oak, compact","category":"Tables","price":"120.00","currency":"EGP","image_reference":"/api/products/82d237f6-55bc-4aa8-a8b6-a5a9752de5d1/images/main"}
  ]
}
```

Product candidate fields: `id`, `name`, optional `description`/`category`, `price`, three-letter `currency`, and optional HTTPS or application-relative `image_reference`. References are metadata only; this service does not fetch them. Price is accepted as input but never used as generated content or returned as a model-selected price.

Both design endpoints return `DesignResponse`: `status`, `generation_mode`, `model`, structured `analysis`, structured `design` (`description`, `palette`, `furniture`, `materials`, `lighting`), `selected_product_ids`, and `generated_image` (`media_type`, `data_base64`, `width`, `height`, `seed`). The image is the actual PNG produced by the local diffusion model. In marketplace mode, selected IDs are a subset of supplied candidates; the API must re-query the catalog before displaying products or prices.

### Failure responses

Errors use `{ "code": "...", "message": "..." }` where handled. `401` means invalid/missing service key; `413` upload/pixel limits; `415` unsupported media; `422` invalid image/schema or safety-filtered output; `503` missing model, model load failure, busy generator or out-of-memory; `504` generation time limit. The model manager does not return a success response without a generated image.

## Request examples

Health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/live
```

Creative design with curl.exe:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/designs/creative `
  -H "Authorization: Bearer $env:SERVICE_API_KEY" `
  -F "image=@room.png;type=image/png" `
  -F 'request_json={"style":"scandinavian","design_notes":"keep the window clear"}'
```

Run a real end-to-end local generation request after the service has loaded its models:

```powershell
.\.venv\Scripts\python.exe scripts\create_demo_room.py
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

The following direct GPU smoke test reproduces the verified real img2img run. It uses the included room photo, requires CUDA, records load and generation times plus peak allocated/reserved VRAM, and writes the generated PNG:

```powershell
.\.venv\Scripts\python.exe scripts\gpu_generation_smoke.py --input artifacts\gpu_test_input.jpg --output artifacts\gpu_generated_room.png --seed 314159
```

Inspect `artifacts/gpu_generated_room.png`. The script stops with an error if PyTorch cannot access CUDA; it does not use a stub. The API tests use isolated stub models and are not evidence of real generation.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The API tests use isolated stub models to check authentication, input validation, schemas, selected-ID boundaries and response encoding. They do not demonstrate real model inference. The smoke-test script is the separate real model check.

## Configuration reference

All settings can be set in `.env` or environment variables (uppercase names):

- `SERVICE_API_KEY` — required internal bearer secret.
- `HOST`, `PORT` — bind address and port (`127.0.0.1:8000` by default).
- `MAX_UPLOAD_BYTES`, `MAX_IMAGE_PIXELS` — upload limits.
- `IMAGE_SIZE`, `GENERATION_STEPS`, `GENERATION_TIMEOUT_SECONDS` — local inference controls.
- `ANALYSIS_MODEL_ID`, `GENERATION_MODEL_ID` — Hugging Face model IDs.
- `LOCAL_FILES_ONLY=true` — do not attempt to download missing model weights.
