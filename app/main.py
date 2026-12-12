from __future__ import annotations

import asyncio
import hmac
import io
import secrets
import time
from typing import Annotated

from anyio import to_thread
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.ai_models import (
    ContentFiltered,
    GenerationTimeout,
    LocalModels,
    ModelMemoryError,
    ModelUnavailable,
    encode_png,
)
from app.schemas import (
    AnalysisResponse,
    CreativeDesignRequest,
    DesignResponse,
    ErrorResponse,
    GeneratedImage,
    HealthResponse,
    MarketplaceDesignRequest,
)
from app.settings import get_settings


settings = get_settings()
models = LocalModels(settings)
bearer = HTTPBearer(auto_error=False)

app = FastAPI(
    title="Smart Finish Local AI",
    version="1.0.0",
    description="Private local room analysis and image-to-image interior redesign. Call from the authenticated ASP.NET Core backend only.",
    docs_url="/docs",
    redoc_url="/redoc",
)


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length", b"")
        if content_length.isdigit() and int(content_length) > self.max_body_bytes:
            await JSONResponse(status_code=413, content={"code": "REQUEST_TOO_LARGE", "message": "Request exceeds the configured upload limit."})(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise RequestBodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except RequestBodyTooLarge:
            await JSONResponse(status_code=413, content={"code": "REQUEST_TOO_LARGE", "message": "Request exceeds the configured upload limit."})(scope, receive, send)


class RequestBodyTooLarge(Exception):
    pass


app.add_middleware(RequestBodyLimitMiddleware, max_body_bytes=settings.max_upload_bytes + 1_000_000)


async def require_internal_key(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    configured = settings.service_api_key
    if configured is None or not configured.get_secret_value():
        raise HTTPException(status_code=503, detail={"code": "SERVICE_AUTH_NOT_CONFIGURED", "message": "Internal service authentication is not configured."})
    supplied = credentials.credentials if credentials else ""
    if not hmac.compare_digest(supplied.encode("utf-8"), configured.get_secret_value().encode("utf-8")):
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "A valid internal bearer credential is required."})


@app.exception_handler(ModelUnavailable)
async def model_unavailable_handler(_request: Request, exc: ModelUnavailable):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=503, content={"code": "MODEL_UNAVAILABLE", "message": str(exc)})


@app.exception_handler(ModelMemoryError)
async def memory_error_handler(_request: Request, exc: ModelMemoryError):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=503, content={"code": "MODEL_OUT_OF_MEMORY", "message": str(exc)})


@app.exception_handler(GenerationTimeout)
async def generation_timeout_handler(_request: Request, exc: GenerationTimeout):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=504, content={"code": "GENERATION_TIMEOUT", "message": str(exc)})


@app.exception_handler(ContentFiltered)
async def content_filtered_handler(_request: Request, exc: ContentFiltered):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=422, content={"code": "SAFETY_FILTERED", "message": str(exc)})


@app.get("/health/live", response_model=HealthResponse, tags=["health"])
async def live() -> HealthResponse:
    return _health("ok")


@app.get("/health/ready", response_model=HealthResponse, tags=["health"])
async def ready() -> HealthResponse:
    # Models load lazily on first use to keep process startup fast.
    ready_status = "ok" if models.analysis_loaded and models.generation_loaded else "not_ready"
    return _health(ready_status)


@app.post(
    "/api/v1/rooms/analyze",
    response_model=AnalysisResponse,
    responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["room analysis"],
)
async def analyze_room(
    _authorized: Annotated[None, Depends(require_internal_key)],
    image: Annotated[UploadFile, File(description="PNG, JPEG or WebP room photo; max 10 MB.")],
) -> AnalysisResponse:
    room = await _read_room_image(image)
    analysis, model_id = await to_thread.run_sync(models.analyze, room)
    return AnalysisResponse(model=model_id, analysis=analysis)


@app.post(
    "/api/v1/designs/creative",
    response_model=DesignResponse,
    responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    tags=["design generation"],
)
async def creative_design(
    _authorized: Annotated[None, Depends(require_internal_key)],
    image: Annotated[UploadFile, File(description="PNG, JPEG or WebP room photo; max 10 MB.")],
    request_json: Annotated[str, Form(description='JSON CreativeDesignRequest, e.g. {"style":"scandinavian","design_notes":"keep the window clear"}.')],
) -> DesignResponse:
    try:
        request = CreativeDesignRequest.model_validate_json(request_json)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_DESIGN_REQUEST", "message": "Design request fields are invalid."}) from exc
    room = await _read_room_image(image)
    analysis, _ = await to_thread.run_sync(models.analyze, room)
    design, _ = models.suggest(analysis, request.style, request.design_notes, [])
    prompt = _build_prompt(analysis.caption, request.style, request.design_notes, design.furniture, design.materials)
    return await _generate_response(room, analysis, design, request.style, prompt, "creative", [])


@app.post(
    "/api/v1/designs/marketplace",
    response_model=DesignResponse,
    responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    tags=["design generation"],
)
async def marketplace_design(
    _authorized: Annotated[None, Depends(require_internal_key)],
    image: Annotated[UploadFile, File(description="PNG, JPEG or WebP room photo; max 10 MB.")],
    request_json: Annotated[str, Form(description="JSON MarketplaceDesignRequest containing style, notes and real products from the Smart Finish catalog.")],
) -> DesignResponse:
    try:
        request = MarketplaceDesignRequest.model_validate_json(request_json)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_MARKETPLACE_REQUEST", "message": "Marketplace design request fields are invalid."}) from exc
    room = await _read_room_image(image)
    analysis, _ = await to_thread.run_sync(models.analyze, room)
    design, selected = models.suggest(analysis, request.style, request.design_notes, request.products)
    product_context = [f"{p.name} ({p.category or 'furniture'}): {p.description or p.name}" for p in selected]
    prompt = _build_prompt(analysis.caption, request.style, request.design_notes, product_context, design.materials)
    # Only identifiers from .NET's real candidate set are ever returned. Price, SKU and link values are
    # deliberately omitted from model output; .NET must re-read current catalog data before responding.
    selected_ids = [p.id for p in selected]
    return await _generate_response(room, analysis, design, request.style, prompt, "marketplace", selected_ids)


async def _generate_response(room: Image.Image, analysis, design, style: str, prompt: str, mode: str, selected_ids) -> DesignResponse:
    seed = secrets.randbelow(2**31 - 1)
    deadline = time.monotonic() + settings.generation_timeout_seconds
    generated = await to_thread.run_sync(models.generate, room, prompt, seed, deadline)
    encoded, width, height = await to_thread.run_sync(encode_png, generated.image)
    return DesignResponse(
        generation_mode=mode,
        model=models.generation_model_id,
        analysis=analysis,
        design=design,
        selected_product_ids=selected_ids,
        generated_image=GeneratedImage(data_base64=encoded, width=width, height=height, seed=seed),
    )


async def _read_room_image(upload: UploadFile) -> Image.Image:
    if upload.content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(status_code=415, detail={"code": "UNSUPPORTED_IMAGE_TYPE", "message": "Upload a PNG, JPEG or WebP room image."})
    raw = await upload.read(settings.max_upload_bytes + 1)
    if not raw or len(raw) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail={"code": "IMAGE_SIZE_INVALID", "message": "Image must be between 1 byte and 10 MB."})
    try:
        with Image.open(io.BytesIO(raw)) as check:
            if check.format not in {"PNG", "JPEG", "WEBP"}:
                raise HTTPException(status_code=415, detail={"code": "UNSUPPORTED_IMAGE_TYPE", "message": "Upload a PNG, JPEG or WebP room image."})
            if check.width * check.height > settings.max_image_pixels:
                raise HTTPException(status_code=413, detail={"code": "IMAGE_PIXEL_LIMIT", "message": "Image pixel dimensions exceed the configured limit."})
            check.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.load()
            return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_IMAGE", "message": "Image content could not be decoded safely."}) from exc


def _build_prompt(caption: str, style: str, notes: str | None, furniture: list[str], materials: list[str]) -> str:
    parts = [
        "Photorealistic interior architecture photograph, redesign this exact room while preserving its visible layout, windows, doors, camera angle and room proportions.",
        f"Interior style: {style}.",
        f"Observed room: {caption}.",
        f"Furniture direction: {', '.join(furniture[:6])}.",
        f"Materials: {', '.join(materials[:5])}.",
    ]
    if notes:
        parts.append(f"Customer design notes: {notes.strip()}.")
    parts.append("Realistic materials, balanced natural lighting, detailed but uncluttered interior, high-quality professional interior photography.")
    return " ".join(parts)[:3000]


def _health(status_value: str) -> HealthResponse:
    return HealthResponse(
        status=status_value,
        service=settings.service_name,
        analysis_model=models.analysis_model_id,
        generation_model=models.generation_model_id,
        analysis_loaded=models.analysis_loaded,
        generation_loaded=models.generation_loaded,
    )
