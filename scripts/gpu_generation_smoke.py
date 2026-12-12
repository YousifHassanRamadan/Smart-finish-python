from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from app.ai_models import LocalModels
from app.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and measure a real local GPU room redesign.")
    parser.add_argument("--input", type=Path, default=Path("artifacts/gpu_test_input.jpg"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/gpu_generated_room.png"))
    parser.add_argument("--seed", type=int, default=314159)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA is not available in this Python environment (torch={torch.__version__}, "
            f"compiled_cuda={torch.version.cuda!r}). Install the CUDA wheel before running this test."
        )

    torch.cuda.init()
    device_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    settings = get_settings()
    models = LocalModels(settings)

    print(json.dumps({
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": device_name,
        "total_vram_gb": round(total_vram, 2),
        "model": settings.generation_model_id,
        "precision": "fp16",
        "image_size": settings.image_size,
        "requested_steps": settings.generation_steps,
        "effective_denoising_steps": int(settings.generation_steps * 0.68),
        "img2img_strength": 0.68,
        "input": str(args.input),
    }, indent=2), flush=True)

    if not args.input.is_file():
        raise SystemExit(f"Input image not found: {args.input}")

    load_started = time.perf_counter()
    models._load_generation()
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_started
    image = Image.open(args.input).convert("RGB")

    started = time.perf_counter()
    result = models.generate(
        image,
        "Photorealistic Scandinavian redesign of this empty apartment room as a welcoming living room, "
        "light oak furniture, neutral linen sofa, warm layered lighting, natural materials, area rug, "
        "tasteful plants and framed art; preserve the original walls, floor, door, windows, camera view, "
        "and room proportions.",
        args.seed,
        time.monotonic() + settings.generation_timeout_seconds,
    )
    torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.image.save(args.output, format="PNG", optimize=True)
    print(json.dumps({
        "status": "succeeded",
        "model_load_seconds": round(model_load_seconds, 2),
        "generation_seconds": round(generation_seconds, 2),
        "peak_vram_allocated_mb": round(result.peak_vram_allocated_mb or 0, 1),
        "peak_vram_reserved_mb": round(result.peak_vram_reserved_mb or 0, 1),
        "output": str(args.output),
        "output_dimensions": list(result.image.size),
        "seed": result.seed,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
