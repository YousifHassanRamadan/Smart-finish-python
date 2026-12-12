from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# The repository ships a Hugging Face cache at models/hub. Point the local
# libraries there by default while preserving an explicit deployment override.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "models"))

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image, ImageOps
from transformers import AutoProcessor, BlipForConditionalGeneration

from app.schemas import DesignSuggestions, ProductCandidate, RoomAnalysis
from app.settings import Settings


class ModelUnavailable(RuntimeError):
    pass


class GenerationTimeout(RuntimeError):
    pass


class ModelMemoryError(RuntimeError):
    pass


class ContentFiltered(RuntimeError):
    pass


@dataclass(frozen=True)
class GenerationOutput:
    image: Image.Image
    seed: int
    peak_vram_allocated_mb: float | None = None
    peak_vram_reserved_mb: float | None = None


STYLE_GUIDANCE: dict[str, dict[str, list[str]]] = {
    "modern": {"materials": ["polished stone", "brushed metal", "smooth oak"], "furniture": ["clean-lined sofa", "sculptural side table", "low-profile storage"], "lighting": ["layered recessed lighting", "minimal pendant"], "palette": ["warm white", "charcoal", "natural oak"]},
    "minimalist": {"materials": ["matte plaster", "light oak", "natural linen"], "furniture": ["low-profile seating", "simple storage", "uncluttered surfaces"], "lighting": ["soft indirect lighting", "simple pendant"], "palette": ["soft white", "sand", "pale oak"]},
    "scandinavian": {"materials": ["pale oak", "wool", "light linen"], "furniture": ["tapered-leg chair", "comfortable neutral sofa", "simple timber table"], "lighting": ["warm floor lamp", "soft pendant"], "palette": ["warm white", "pale wood", "muted sage"]},
    "industrial": {"materials": ["aged brick", "blackened steel", "reclaimed timber"], "furniture": ["leather lounge chair", "metal-frame shelving", "solid wood table"], "lighting": ["black metal pendant", "adjustable task light"], "palette": ["warm gray", "rust", "charcoal"]},
    "bohemian": {"materials": ["woven jute", "rattan", "textured cotton"], "furniture": ["layered lounge seating", "handcrafted side table", "woven accent chair"], "lighting": ["woven pendant", "warm ambient lamp"], "palette": ["terracotta", "cream", "olive"]},
    "traditional": {"materials": ["walnut", "natural wool", "classic stone"], "furniture": ["tailored sofa", "turned-leg table", "upholstered accent chair"], "lighting": ["classic chandelier", "fabric-shade table lamp"], "palette": ["ivory", "deep blue", "walnut"]},
    "coastal": {"materials": ["whitewashed wood", "linen", "woven seagrass"], "furniture": ["slipcovered sofa", "light timber coffee table", "woven lounge chair"], "lighting": ["natural fiber pendant", "soft table lamp"], "palette": ["sea glass", "white", "driftwood"]},
    "japandi": {"materials": ["light oak", "clay plaster", "woven paper"], "furniture": ["low timber seating", "simple round table", "minimal storage"], "lighting": ["paper lantern", "warm indirect lighting"], "palette": ["warm beige", "soft black", "natural oak"]},
    "contemporary": {"materials": ["textured stone", "smoked oak", "brushed brass"], "furniture": ["curved accent chair", "modular sofa", "statement coffee table"], "lighting": ["layered ceiling lighting", "sculptural floor lamp"], "palette": ["warm white", "taupe", "muted green"]},
    "mid-century modern": {"materials": ["teak", "boucle", "brushed brass"], "furniture": ["tapered-leg lounge chair", "low credenza", "compact sofa"], "lighting": ["globe pendant", "arc floor lamp"], "palette": ["mustard", "teak", "cream"]},
}


class LocalModels:
    """Loads local BLIP and Stable Diffusion weights lazily; generation is serialized."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self._generation_lock = threading.Lock()
        self._analysis_model = None
        self._analysis_processor = None
        self._generation_pipeline = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._device == "cpu":
            # Keep CPU inference responsive on machines with many logical cores but limited memory bandwidth.
            torch.set_num_threads(min(4, torch.get_num_threads()))

    @property
    def analysis_loaded(self) -> bool:
        return self._analysis_model is not None

    @property
    def generation_loaded(self) -> bool:
        return self._generation_pipeline is not None

    @property
    def generation_model_id(self) -> str:
        return self.settings.generation_model_id

    @property
    def analysis_model_id(self) -> str:
        return self.settings.analysis_model_id

    def _load_analysis(self) -> None:
        if self._analysis_model is not None:
            return
        try:
            processor = AutoProcessor.from_pretrained(
                self.settings.analysis_model_id, local_files_only=self.settings.local_files_only
            )
            model = BlipForConditionalGeneration.from_pretrained(
                self.settings.analysis_model_id,
                torch_dtype=torch.float32,
                local_files_only=self.settings.local_files_only,
            ).to("cpu")
            model.eval()
            self._analysis_processor, self._analysis_model = processor, model
        except Exception as exc:
            raise ModelUnavailable("Room analysis model is not available locally.") from exc

    def _load_generation(self) -> None:
        if self._generation_pipeline is not None:
            return
        try:
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.settings.generation_model_id,
                torch_dtype=dtype,
                # The checked-in cache contains fp16 UNet weights only. Load
                # those on CPU too; diffusers upcasts them to the requested dtype.
                variant="fp16",
                use_safetensors=True,
                local_files_only=self.settings.local_files_only,
            )
            pipe.enable_attention_slicing("max")
            if self._device == "cuda":
                # 4 GB GPUs need sequential offload; do not move the pipeline to CUDA first.
                pipe.enable_sequential_cpu_offload()
                pipe.vae.enable_slicing()
                pipe.vae.enable_tiling()
            else:
                pipe.to("cpu")
            self._generation_pipeline = pipe
        except Exception as exc:
            raise ModelUnavailable("Image generation model could not be loaded.") from exc

    def analyze(self, image: Image.Image) -> tuple[RoomAnalysis, str]:
        with self._lock, torch.inference_mode():
            self._load_analysis()
            inputs = self._analysis_processor(images=image.convert("RGB"), return_tensors="pt")
            output = self._analysis_model.generate(**inputs, max_new_tokens=32, num_beams=1)
            caption = self._analysis_processor.decode(output[0], skip_special_tokens=True).strip()
        if not caption:
            raise ModelUnavailable("Room analysis model returned an empty result.")
        style = "modern"
        guidance = STYLE_GUIDANCE[style]
        analysis = RoomAnalysis(
            caption=caption,
            room_type=_room_type(caption),
            palette=_palette(image),
            lighting_recommendations=guidance["lighting"][:3],
            material_recommendations=guidance["materials"][:4],
            furniture_suggestions=guidance["furniture"][:4],
        )
        return analysis, self.analysis_model_id

    def suggest(self, analysis: RoomAnalysis, style: str, notes: str | None, products: list[ProductCandidate]) -> tuple[DesignSuggestions, list[ProductCandidate]]:
        guidance = STYLE_GUIDANCE[style]
        selected = _rank_products(analysis.caption, style, notes, products) if products else []
        furniture = [item.name for item in selected[:6]] if selected else guidance["furniture"]
        description = f"A {style} interior redesign for a {analysis.room_type}, based on the submitted room photo. {analysis.caption}."
        if notes:
            description += f" Design notes: {notes.strip()}"
        if selected:
            description += " Incorporate the supplied marketplace items where they fit the room."
        return DesignSuggestions(
            description=description[:2000],
            palette=analysis.palette[:3] or guidance["palette"],
            furniture=furniture,
            materials=guidance["materials"][:5],
            lighting=guidance["lighting"][:4],
        ), selected

    def generate(self, image: Image.Image, prompt: str, seed: int, deadline: float) -> GenerationOutput:
        if not self._generation_lock.acquire(blocking=False):
            raise ModelUnavailable("Image generation is busy. Retry shortly.")
        try:
            self._load_generation()
            source = ImageOps.fit(image.convert("RGB"), (self.settings.image_size, self.settings.image_size), method=Image.Resampling.LANCZOS)
            generator_device = "cpu" if self._device == "cuda" else "cpu"
            generator = torch.Generator(device=generator_device).manual_seed(seed)
            if self._device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            def on_step_end(_pipe, _step, _timestep, callback_kwargs):
                if time.monotonic() > deadline:
                    raise GenerationTimeout("Image generation exceeded its time limit.")
                return callback_kwargs

            try:
                with torch.inference_mode():
                    result = self._generation_pipeline(
                        prompt=prompt,
                        image=source,
                        strength=0.68,
                        guidance_scale=7.0,
                        num_inference_steps=self.settings.generation_steps,
                        generator=generator,
                        callback_on_step_end=on_step_end,
                    )
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise ModelMemoryError("The local GPU ran out of memory during image generation.") from exc
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise ModelMemoryError("The local model ran out of memory during image generation.") from exc
                raise
            if time.monotonic() > deadline:
                raise GenerationTimeout("Image generation exceeded its time limit.")
            if not result.images or not isinstance(result.images[0], Image.Image):
                raise ModelUnavailable("The image model returned no image.")
            if getattr(result, "nsfw_content_detected", None) and any(result.nsfw_content_detected):
                raise ContentFiltered("Generated image did not pass the model safety filter.")
            peak_allocated = torch.cuda.max_memory_allocated() / 1024**2 if self._device == "cuda" else None
            peak_reserved = torch.cuda.max_memory_reserved() / 1024**2 if self._device == "cuda" else None
            return GenerationOutput(result.images[0].convert("RGB"), seed, peak_allocated, peak_reserved)
        finally:
            self._generation_lock.release()


def _palette(image: Image.Image) -> list[str]:
    quantized = image.convert("RGB").resize((96, 96)).quantize(colors=5, method=Image.Quantize.MEDIANCUT)
    colors = quantized.getpalette() or []
    result: list[str] = []
    for _count, color_index in quantized.getcolors(96 * 96) or []:
        offset = color_index * 3
        if offset + 2 < len(colors):
            result.append("#{:02X}{:02X}{:02X}".format(*colors[offset:offset + 3]))
    return result[:5] or ["#E8E1D7"]


def _room_type(caption: str) -> str:
    text = caption.casefold()
    for room in ("bedroom", "living room", "kitchen", "dining room", "bathroom", "office", "nursery"):
        if room in text:
            return room
    if "bed" in text:
        return "bedroom"
    if "sofa" in text or "couch" in text:
        return "living room"
    return "interior room"


def _tokens(value: str) -> set[str]:
    stop = {"with", "and", "the", "for", "room", "from", "this", "that", "your", "into", "style", "design", "item", "home"}
    return {word.strip(".,!?;:/()[]{}\"'").casefold() for word in value.split() if len(word) > 2} - stop


def _rank_products(caption: str, style: str, notes: str | None, products: list[ProductCandidate]) -> list[ProductCandidate]:
    query = _tokens(f"{caption} {style} {notes or ''}")
    ranked: list[tuple[int, int, ProductCandidate]] = []
    for index, product in enumerate(products):
        description = " ".join(filter(None, (product.name, product.description, product.category)))
        score = len(query & _tokens(description))
        ranked.append((score, -index, product))
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in ranked if row[0] > 0][:6]


def encode_png(image: Image.Image) -> tuple[str, int, int]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return __import__("base64").b64encode(buffer.getvalue()).decode("ascii"), image.width, image.height
