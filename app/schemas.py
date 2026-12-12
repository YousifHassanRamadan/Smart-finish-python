from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


StyleName = Literal[
    "modern", "minimalist", "scandinavian", "industrial", "bohemian",
    "traditional", "coastal", "japandi", "contemporary", "mid-century modern",
]


class RoomAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caption: str
    room_type: str
    palette: list[str] = Field(min_length=1, max_length=5)
    lighting_recommendations: list[str] = Field(max_length=5)
    material_recommendations: list[str] = Field(max_length=8)
    furniture_suggestions: list[str] = Field(max_length=8)


class DesignSuggestions(BaseModel):
    description: str
    palette: list[str] = Field(min_length=1, max_length=5)
    furniture: list[str] = Field(max_length=8)
    materials: list[str] = Field(max_length=8)
    lighting: list[str] = Field(max_length=5)


class ProductCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=1200)
    category: str | None = Field(default=None, max_length=120)
    price: Decimal = Field(ge=0, max_digits=18, decimal_places=2)
    currency: str = Field(min_length=3, max_length=3)
    image_reference: str | None = Field(default=None, max_length=1000)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        return value.upper()

    @field_validator("image_reference")
    @classmethod
    def validate_image_reference(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # References are metadata only. The service never fetches caller-provided URLs.
        if not (value.startswith("https://") or value.startswith("/")):
            raise ValueError("image_reference must be an HTTPS URL or application-relative path")
        return value


class MarketplaceDesignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    style: StyleName
    design_notes: str | None = Field(default=None, max_length=1200)
    products: list[ProductCandidate] = Field(min_length=1, max_length=40)

    @field_validator("products")
    @classmethod
    def product_ids_must_be_unique(cls, products: list[ProductCandidate]) -> list[ProductCandidate]:
        ids = [product.id for product in products]
        if len(ids) != len(set(ids)):
            raise ValueError("product IDs must be unique")
        return products


class CreativeDesignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    style: StyleName
    design_notes: str | None = Field(default=None, max_length=1200)


class GeneratedImage(BaseModel):
    media_type: Literal["image/png"] = "image/png"
    data_base64: str
    width: int
    height: int
    seed: int


class AnalysisResponse(BaseModel):
    status: Literal["succeeded"] = "succeeded"
    model: str
    analysis: RoomAnalysis


class DesignResponse(BaseModel):
    status: Literal["succeeded"] = "succeeded"
    generation_mode: Literal["creative", "marketplace"]
    model: str
    analysis: RoomAnalysis
    design: DesignSuggestions
    selected_product_ids: list[UUID] = Field(default_factory=list)
    generated_image: GeneratedImage


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    service: str
    analysis_model: str
    generation_model: str
    analysis_loaded: bool
    generation_loaded: bool


class ErrorResponse(BaseModel):
    code: str
    message: str
