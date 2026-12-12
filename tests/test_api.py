import base64
import io
import json
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from app import main
from app.schemas import DesignSuggestions, RoomAnalysis


def png_bytes() -> bytes:
    image = Image.new("RGB", (96, 64), "#C5B69F")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class FakeModels:
    analysis_loaded = True
    generation_loaded = True
    analysis_model_id = "test-room-model"
    generation_model_id = "test-image-model"

    def analyze(self, image):
        return RoomAnalysis(
            caption="a living room with a sofa",
            room_type="living room",
            palette=["#C5B69F"],
            lighting_recommendations=["warm pendant"],
            material_recommendations=["oak"],
            furniture_suggestions=["sofa"],
        ), self.analysis_model_id

    def suggest(self, analysis, style, notes, products):
        selected = products[:1]
        return DesignSuggestions(
            description=f"{style} living room",
            palette=analysis.palette,
            furniture=[item.name for item in selected] or ["sofa"],
            materials=["oak"],
            lighting=["warm pendant"],
        ), selected

    def generate(self, image, prompt, seed, deadline):
        return SimpleNamespace(image=Image.new("RGB", (512, 512), "#B9A78D"), seed=seed)


def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(main, "models", FakeModels())
    monkeypatch.setattr(main.settings, "service_api_key", SecretStr("test-internal-key"))
    return TestClient(main.app)


def test_live_health_is_public_and_generation_requires_internal_key(monkeypatch):
    with client(monkeypatch) as api:
        assert api.get("/health/live").status_code == 200
        response = api.post(
            "/api/v1/designs/creative",
            files={"image": ("room.png", png_bytes(), "image/png")},
            data={"request_json": json.dumps({"style": "modern"})},
        )
        assert response.status_code == 401


def test_creative_design_returns_valid_generated_image_and_analysis(monkeypatch):
    with client(monkeypatch) as api:
        response = api.post(
            "/api/v1/designs/creative",
            headers={"Authorization": "Bearer test-internal-key"},
            files={"image": ("room.png", png_bytes(), "image/png")},
            data={"request_json": json.dumps({"style": "scandinavian", "design_notes": "keep windows clear"})},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "succeeded"
        assert payload["analysis"]["room_type"] == "living room"
        image = Image.open(io.BytesIO(base64.b64decode(payload["generated_image"]["data_base64"])))
        assert image.size == (512, 512)


def test_marketplace_only_returns_product_ids_from_catalog_candidates(monkeypatch):
    with client(monkeypatch) as api:
        product_ids = [uuid4(), uuid4()]
        request = {
            "style": "modern",
            "products": [
                {"id": str(product_ids[0]), "name": "Oak side table", "price": "120.00", "currency": "EGP"},
                {"id": str(product_ids[1]), "name": "Blue sofa", "price": "500.00", "currency": "EGP"},
            ],
        }
        response = api.post(
            "/api/v1/designs/marketplace",
            headers={"Authorization": "Bearer test-internal-key"},
            files={"image": ("room.png", png_bytes(), "image/png")},
            data={"request_json": json.dumps(request)},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert set(payload["selected_product_ids"]).issubset({str(value) for value in product_ids})
        assert "price" not in payload
        assert payload["generation_mode"] == "marketplace"


def test_invalid_image_and_unknown_style_are_rejected(monkeypatch):
    with client(monkeypatch) as api:
        headers = {"Authorization": "Bearer test-internal-key"}
        invalid_image = api.post(
            "/api/v1/rooms/analyze",
            headers=headers,
            files={"image": ("room.png", b"not a png", "image/png")},
        )
        assert invalid_image.status_code == 422
        invalid_style = api.post(
            "/api/v1/designs/creative",
            headers=headers,
            files={"image": ("room.png", png_bytes(), "image/png")},
            data={"request_json": json.dumps({"style": "made-up-style"})},
        )
        assert invalid_style.status_code == 422
