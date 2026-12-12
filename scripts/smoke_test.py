from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import httpx

from app.settings import get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an actual local room-analysis and image-generation request.")
    parser.add_argument("--image", type=Path, help="Input room image. Defaults to the generated local demo room.")
    parser.add_argument("--style", default="scandinavian")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    image_path = args.image or (root / "artifacts" / "sample_room.png")
    if not image_path.exists():
        raise SystemExit("Input image missing. Run scripts/create_demo_room.py first or pass --image.")
    settings = get_settings()
    if settings.service_api_key is None:
        raise SystemExit("Set SERVICE_API_KEY in Ai-backend/.env before calling the service.")
    output_dir = root / "artifacts"
    output_dir.mkdir(exist_ok=True)
    headers = {"Authorization": f"Bearer {settings.service_api_key.get_secret_value()}"}
    started = time.perf_counter()
    with httpx.Client(base_url=f"http://{settings.host}:{settings.port}", timeout=settings.generation_timeout_seconds + 120) as client:
        with image_path.open("rb") as image_file:
            response = client.post(
                "/api/v1/designs/creative",
                headers=headers,
                files={"image": (image_path.name, image_file, "image/png")},
                data={"request_json": json.dumps({"style": args.style, "design_notes": "Keep the original room layout and windows."})},
            )
    if response.status_code != 200:
        raise SystemExit(f"AI request failed ({response.status_code}): {response.text[:1000]}")
    payload = response.json()
    image_data = base64.b64decode(payload["generated_image"]["data_base64"], validate=True)
    output_path = output_dir / "generated_interior.png"
    output_path.write_bytes(image_data)
    print(json.dumps({
        "status": payload["status"],
        "generation_mode": payload["generation_mode"],
        "model": payload["model"],
        "analysis": payload["analysis"],
        "design": payload["design"],
        "generated_image": {"path": str(output_path), "width": payload["generated_image"]["width"], "height": payload["generated_image"]["height"], "bytes": len(image_data)},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
