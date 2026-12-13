from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    service_name: str = "Smart Finish Local AI"
    service_api_key: SecretStr | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    max_upload_bytes: int = 10_000_000
    max_image_pixels: int = 20_000_000
    image_size: int = 512
    generation_steps: int = 20
    generation_timeout_seconds: int = 900
    analysis_model_id: str = "Salesforce/blip-image-captioning-base"
    generation_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    local_files_only: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
