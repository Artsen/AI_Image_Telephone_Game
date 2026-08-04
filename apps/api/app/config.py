from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    openai_api_key: str | None = None
    image_telephone_data_dir: Path = Path("data")
    image_telephone_mock_generation: bool = False
    image_telephone_mock_delay_ms: int = 0
    image_telephone_mock_transient_failures: int = 0
    image_telephone_mock_permanent_failure: bool = False
    image_telephone_api_host: str = "127.0.0.1"
    image_telephone_api_port: int = 8000
    image_telephone_web_host: str = "127.0.0.1"
    image_telephone_web_port: int = 5173
    image_telephone_export_workers: int = 1
    image_telephone_candidate_workers: int = Field(default=1, ge=1, le=4)
    image_telephone_mock_candidate_failure_slots: str = ""
    image_telephone_max_export_bytes: int = 512 * 1024 * 1024
    image_telephone_max_export_duration_seconds: int = 300
    image_telephone_export_font_path: Path | None = None
    image_telephone_ffmpeg_path: Path | None = None
    image_telephone_prompt_model: str = "gpt-5.6-luna"
    image_telephone_prompt_reasoning_effort: str = "low"
    image_telephone_prompt_max_output_tokens: int = 1200
    image_telephone_prompt_context_max_edge: int = 512
    image_telephone_prompt_max_retries: int = 2
    max_upload_bytes: int = 20 * 1024 * 1024
