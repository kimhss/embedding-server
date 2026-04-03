from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EMBED_",
        env_file=".env",
        extra="ignore",
    )

    model_name: str = "BAAI/bge-m3"
    model_cache_dir: Optional[str] = None

    max_text_length: int = 8192
    max_batch_size: int = 32

    max_concurrent: int = 2


settings = Settings()