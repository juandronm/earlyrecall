"""Settings read from EARLYRECALL_* environment variables or a local .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EARLYRECALL_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://earlyrecall:earlyrecall@127.0.0.1:5433/earlyrecall"
    data_dir: Path = Path("data/raw")
    # Any OpenAI-compatible server: Ollama locally, vLLM on the GPU box later
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen3:8b"
