from pathlib import Path

from pydantic_settings import (
    BaseSettings,
)


class Settings(BaseSettings):
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data" / "protocols"
    QDRANT_PATH: Path = PROJECT_ROOT / "qdrant_storage"
    COLLECTION_NAME: str = "clinical_protocols"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    CHUNK_SIZE: int = 350
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 2
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4o-mini"
    MLFLOW_TRACKING_URI: str = "sqlite:///mlruns.db"


settings = Settings()
