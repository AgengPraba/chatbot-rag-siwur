import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache
from dotenv import load_dotenv

# Load .env file (override=True to ensure .env values take precedence over system env)
load_dotenv(Path(__file__).parent.parent / ".env", override=True)

class Settings(BaseSettings):
    # API Keys
    gemini_api_key: str = ""  # Now used for OpenRouter API key
    
    # OpenRouter Settings
    openrouter_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_model: str = "google/gemini-2.0-flash-001"
    openrouter_site_url: str = "https://siwur.app"  # Optional: for rankings
    openrouter_site_name: str = "SIWUR POS System"  # Optional: for rankings
    
    # Database
    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_name: str = "siwur_livewire"
    db_user: str = "siwur_user"
    db_password: str = "passwordku123"
    
    # Paths
    base_dir: Path = Path(__file__).parent.parent
    manual_path: Path = base_dir / "general_manuals" / "siwur_complete_manual.txt"
    chroma_persist_dir: Path = base_dir / "manual_index"  # Persistent index directory
    
    # RAG Settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 4
    max_retries: int = 3
    
    # Model Settings (Legacy - kept for compatibility)
    gemini_model: str = "gemini-2.0-flash"
    embedding_model: str = "models/embedding-001"
    temperature: float = 0.1
    
    # MBA Settings
    mba_min_support: float = 0.01
    mba_min_confidence: float = 0.3
    mba_days_lookback: int = 90
    
    @property
    def database_url(self) -> str:
        return f"mysql+pymysql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

@lru_cache()
def get_settings() -> Settings:
    return Settings()

settings = get_settings()
