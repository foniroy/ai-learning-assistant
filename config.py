import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-session-secret-change-in-prod")
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB max upload

    # AI / LLM Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    OPENAI_WHISPER_MODEL = os.getenv("OPENAI_WHISPER_MODEL", "whisper-1").strip()

    # Optional Tesseract OCR executable path
    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()

    # RAG & Session Settings
    CHUNK_SIZE = 900
    CHUNK_OVERLAP = 150
    SESSION_TTL_SECONDS = 60 * 60 * 6  # 6 hours temporary session retention
