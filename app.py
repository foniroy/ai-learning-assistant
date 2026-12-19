from __future__ import annotations

import os

from flask import Flask

from config import Config
from routes.api import api_bp
from routes.pages import pages_bp
from services.ai_service import AIService
from services.rag_service import RAGRetriever
from services.session_store import SessionStore


def create_app(config_object: type[Config] = Config) -> Flask:
    """Create and configure the Flask application without a traditional database."""
    app = Flask(__name__)
    app.config.from_object(config_object)

    ai_service = AIService(
        api_key=app.config.get("OPENAI_API_KEY", ""),
        base_url=app.config.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=app.config.get("OPENAI_MODEL", "gpt-4o-mini"),
        embedding_model=app.config.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        whisper_model=app.config.get("OPENAI_WHISPER_MODEL", "whisper-1"),
    )
    session_store = SessionStore(
        ttl_seconds=app.config.get("SESSION_TTL_SECONDS", 21600)
    )
    rag_retriever = RAGRetriever(ai_service=ai_service)

    app.extensions["ai_service"] = ai_service
    app.extensions["session_store"] = session_store
    app.extensions["rag_retriever"] = rag_retriever

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)
    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5050"))
    app.run(debug=True, host="127.0.0.1", port=port)
