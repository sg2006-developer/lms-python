"""Configuration from environment variables.

APP_ENV=production turns on the strict settings (secure cookies, mandatory
SECRET_KEY, no demo accounts). Everything else has a safe local default.
"""

from __future__ import annotations

import datetime
import os

_INSECURE_DEFAULT_KEY = "dev-only-insecure-secret-key"


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _database_url() -> str:
    url = os.environ.get("DATABASE_URL", "sqlite:///local.db")
    # Some hosts (Heroku, Render) hand out postgres://; SQLAlchemy wants postgresql://
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


def load_config() -> dict:
    env = os.environ.get("APP_ENV", "development").lower()
    prod = env == "production"
    secret = os.environ.get("SECRET_KEY", "")
    if prod and (not secret or secret.startswith("change-me") or secret == _INSECURE_DEFAULT_KEY):
        raise RuntimeError(
            "APP_ENV=production requires a real SECRET_KEY (python -c 'import secrets; print(secrets.token_hex(32))')"
        )

    return {
        "APP_ENV": env,
        "SECRET_KEY": secret or _INSECURE_DEFAULT_KEY,
        "PERMANENT_SESSION_LIFETIME": datetime.timedelta(days=7),
        # Caddy terminates HTTPS in production; plain http://localhost needs this off.
        "SESSION_COOKIE_SECURE": _bool("SESSION_COOKIE_SECURE", prod),
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        # Webcam frames are base64 JPEGs; 4 MB is plenty and caps abuse.
        "MAX_CONTENT_LENGTH": _int("MAX_CONTENT_LENGTH", 4 * 1024 * 1024),
        "SQLALCHEMY_DATABASE_URI": _database_url(),
        "SQLALCHEMY_TRACK_MODIFICATIONS": False,
        "SQLALCHEMY_ENGINE_OPTIONS": {"pool_pre_ping": True},
        "SEED_DEMO_DATA": _bool("SEED_DEMO_DATA", True),
        "SEED_DEMO_USERS": _bool("SEED_DEMO_USERS", not prod),
        "CORS_ORIGINS": [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()],
        "LOG_LEVEL": os.environ.get("LOG_LEVEL", "INFO"),
        "RATE_LIMIT_LOGIN_PER_MIN": _int("RATE_LIMIT_LOGIN_PER_MIN", 10),
        "RATE_LIMIT_CHAT_PER_MIN": _int("RATE_LIMIT_CHAT_PER_MIN", 20),
        # ---- RAG course assistant ----
        # Either call a standalone RAG service (github.com/sg2006-developer/RAG) ...
        "RAG_SERVICE_URL": os.environ.get("RAG_SERVICE_URL", "").rstrip("/"),
        # ... or search embeddings in-process with Ollama.
        "EMBEDDINGS_FILE": os.environ.get("EMBEDDINGS_FILE", "embeddings.joblib"),
        "OLLAMA_BASE_URL": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api").rstrip("/"),
        "EMBED_MODEL": os.environ.get("EMBED_MODEL", "bge-m3"),
        "GEN_MODEL": os.environ.get("GEN_MODEL", "llama3.2"),
        "CHAT_TOP_K": _int("CHAT_TOP_K", 6),
        "VIDEO_URL_BASE": os.environ.get("VIDEO_URL_BASE", ""),
        "LLM_TIMEOUT": _int("LLM_TIMEOUT", 60),
        # ---- Focus / attention tracking ----
        "FOCUS_ENABLED": _bool("FOCUS_ENABLED", True),
        # auto | landmarker | haar
        "FOCUS_BACKEND": os.environ.get("FOCUS_BACKEND", "auto").lower(),
        "FACE_LANDMARKER_MODEL": os.environ.get("FACE_LANDMARKER_MODEL", "deep_learning/models/face_landmarker.task"),
        # The C3D engagement model needs torch + a 111 MB checkpoint, so it is opt-in.
        "C3D_ENABLED": _bool("C3D_ENABLED", False),
        "C3D_MODEL_PATH": os.environ.get("C3D_MODEL_PATH", "deep_learning/checkpoints/best_model.pth"),
        "FOCUS_SESSION_TTL": _int("FOCUS_SESSION_TTL", 600),
    }
