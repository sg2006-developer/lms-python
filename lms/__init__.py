"""Learnova: an AI-powered LMS with RAG video search and attention tracking."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

__version__ = "2.0.0"

ROOT = Path(__file__).resolve().parent.parent


def create_app(overrides: dict | None = None, *, rag=None, focus=None) -> Flask:
    """Application factory. `rag`/`focus` services can be injected for tests."""
    from .config import load_config
    from .models import db
    from .seed import seed_all
    from .services.focus import FocusService
    from .services.rag import RAGService

    app = Flask(__name__, static_folder=str(ROOT / "public"), static_url_path="")
    app.config.update(load_config())
    app.config.update(overrides or {})
    logging.basicConfig(
        level=app.config["LOG_LEVEL"], format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=False
    )

    if app.config["CORS_ORIGINS"]:
        from flask_cors import CORS

        CORS(app, origins=app.config["CORS_ORIGINS"], supports_credentials=True)

    db.init_app(app)
    with app.app_context():
        db.create_all()
        if app.config["SEED_DEMO_DATA"]:
            seed_all(demo_users=app.config["SEED_DEMO_USERS"])

    app.extensions["rag"] = rag or RAGService(app.config)
    app.extensions["focus"] = focus or FocusService(app.config)

    from .routes import ai, auth, health, learning, schedule

    for module in (auth, learning, schedule, ai, health):
        app.register_blueprint(module.bp)

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        # Camera is needed for focus tracking on our own origin only.
        resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=()")
        return resp

    @app.errorhandler(HTTPException)
    def http_error(e: HTTPException):
        if request.path.startswith("/api/") or request.path == "/chat":
            return jsonify({"message": e.description, "error": e.name}), e.code
        return e

    @app.errorhandler(Exception)
    def unhandled(e: Exception):
        if isinstance(e, HTTPException):
            return http_error(e)
        app.logger.exception("unhandled error on %s", request.path)
        return jsonify({"message": "Internal server error", "error": "internal"}), 500

    return app
