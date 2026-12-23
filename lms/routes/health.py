from flask import Blueprint, current_app, jsonify
from sqlalchemy import text

from .. import __version__
from ..models import db

bp = Blueprint("health", __name__)


@bp.get("/healthz")
def healthz():
    """Liveness: the process is up."""
    return jsonify({"status": "ok", "version": __version__})


@bp.get("/readyz")
def readyz():
    """Readiness: database reachable, plus the state of each optional AI component."""
    try:
        db.session.execute(text("SELECT 1"))
        db_ok = True
    except Exception as e:  # pragma: no cover - needs a broken DB
        current_app.logger.error("readiness DB check failed: %s", e)
        db_ok = False
    body = {
        "status": "ok" if db_ok else "unavailable",
        "database": db_ok,
        "rag": current_app.extensions["rag"].status(),
        "focus": current_app.extensions["focus"].status(),
    }
    return jsonify(body), 200 if db_ok else 503
