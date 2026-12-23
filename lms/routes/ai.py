"""AI features: RAG course assistant (/chat) and attention tracking (/api/focus/*)."""

from flask import Blueprint, current_app, jsonify, request

from ..auth import current_user_id, login_required
from ..ratelimit import rate_limited
from ..services.focus import BadFrame, FocusUnavailable, decode_frame
from ..services.rag import RAGUnavailable

bp = Blueprint("ai", __name__)
MAX_QUESTION = 500


@bp.post("/chat")
@login_required
@rate_limited("RATE_LIMIT_CHAT_PER_MIN", "chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message") if isinstance(data.get("message"), str) else ""
    message = message.strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400
    if len(message) > MAX_QUESTION:
        return jsonify({"error": f"Questions are limited to {MAX_QUESTION} characters"}), 400
    try:
        return jsonify(current_app.extensions["rag"].answer(message))
    except RAGUnavailable as e:
        current_app.logger.warning("chat unavailable: %s", e)
        return jsonify({"error": "The course assistant is unavailable right now. Please try again later."}), 503


@bp.get("/api/focus/status")
def focus_status():
    return jsonify(current_app.extensions["focus"].status())


@bp.post("/api/focus/analyze")
@login_required
def analyze_focus():
    focus = current_app.extensions["focus"]
    if not focus.enabled:
        return jsonify({"error": "Focus tracking is not enabled on this server", "available": False}), 503
    data = request.get_json(silent=True) or {}
    try:
        frame = decode_frame(data.get("image"))
    except BadFrame as e:
        return jsonify({"error": str(e)}), 400
    try:
        return jsonify(focus.analyze(current_user_id(), frame))
    except FocusUnavailable as e:
        return jsonify({"error": str(e), "available": False}), 503
    except Exception:
        current_app.logger.exception("focus analysis failed")
        return jsonify({"error": "Focus analysis failed"}), 500


@bp.post("/api/focus/reset")
@login_required
def reset_focus():
    current_app.extensions["focus"].reset(current_user_id())
    return jsonify({"message": "Focus session reset"})
