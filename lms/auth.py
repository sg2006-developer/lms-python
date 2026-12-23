"""Session-based auth helpers shared by the route modules."""

from __future__ import annotations

from functools import wraps

from flask import jsonify, session


def current_user_id() -> int | None:
    uid = session.get("user_id")
    try:
        return int(uid) if uid is not None else None
    except (TypeError, ValueError):
        return None


def require_auth(url_user_id):
    """Return None if the session owns url_user_id, else a (response, status) tuple.

    401 when not logged in, 403 when logged in as someone else (prevents IDOR:
    the user id in the URL is never trusted on its own).
    """
    uid = current_user_id()
    if uid is None:
        return jsonify({"message": "Authentication required"}), 401
    try:
        if uid != int(url_user_id):
            return jsonify({"message": "Forbidden"}), 403
    except (TypeError, ValueError):
        return jsonify({"message": "Forbidden"}), 403
    return None


def owner_required(fn):
    """Decorator for routes with a <user_id> path parameter."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        err = require_auth(kwargs.get("user_id"))
        if err:
            return err
        return fn(*args, **kwargs)

    return wrapper


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if current_user_id() is None:
            return jsonify({"message": "Authentication required", "error": "Authentication required"}), 401
        return fn(*args, **kwargs)

    return wrapper
