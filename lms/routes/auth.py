import re

from flask import Blueprint, current_app, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from ..models import LoginActivity, User, db
from ..ratelimit import rate_limited

bp = Blueprint("auth", __name__, url_prefix="/api/auth")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8


def find_user_by_email(email):
    if not isinstance(email, str) or not email.strip():
        return None
    return User.query.filter(db.func.lower(User.email) == email.strip().lower()).first()


def _public(user: User) -> dict:
    return {"id": user.id, "name": user.name, "email": user.email, "role": user.role}


def _start_session(user: User) -> None:
    session.clear()  # new session id on login: prevents session fixation
    session.permanent = True
    session["user_id"] = user.id


@bp.post("/signup")
@rate_limited("RATE_LIMIT_LOGIN_PER_MIN", "signup")
def signup():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip() if isinstance(data.get("name"), str) else ""
    email = (data.get("email") or "").strip() if isinstance(data.get("email"), str) else ""
    password = data.get("password") if isinstance(data.get("password"), str) else ""

    if not all([name, email, password]):
        return jsonify({"message": "All fields are required"}), 400
    if len(name) > 100:
        return jsonify({"message": "Name is too long"}), 400
    if not EMAIL_RE.match(email) or len(email) > 254:
        return jsonify({"message": "Enter a valid email address"}), 400
    if len(password) < MIN_PASSWORD:
        return jsonify({"message": f"Password must be at least {MIN_PASSWORD} characters"}), 400
    if find_user_by_email(email):
        return jsonify({"message": "User already exists"}), 400

    # Self-signup always creates a student: the role is never taken from the
    # request body, otherwise anyone could register as an admin.
    user = User(name=name, email=email, password_hash=generate_password_hash(password), role="student", interests=[])
    db.session.add(user)
    db.session.commit()
    _start_session(user)
    current_app.logger.info("signup user_id=%s", user.id)
    return jsonify({"message": "Signup successful", "user": _public(user)})


@bp.post("/login")
@rate_limited("RATE_LIMIT_LOGIN_PER_MIN", "login")
def login():
    data = request.get_json(silent=True) or {}
    email, password = data.get("email"), data.get("password")
    user = find_user_by_email(email)
    if not user or not isinstance(password, str) or not check_password_hash(user.password_hash, password):
        return jsonify({"message": "Invalid credentials"}), 401

    db.session.add(LoginActivity(user_id=user.id))
    db.session.commit()
    _start_session(user)
    return jsonify({"message": "Login successful", "user": _public(user)})


@bp.post("/logout")
def logout():
    uid = session.pop("user_id", None)
    if uid is not None:
        current_app.extensions["focus"].reset(uid)
    session.clear()
    return jsonify({"message": "Logged out"})


@bp.get("/me")
def me():
    uid = session.get("user_id")
    user = db.session.get(User, uid) if uid is not None else None
    if user is None:
        return jsonify({"message": "Authentication required"}), 401
    return jsonify({"user": _public(user)})


@bp.post("/forgot")
@rate_limited("RATE_LIMIT_LOGIN_PER_MIN", "forgot")
def forgot_password():
    # Same response whether or not the account exists (no user enumeration).
    return jsonify({"message": "If this email exists, a reset link was sent (simulated)."})
