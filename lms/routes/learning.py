"""Dashboard, courses, progress and todos."""

from flask import Blueprint, jsonify, request

from ..auth import owner_required, require_auth
from ..models import Announcement, Course, Module, ModuleCompletion, Todo, User, db

bp = Blueprint("learning", __name__, url_prefix="/api")

DEFAULT_TODOS = [
    "Complete Module 2 of Python Basics",
    "Review Data Science Fundamentals",
    "Plan 30 minutes of study for tomorrow",
]
MAX_TODOS, MAX_TODO_LEN = 50, 300


def courses_overview(user_id: int) -> list[dict]:
    # One grouped query instead of one COUNT per course (avoids N+1).
    done = dict(
        db.session.query(ModuleCompletion.course_id, db.func.count(ModuleCompletion.id))
        .filter(ModuleCompletion.user_id == user_id)
        .group_by(ModuleCompletion.course_id)
        .all()
    )
    out = []
    for c in Course.query.order_by(Course.id).all():
        total = len(c.modules) or 1
        out.append(
            {
                "id": c.id,
                "title": c.title,
                "description": c.description or "",
                "progressPercent": round(done.get(c.id, 0) * 100.0 / total),
                "lastViewedAt": None,
            }
        )
    return out


def weekly_hours(user_id: int) -> float:
    # Rough estimate: each completed module is ~30 minutes of study.
    return round(ModuleCompletion.query.filter_by(user_id=user_id).count() * 0.5, 1)


@bp.get("/dashboard/<int:user_id>")
@owner_required
def dashboard(user_id: int):
    user = db.session.get(User, user_id)
    if not user:
        return jsonify({"message": "User not found"}), 404
    hours = weekly_hours(user_id)
    todos = [t.text for t in Todo.query.filter_by(user_id=user_id).order_by(Todo.position)] or list(DEFAULT_TODOS)
    return jsonify(
        {
            "user": {"id": user.id, "name": user.name, "role": user.role, "interests": user.interests or []},
            "coursesOverview": courses_overview(user_id),
            "summary": {
                "weeklyHours": hours,
                "activity": [la.timestamp.isoformat(timespec="seconds") + "Z" for la in user.login_activity],
                "status": "You are on track. Keep it up!"
                if hours >= 2
                else "You are slightly behind. Try to study a bit more.",
            },
            "announcements": [{"message": a.message, "date": a.date.isoformat()} for a in Announcement.query.all()],
            "recommended": [
                {"id": c.id, "title": c.title, "category": c.category, "level": c.level}
                for c in Course.query.order_by(Course.id).limit(2).all()
            ],
            "todos": todos,
        }
    )


@bp.get("/courses")
def list_courses():
    return jsonify(
        [
            {
                "id": c.id,
                "title": c.title,
                "category": c.category,
                "level": c.level,
                "isPaid": c.is_paid,
                "description": c.description,
            }
            for c in Course.query.order_by(Course.id).all()
        ]
    )


@bp.get("/courses/<int:course_id>")
def course_detail(course_id: int):
    course = db.session.get(Course, course_id)
    if not course:
        return jsonify({"message": "Course not found"}), 404
    return jsonify(course.to_dict())


@bp.post("/courses/<int:course_id>/complete")
def complete_module(course_id: int):
    data = request.get_json(silent=True) or {}
    user_id, module_id = data.get("userId"), data.get("moduleId")
    if not user_id or not module_id:
        return jsonify({"message": "userId and moduleId required"}), 400
    err = require_auth(user_id)
    if err:
        return err
    try:
        user_id, module_id = int(user_id), int(module_id)
    except (TypeError, ValueError):
        return jsonify({"message": "userId and moduleId must be integers"}), 400

    course = db.session.get(Course, course_id)
    if not course:
        return jsonify({"message": "Course not found"}), 404
    module = db.session.get(Module, module_id)
    if module is None or module.course_id != course_id:
        return jsonify({"message": "Module does not belong to this course"}), 400

    exists = ModuleCompletion.query.filter_by(user_id=user_id, course_id=course_id, module_id=module_id).first()
    if not exists:
        db.session.add(ModuleCompletion(user_id=user_id, course_id=course_id, module_id=module_id))
        try:
            db.session.commit()
        except Exception:  # concurrent duplicate: the unique constraint already holds
            db.session.rollback()

    progress = next((c for c in courses_overview(user_id) if c["id"] == course_id), None)
    return jsonify({"message": "Module marked as complete", "courseProgress": progress})


@bp.post("/todos/<int:user_id>")
@owner_required
def update_todos(user_id: int):
    data = request.get_json(silent=True) or {}
    todos = data.get("todos", [])
    if not isinstance(todos, list) or not all(isinstance(t, str) for t in todos):
        return jsonify({"message": "todos must be a list of strings"}), 400
    if len(todos) > MAX_TODOS or any(len(t) > MAX_TODO_LEN for t in todos):
        return jsonify({"message": f"At most {MAX_TODOS} todos of {MAX_TODO_LEN} characters"}), 400
    Todo.query.filter_by(user_id=user_id).delete()
    for idx, text in enumerate(todos):
        db.session.add(Todo(user_id=user_id, text=text.strip(), position=idx))
    db.session.commit()
    return jsonify({"message": "Todos updated"})
