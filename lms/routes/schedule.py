"""Study planner: tasks with due dates, priorities, snooze and stats."""

import datetime as dt

from flask import Blueprint, jsonify, request

from ..auth import owner_required
from ..models import Task, db
from ..timeutil import parse_iso, to_iso_z, utcnow

bp = Blueprint("schedule", __name__, url_prefix="/api/schedule")

PRIORITIES = {"low", "medium", "high"}
STATUSES = {"todo", "in_progress", "done", "snoozed"}
MAX_TITLE, MAX_NOTES = 200, 2000


class ValidationError(ValueError):
    pass


def _clean(payload: dict, partial: bool) -> dict:
    """Validate a task payload. partial=True for updates (only provided keys)."""
    if not isinstance(payload, dict):
        raise ValidationError("body must be a JSON object")
    out = {}
    if not partial or "title" in payload:
        title = payload.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValidationError("title is required")
        if len(title) > MAX_TITLE:
            raise ValidationError(f"title must be at most {MAX_TITLE} characters")
        out["title"] = title.strip()
    if "notes" in payload:
        notes = payload.get("notes") or ""
        if not isinstance(notes, str) or len(notes) > MAX_NOTES:
            raise ValidationError(f"notes must be a string of at most {MAX_NOTES} characters")
        out["notes"] = notes
    if "priority" in payload:
        if payload["priority"] not in PRIORITIES:
            raise ValidationError(f"priority must be one of {sorted(PRIORITIES)}")
        out["priority"] = payload["priority"]
    if "status" in payload:
        if payload["status"] not in STATUSES:
            raise ValidationError(f"status must be one of {sorted(STATUSES)}")
        out["status"] = payload["status"]
    if "dueAt" in payload and payload["dueAt"]:
        try:
            out["dueAt"] = to_iso_z(parse_iso(payload["dueAt"]))
        except (ValueError, TypeError) as e:
            raise ValidationError("dueAt must be an ISO-8601 datetime") from e
    if "durationMinutes" in payload:
        try:
            minutes = int(payload["durationMinutes"] or 0)
        except (TypeError, ValueError) as e:
            raise ValidationError("durationMinutes must be an integer") from e
        if not 0 <= minutes <= 24 * 60:
            raise ValidationError("durationMinutes must be between 0 and 1440")
        out["durationMinutes"] = minutes
    if "recurrence" in payload:
        out["recurrence"] = payload["recurrence"]
    return out


def _task(user_id: int, task_id: int):
    return Task.query.filter_by(id=task_id, userId=user_id).first()


def _bad(e: Exception):
    return jsonify({"message": str(e)}), 400


@bp.get("/<int:user_id>")
@owner_required
def list_tasks(user_id: int):
    days = request.args.get("days", default=7, type=int)
    days = max(1, min(days, 365))
    horizon = utcnow() + dt.timedelta(days=days)
    tasks = []
    for t in Task.query.filter_by(userId=user_id).all():
        try:
            if parse_iso(t.dueAt) <= horizon:
                tasks.append(t.to_dict())
        except ValueError:
            continue
    tasks.sort(key=lambda x: x.get("dueAt") or "")
    return jsonify({"tasks": tasks})


@bp.post("/<int:user_id>")
@owner_required
def create_task(user_id: int):
    try:
        data = _clean(request.get_json(silent=True) or {}, partial=False)
    except ValidationError as e:
        return _bad(e)
    now = to_iso_z(utcnow())
    task = Task(
        userId=user_id,
        title=data["title"],
        notes=data.get("notes", ""),
        dueAt=data.get("dueAt") or to_iso_z(utcnow() + dt.timedelta(hours=1)),
        durationMinutes=data.get("durationMinutes", 0),
        priority=data.get("priority", "medium"),
        status=data.get("status", "todo"),
        recurrence=data.get("recurrence"),
        createdAt=now,
        updatedAt=now,
    )
    db.session.add(task)
    db.session.commit()
    return jsonify({"message": "Task created", "task": task.to_dict()})


@bp.put("/<int:user_id>/<int:task_id>")
@owner_required
def update_task(user_id: int, task_id: int):
    task = _task(user_id, task_id)
    if task is None:
        return jsonify({"message": "Task not found"}), 404
    try:
        data = _clean(request.get_json(silent=True) or {}, partial=True)
    except ValidationError as e:
        return _bad(e)
    for key, value in data.items():
        setattr(task, key, value)
    task.updatedAt = to_iso_z(utcnow())
    db.session.commit()
    return jsonify({"message": "Task updated", "task": task.to_dict()})


@bp.delete("/<int:user_id>/<int:task_id>")
@owner_required
def delete_task(user_id: int, task_id: int):
    task = _task(user_id, task_id)
    if task is None:
        return jsonify({"message": "Task not found"}), 404
    db.session.delete(task)
    db.session.commit()
    return jsonify({"message": "Task deleted"})


@bp.post("/<int:user_id>/<int:task_id>/complete")
@owner_required
def complete_task(user_id: int, task_id: int):
    task = _task(user_id, task_id)
    if task is None:
        return jsonify({"message": "Task not found"}), 404
    task.status = "done"
    task.updatedAt = to_iso_z(utcnow())
    db.session.commit()
    return jsonify({"message": "Task completed", "task": task.to_dict()})


@bp.post("/<int:user_id>/<int:task_id>/snooze")
@owner_required
def snooze_task(user_id: int, task_id: int):
    data = request.get_json(silent=True) or {}
    try:
        minutes = int(data.get("minutes"))
    except (TypeError, ValueError):
        return jsonify({"message": "minutes required"}), 400
    if not 1 <= minutes <= 7 * 24 * 60:
        return jsonify({"message": "minutes must be between 1 and 10080"}), 400
    task = _task(user_id, task_id)
    if task is None:
        return jsonify({"message": "Task not found"}), 404
    try:
        due = parse_iso(task.dueAt)
    except ValueError:
        due = utcnow()
    task.dueAt = to_iso_z(due + dt.timedelta(minutes=minutes))
    task.status = "snoozed"
    task.updatedAt = to_iso_z(utcnow())
    db.session.commit()
    return jsonify({"message": "Task snoozed", "task": task.to_dict()})


@bp.get("/<int:user_id>/stats")
@owner_required
def stats(user_id: int):
    tasks = Task.query.filter_by(userId=user_id).all()
    done = sum(1 for t in tasks if t.status == "done")
    return jsonify({"stats": {"pending": len(tasks) - done, "completed": done, "total": len(tasks)}})
