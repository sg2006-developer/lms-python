import datetime as dt


def _due(hours):
    return (dt.datetime.now(dt.UTC) + dt.timedelta(hours=hours)).replace(microsecond=0).isoformat()


def test_task_lifecycle(client, student):
    base = f"/api/schedule/{student}"
    r = client.post(
        base, json={"title": "Watch CSS video", "dueAt": _due(2), "priority": "high", "durationMinutes": 30}
    )
    assert r.status_code == 200
    task = r.get_json()["task"]
    assert task["dueAt"].endswith("Z") and task["priority"] == "high"
    tid = task["id"]

    assert [t["id"] for t in client.get(base).get_json()["tasks"]] == [tid]

    r = client.put(f"{base}/{tid}", json={"title": "Watch CSS box model", "status": "in_progress"})
    assert r.get_json()["task"]["title"] == "Watch CSS box model"

    before = r.get_json()["task"]["dueAt"]
    r = client.post(f"{base}/{tid}/snooze", json={"minutes": 15})
    after = r.get_json()["task"]
    assert after["status"] == "snoozed"
    delta = dt.datetime.fromisoformat(after["dueAt"][:-1]) - dt.datetime.fromisoformat(before[:-1])
    assert delta == dt.timedelta(minutes=15)

    assert client.post(f"{base}/{tid}/complete").get_json()["task"]["status"] == "done"
    assert client.get(f"{base}/stats").get_json()["stats"] == {"pending": 0, "completed": 1, "total": 1}
    assert client.delete(f"{base}/{tid}").status_code == 200
    assert client.delete(f"{base}/{tid}").status_code == 404


def test_default_due_and_horizon(client, student):
    base = f"/api/schedule/{student}"
    client.post(base, json={"title": "soon"})
    client.post(base, json={"title": "far", "dueAt": _due(24 * 30)})
    assert [t["title"] for t in client.get(f"{base}?days=7").get_json()["tasks"]] == ["soon"]
    assert len(client.get(f"{base}?days=60").get_json()["tasks"]) == 2


def test_timezone_offsets_normalised_to_utc(client, student):
    t = client.post(f"/api/schedule/{student}", json={"title": "x", "dueAt": "2030-01-01T10:00:00+05:30"}).get_json()
    assert t["task"]["dueAt"] == "2030-01-01T04:30:00Z"


def test_validation_errors(client, student):
    base = f"/api/schedule/{student}"
    assert client.post(base, json={}).status_code == 400
    assert client.post(base, json={"title": "x", "priority": "urgent"}).status_code == 400
    assert client.post(base, json={"title": "x", "dueAt": "tomorrow"}).status_code == 400
    assert client.post(base, json={"title": "x", "durationMinutes": "abc"}).status_code == 400
    assert client.post(base, json={"title": "x" * 201}).status_code == 400
    tid = client.post(base, json={"title": "ok"}).get_json()["task"]["id"]
    assert client.put(f"{base}/{tid}", json={"status": "weird"}).status_code == 400
    assert client.put(f"{base}/{tid}", json={"dueAt": "nope"}).status_code == 400
    assert client.post(f"{base}/{tid}/snooze", json={}).status_code == 400
    assert client.post(f"{base}/{tid}/snooze", json={"minutes": 0}).status_code == 400
    assert client.put(f"{base}/999", json={"title": "x"}).status_code == 404


def test_cannot_touch_other_users_tasks(client, student):
    assert client.get(f"/api/schedule/{student + 1}").status_code == 403
    assert client.post(f"/api/schedule/{student + 1}", json={"title": "x"}).status_code == 403
