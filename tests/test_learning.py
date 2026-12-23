from .conftest import login


def test_courses_public(client):
    courses = client.get("/api/courses").get_json()
    assert len(courses) == 4
    detail = client.get(f"/api/courses/{courses[0]['id']}").get_json()
    assert detail["modules"] and detail["media_type"] == "video"
    assert client.get("/api/courses/999").status_code == 404


def test_dashboard_requires_owner(client, student):
    assert client.get(f"/api/dashboard/{student}").status_code == 200
    other = student + 1
    assert client.get(f"/api/dashboard/{other}").status_code == 403


def test_dashboard_anonymous(client):
    assert client.get("/api/dashboard/1").status_code == 401


def test_dashboard_shape(client, student):
    d = client.get(f"/api/dashboard/{student}").get_json()
    assert set(d) == {"user", "coursesOverview", "summary", "announcements", "recommended", "todos"}
    assert d["summary"]["activity"]  # the login was recorded
    assert len(d["todos"]) == 3  # defaults


def test_complete_module_updates_progress(client, student):
    course = client.get("/api/courses/1").get_json()
    mid = course["modules"][0]["id"]
    r = client.post("/api/courses/1/complete", json={"userId": student, "moduleId": mid})
    assert r.status_code == 200
    assert r.get_json()["courseProgress"]["progressPercent"] == 50
    # idempotent
    r = client.post("/api/courses/1/complete", json={"userId": student, "moduleId": mid})
    assert r.get_json()["courseProgress"]["progressPercent"] == 50
    d = client.get(f"/api/dashboard/{student}").get_json()
    assert d["summary"]["weeklyHours"] == 0.5


def test_complete_module_rejects_foreign_module(client, student):
    other_course_module = client.get("/api/courses/2").get_json()["modules"][0]["id"]
    r = client.post("/api/courses/1/complete", json={"userId": student, "moduleId": other_course_module})
    assert r.status_code == 400
    assert client.post("/api/courses/1/complete", json={"userId": student}).status_code == 400
    assert client.post("/api/courses/1/complete", json={"userId": student + 5, "moduleId": 101}).status_code == 403


def test_todos_roundtrip_and_validation(client, student):
    assert client.post(f"/api/todos/{student}", json={"todos": ["a", "b"]}).status_code == 200
    assert client.get(f"/api/dashboard/{student}").get_json()["todos"] == ["a", "b"]
    assert client.post(f"/api/todos/{student}", json={"todos": "nope"}).status_code == 400
    assert client.post(f"/api/todos/{student}", json={"todos": ["x"] * 51}).status_code == 400


def test_users_are_isolated(client, app):
    a = login(client)
    client.post(f"/api/todos/{a}", json={"todos": ["mine"]})
    other = app.test_client()
    b = login(other, "admin@example.com", "admin")
    assert other.post(f"/api/todos/{a}", json={"todos": ["hacked"]}).status_code == 403
    assert other.get(f"/api/dashboard/{b}").get_json()["todos"] != ["mine"]


def test_api_404_is_json(client):
    r = client.get("/api/does-not-exist")
    assert r.status_code == 404 and r.is_json


def test_index_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and b"<html" in r.data.lower()
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "camera=(self)" in r.headers["Permissions-Policy"]
