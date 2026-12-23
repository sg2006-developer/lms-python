import base64

import cv2
import numpy as np
import pytest

from lms import create_app
from lms.ratelimit import limiter
from lms.services.focus import FocusService
from lms.services.rag import RAGUnavailable


class FakeRAG:
    def __init__(self, fail=False):
        self.fail = fail
        self.questions = []

    def answer(self, q):
        self.questions.append(q)
        if self.fail:
            raise RAGUnavailable("ollama down")
        return {
            "answer": "See video 18 at 5:42.",
            "sources": [
                {
                    "title": "CSS Box Model",
                    "number": "18",
                    "start": 342.9,
                    "end": 346.9,
                    "snippet": "padding",
                    "score": 0.64,
                    "video_link": None,
                }
            ],
            "degraded": False,
        }

    def status(self):
        return {"mode": "fake", "ready": not self.fail}


class FakeBackend:
    """Stands in for the OpenCV/MediaPipe detectors: bright frame == face with open eyes."""

    name = "fake"

    def process(self, frame):
        mean = float(frame.mean())
        if mean < 20:
            return False, "No face detected"
        if mean < 100:
            return False, "Eyes closed"
        return True, "Focused"

    def face_box(self, frame):
        return (10, 10, 50, 50), None


def frame_data_url(value: int) -> str:
    img = np.full((120, 160, 3), value, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@pytest.fixture
def focus_service(monkeypatch):
    svc = FocusService({"FOCUS_ENABLED": True, "FOCUS_BACKEND": "haar"})
    monkeypatch.setattr(svc, "_new_backend", lambda: FakeBackend())
    svc.backend_name = "fake"
    return svc


@pytest.fixture
def make_app(tmp_path, focus_service):
    def _make(rag=None, focus=None, **overrides):
        limiter.reset()
        cfg = {
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path}/test.db",
            "SESSION_COOKIE_SECURE": False,
            "SEED_DEMO_USERS": True,
            "EMBEDDINGS_FILE": str(tmp_path / "missing.joblib"),
        }
        cfg.update(overrides)
        return create_app(cfg, rag=rag or FakeRAG(), focus=focus or focus_service)

    return _make


@pytest.fixture
def app(make_app):
    return make_app()


@pytest.fixture
def client(app):
    return app.test_client()


def login(client, email="student@example.com", password="password"):
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["user"]["id"]


@pytest.fixture
def student(client):
    return login(client)
