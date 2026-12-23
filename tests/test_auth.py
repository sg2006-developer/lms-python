from .conftest import login


def test_demo_login_and_me(client):
    uid = login(client)
    me = client.get("/api/auth/me").get_json()["user"]
    assert me["id"] == uid and me["role"] == "student"


def test_bad_credentials(client):
    assert client.post("/api/auth/login", json={"email": "student@example.com", "password": "nope"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "x"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": 5, "password": None}).status_code == 401


def test_signup_validation(client):
    ok = {"name": "Asha", "email": "asha@example.com", "password": "longenough"}
    assert client.post("/api/auth/signup", json={**ok, "email": "bad"}).status_code == 400
    assert client.post("/api/auth/signup", json={**ok, "password": "short"}).status_code == 400
    assert client.post("/api/auth/signup", json={"name": "x"}).status_code == 400
    r = client.post("/api/auth/signup", json=ok)
    assert r.status_code == 200
    assert client.post("/api/auth/signup", json={**ok, "email": "ASHA@example.com"}).status_code == 400


def test_signup_cannot_self_assign_admin(client):
    r = client.post(
        "/api/auth/signup", json={"name": "Eve", "email": "eve@x.io", "password": "password1", "role": "admin"}
    )
    assert r.get_json()["user"]["role"] == "student"


def test_logout_clears_session(client, student):
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401
    assert client.get(f"/api/dashboard/{student}").status_code == 401


def test_login_rate_limit(make_app):
    c = make_app(RATE_LIMIT_LOGIN_PER_MIN=3).test_client()
    codes = [c.post("/api/auth/login", json={"email": "a@b.c", "password": "x"}).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]


def test_forgot_does_not_enumerate(client):
    a = client.post("/api/auth/forgot", json={"email": "student@example.com"}).get_json()
    b = client.post("/api/auth/forgot", json={"email": "nobody@example.com"}).get_json()
    assert a == b


def test_demo_users_not_seeded_when_disabled(make_app):
    c = make_app(SEED_DEMO_USERS=False, SQLALCHEMY_DATABASE_URI="sqlite://").test_client()
    assert c.post("/api/auth/login", json={"email": "admin@example.com", "password": "admin"}).status_code == 401


def test_production_requires_secret(monkeypatch):
    import pytest

    from lms.config import load_config

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        load_config()
    monkeypatch.setenv("SECRET_KEY", "x" * 64)
    cfg = load_config()
    assert cfg["SESSION_COOKIE_SECURE"] is True and cfg["SEED_DEMO_USERS"] is False
