from fastapi.testclient import TestClient

from app.core.errors import NotFoundError
from app.main import create_app

KEY = {"X-API-Key": "test-key"}


def make_client():
    app = create_app()

    @app.get("/_not_found")
    def _nf():
        raise NotFoundError("nothing here")

    @app.get("/_boom")
    def _boom():
        raise RuntimeError("secret internal detail")

    return TestClient(app, raise_server_exceptions=False)


def test_health_needs_no_key():
    with make_client() as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/health/ready").status_code == 200


def test_key_required():
    with make_client() as c:
        assert c.post("/template/echo", json={"text": "hi"}).status_code == 401
        r = c.post("/template/echo", json={"text": "hi"}, headers=KEY)
        assert r.status_code == 200 and r.json() == {"text": "hi", "length": 2}


def test_bad_input_is_422():
    with make_client() as c:
        assert c.post("/template/echo", json={}, headers=KEY).status_code == 422


def test_app_error_maps_to_status():
    with make_client() as c:
        r = c.post("/template/echo", json={"text": "missing"}, headers=KEY)
        assert r.status_code == 404 and "requestId" in r.json()
        assert c.get("/_not_found").status_code == 404


def test_unexpected_error_hides_details_and_has_request_id():
    with make_client() as c:
        r = c.get("/_boom", headers={"X-Request-ID": "abc123"})
        assert r.status_code == 500
        assert "secret" not in r.text
        assert r.json()["requestId"] == "abc123" and r.headers["X-Request-ID"] == "abc123"
