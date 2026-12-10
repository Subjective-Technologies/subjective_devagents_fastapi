"""The company Key Vault API served by the company's own DevAgents (the dashboard page calls it)."""
from __future__ import annotations

import pytest

from subjective_devagents_fastapi import auth
from subjective_devagents_fastapi import company_key_vault as vault

COMPANY = "company-api-suite"
TOKEN = "github_pat_api_suite_fixture_0123"


@pytest.fixture
def signed_in(client, monkeypatch, tmp_path):
    """The real app and auth gate, with a Firebase identity and a vault key on this server."""
    user = {"sub": "owner-user"}
    monkeypatch.setenv("COORDINATION_COMPANY_ID", COMPANY)
    monkeypatch.setenv("SUBJECTIVE_KEY_VAULT_DB", str(tmp_path / "vault.sqlite3"))
    monkeypatch.setattr(vault, "_KEY", bytes(range(32)))
    monkeypatch.setattr(vault, "may_use_vault", lambda user_id: user_id == "owner-user")
    monkeypatch.setattr(auth, "authenticate_headers", lambda *_args, **_kw: dict(user))
    return client, user


def test_owner_manages_secrets_through_the_app(signed_in):
    client, _ = signed_in
    assert client.post("/api/company-key-vault", json={"company_id": COMPANY}).json()["secret_count"] == 0
    created = client.post("/api/company-key-vault/secrets", json={
        "company_id": COMPANY, "name": "GITHUB_TOKEN", "value": TOKEN}).json()
    secret = created["secret_id"]
    listed = client.get("/api/company-key-vault/secrets?company_id=" + COMPANY).json()["secrets"]
    assert [item["name"] for item in listed] == ["GITHUB_TOKEN"]
    assert client.get("/api/company-key-vault/secrets/" + secret).json()["versions"][0]["version"] == 1
    assert client.patch("/api/company-key-vault/secrets/" + secret, json={"value": TOKEN + "2"}).json()[
        "current_version"] == 2
    value = client.get("/api/company-key-vault/secrets/" + secret + "/value")
    assert value.json()["value"] == TOKEN + "2"
    assert client.delete("/api/company-key-vault/secrets/" + secret).json() == {"ok": True}
    assert client.delete("/api/company-key-vault/secrets/" + secret + "/purge").json() == {"ok": True}


def test_other_people_and_unsigned_callers_are_refused(signed_in):
    client, user = signed_in
    user["sub"] = "plain-member"
    refused = client.get("/api/company-key-vault/secrets?company_id=" + COMPANY)
    assert refused.status_code == 403
    assert refused.json()["detail"]["error"] == "not_company_member"
    user.clear()
    user["credential"] = "static"          # the automation secret is not a person
    assert client.post("/api/company-key-vault", json={"company_id": COMPANY}).status_code == 401


def test_unknown_secrets_are_not_found(signed_in):
    client, _ = signed_in
    for method, path in (
        ("GET", "/api/company-key-vault/secrets/missing"),
        ("GET", "/api/company-key-vault/secrets/missing/value"),
        ("PATCH", "/api/company-key-vault/secrets/missing"),
        ("DELETE", "/api/company-key-vault/secrets/missing"),
        ("POST", "/api/company-key-vault/secrets/missing/recover"),
        ("DELETE", "/api/company-key-vault/secrets/missing/purge"),
    ):
        body = {"json": {"enabled": False}} if method == "PATCH" else {}
        assert client.request(method, path, **body).status_code == 404, path
