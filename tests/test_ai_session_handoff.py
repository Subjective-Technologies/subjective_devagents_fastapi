"""The verified member session reaches worktwins-ai-agents, once per token, never breaking auth."""
import json
import stat
import sys
import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from subjective_devagents_fastapi import ai_session_handoff, auth, firebase_auth  # noqa: E402

COMPANY = 'acme'
USER = 'firebase-user'


@pytest.fixture
def folder(tmp_path, monkeypatch):
    target = tmp_path / 'session'
    target.mkdir(mode=0o700)
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR', str(target))
    ai_session_handoff._reset()
    yield target
    ai_session_handoff._reset()


@pytest.fixture
def issue(monkeypatch):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv('FIREBASE_PROJECT_ID', 'firebase-test-project')
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_COMPANY_NAME', COMPANY)
    monkeypatch.setattr(firebase_auth, '_signing_key_for', lambda token: private.public_key())

    def make(lifetime=3600, sub=USER):
        now = int(time.time())
        claims = dict(sub=sub, email='user@example.com', email_verified=True,
                      aud=firebase_auth.firebase_project_id(), iss=firebase_auth.issuer(),
                      iat=now, auth_time=now, exp=now + lifetime)
        return jwt.encode(claims, private, algorithm='RS256', headers={'kid': 'test-key'})
    return make


def read(folder):
    return json.loads((folder / 'session.json').read_text())


def test_a_verified_member_request_hands_off_its_session(folder, issue):
    token = issue()
    auth.verify_firebase_identity(USER, COMPANY, token)
    data = read(folder)
    assert data['user_id'] == USER and data['company_name'] == COMPANY
    assert data['id_token'] == token and data['firebase_project'] == 'firebase-test-project'
    assert data['expires_at'] > time.time() + 3000
    assert stat.S_IMODE((folder / 'session.json').stat().st_mode) == 0o600
    assert not [p for p in folder.iterdir() if p.name.endswith('.tmp')]


def test_written_again_only_for_a_token_that_lasts_ten_minutes_longer(folder, issue):
    first = issue(lifetime=3600)
    auth.verify_firebase_identity(USER, COMPANY, first)
    auth.verify_firebase_identity(USER, COMPANY, issue(lifetime=3700))   # barely longer
    assert read(folder)['id_token'] == first
    longer = issue(lifetime=3600 + 700)
    auth.verify_firebase_identity(USER, COMPANY, longer)
    assert read(folder)['id_token'] == longer


def test_a_longer_session_already_on_disk_is_kept(folder, issue):
    (folder / 'session.json').write_text(json.dumps({'id_token': 'kept', 'expires_at': time.time() + 3500}))
    auth.verify_firebase_identity(USER, COMPANY, issue(lifetime=3600))
    assert read(folder)['id_token'] == 'kept'


def test_an_expired_session_on_disk_is_replaced(folder, issue):
    (folder / 'session.json').write_text(json.dumps({'id_token': 'old', 'expires_at': time.time() - 5}))
    token = issue()
    auth.verify_firebase_identity(USER, COMPANY, token)
    assert read(folder)['id_token'] == token


def test_rejected_requests_hand_off_nothing(folder, issue):
    with pytest.raises(auth.AuthFailure):
        auth.verify_firebase_identity('someone-else', COMPANY, issue())
    with pytest.raises(auth.AuthFailure):
        auth.verify_firebase_identity(USER, 'other-company', issue())
    assert not (folder / 'session.json').exists()


def test_no_folder_or_disabled_writes_nothing_and_auth_still_passes(tmp_path, monkeypatch, issue):
    ai_session_handoff._reset()
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR', str(tmp_path / 'missing'))
    assert auth.verify_firebase_identity(USER, COMPANY, issue())['sub'] == USER
    assert not (tmp_path / 'missing').exists()
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR', 'off')
    assert ai_session_handoff.session_dir() is None


def test_a_write_failure_never_breaks_authentication(folder, issue, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(ai_session_handoff.tempfile, 'mkstemp', broken)
    assert auth.verify_firebase_identity(USER, COMPANY, issue())['sub'] == USER
    assert not (folder / 'session.json').exists()


def test_service_status_reports_installed_running_and_counts(folder):
    assert ai_session_handoff.service_status() == {"installed": True, "running": False, "detail": "no status yet"}
    (folder.parent / 'status.json').write_text(json.dumps({
        'service': 'worktwins-ai-agents', 'heartbeat_epoch': time.time() - 30, 'company_id': 'company_acme1',
        'ai_users': 61, 'pending': 0, 'submitted': 5, 'live_session': {'live': True, 'expires_at': 'x'},
        'id_token': 'never-copied'}))
    status = ai_session_handoff.service_status()
    assert status['installed'] is True and status['running'] is True and 25 <= status['heartbeat_age_seconds'] <= 40
    assert status['status']['submitted'] == 5 and 'id_token' not in status['status']
    (folder.parent / 'status.json').write_text(json.dumps({'heartbeat_epoch': time.time() - 600}))
    assert ai_session_handoff.service_status()['running'] is False


def test_service_status_when_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR', str(tmp_path / 'missing' / 'session'))
    assert ai_session_handoff.service_status()['installed'] is False
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR', 'off')
    assert ai_session_handoff.service_status()['installed'] is False


def test_status_endpoint_needs_the_signed_identity(folder, issue, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from subjective_devagents_fastapi import app as app_module
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_AUTH_MODE', 'owner')
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_API_TOKEN', 'legacy-secret-must-not-bypass')
    monkeypatch.setenv('SUBJECTIVE_CHAT_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_CLIENT_ROOT', str(tmp_path / 'client'))
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_D1_SYNC', '0')
    monkeypatch.setenv('SUBJECTIVE_CHAT_HISTORY_REFRESH_MS', '0')
    monkeypatch.delenv('SUBJECTIVE_CHAT_IRC', raising=False)
    (folder.parent / 'status.json').write_text(json.dumps({'heartbeat_epoch': time.time(), 'ai_users': 3}))
    with TestClient(app_module.app) as client:
        assert client.get('/api/ai-agents/status').status_code == 401
        token = issue()
        reply = client.get('/api/ai-agents/status',
                           headers={'Authorization': 'Bearer ' + token, 'X-User-Id': USER, 'X-Company-Name': COMPANY})
    assert reply.status_code == 200 and reply.json()['running'] is True and reply.json()['status']['ai_users'] == 3
    assert read(folder)['id_token'] == token     # the signed call also handed the session over
