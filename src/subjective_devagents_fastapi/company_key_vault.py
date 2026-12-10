"""The company's Key Vault, kept on the company's own server.

Secret values never leave this machine except to the company's own members (the
dashboard Key Vault page talks to this API directly) and to the runtime tools that
use them. Values are AES-256-GCM ciphertext in a local SQLite file. The key comes
from SUBJECTIVE_KEY_VAULT_KEY in the service's root-only environment file and is
removed from the environment at startup (agent shells share this service's UID).

The paths and payloads match the old central vault API, so the dashboard page is
unchanged apart from the address it calls. Only an active owner or admin of the
company may use it: the WorkTwins API answers that question for this server's
company, and it never sees a secret.
"""
from __future__ import annotations

import base64
import binascii
import ctypes
import json
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agent_workflow import workflow_api

KEY_VARIABLE = 'SUBJECTIVE_KEY_VAULT_KEY'
_PR_SET_DUMPABLE = 4
_KEY: bytes = b''
_LOCK = threading.Lock()
_SECRET_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]{0,126}$')
_TAG_KEY = re.compile(r'^[A-Za-z0-9_.-]{1,128}$')
_MAX_VALUE = 25000
_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"
_ACCESS_CACHE: dict[str, tuple[bool, float]] = {}
ACCESS_TTL = {True: 60.0, False: 15.0}


class VaultError(Exception):
    def __init__(self, status: int, error: str, detail: str = ''):
        super().__init__(detail or error)
        self.status = status
        self.error = error
        self.detail = detail


# --- key -------------------------------------------------------------------------------

def _parse_key(text: str) -> bytes:
    text = text.strip()
    if re.fullmatch(r'[0-9a-fA-F]{64}', text):
        return bytes.fromhex(text)
    try:
        raw = base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))
    except (binascii.Error, ValueError):
        return b''
    return raw if len(raw) == 32 else b''


def seal_key() -> None:
    """Take the key out of the environment and keep same-UID shells out of /proc/<pid>."""
    global _KEY
    key = _parse_key(os.environ.pop(KEY_VARIABLE, ''))
    if not key or sys.platform != 'linux':
        return
    try:
        if ctypes.CDLL(None).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) == 0:
            _KEY = key
    except (AttributeError, OSError):
        return


def configured() -> bool:
    return bool(_KEY) and bool(company_id())


def company_id() -> str:
    return os.environ.get('COORDINATION_COMPANY_ID', '').strip()


def _aead():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if not _KEY:
        raise VaultError(503, 'encryption_unavailable', 'The Key Vault is not set up on this server.')
    return AESGCM(_KEY)


def _encrypt(secret_id: str, version: int, value: str) -> str:
    nonce = os.urandom(12)
    sealed = _aead().encrypt(nonce, value.encode(), f'{secret_id}:{version}'.encode())
    return 'v1.' + base64.urlsafe_b64encode(nonce + sealed).decode()


def _decrypt(secret_id: str, version: int, stored: str) -> str:
    from cryptography.exceptions import InvalidTag
    if not stored.startswith('v1.'):
        raise VaultError(500, 'value_failed', 'The secret value could not be read.')
    raw = base64.urlsafe_b64decode(stored[3:])
    try:
        return _aead().decrypt(raw[:12], raw[12:], f'{secret_id}:{version}'.encode()).decode()
    except InvalidTag:
        raise VaultError(500, 'value_failed', 'The secret value could not be read.') from None


# --- storage ---------------------------------------------------------------------------

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS key_vault (
    vault_id TEXT PRIMARY KEY,
    company_id TEXT NOT NULL UNIQUE,
    vault_name TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at TEXT NOT NULL DEFAULT ({_NOW})
);
CREATE TABLE IF NOT EXISTS key_vault_secret (
    secret_id TEXT PRIMARY KEY,
    vault_id TEXT NOT NULL REFERENCES key_vault(vault_id) ON DELETE CASCADE,
    company_id TEXT NOT NULL,
    name TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    tags_json TEXT NOT NULL DEFAULT '{{}}',
    expires_at TEXT,
    not_before TEXT,
    current_version INTEGER NOT NULL DEFAULT 1,
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at TEXT NOT NULL DEFAULT ({_NOW}),
    deleted_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS key_vault_secret_live_name
    ON key_vault_secret(vault_id, name) WHERE deleted_at IS NULL;
CREATE TABLE IF NOT EXISTS key_vault_secret_version (
    version_id TEXT PRIMARY KEY,
    secret_id TEXT NOT NULL REFERENCES key_vault_secret(secret_id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    encrypted_value TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT ({_NOW}),
    UNIQUE (secret_id, version)
);
"""

_COLUMNS = ('secret_id, vault_id, company_id, name, content_type, enabled, tags_json, expires_at, '
            'not_before, current_version, created_by, updated_by, created_at, updated_at, deleted_at')


def database_path() -> Path:
    configured_path = os.environ.get('SUBJECTIVE_KEY_VAULT_DB', '').strip()
    if configured_path:
        return Path(configured_path)
    home = os.environ.get('SUBJECTIVE_CHAT_HOME') or str(Path.home() / '.subjective_chat')
    return Path(home).expanduser() / 'key_vault.sqlite3'


@contextmanager
def _connect():
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    if fresh:
        os.chmod(path, 0o600)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA foreign_keys = ON')
    try:
        connection.executescript(SCHEMA)
        yield connection
    finally:
        connection.close()


def _tags(raw: Any) -> dict[str, str]:
    try:
        parsed = json.loads(raw or '{}')
    except (TypeError, json.JSONDecodeError):
        return {}
    return {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}


def _public(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item['enabled'] = bool(item['enabled'])
    item['tags'] = _tags(item.pop('tags_json'))
    item['current_version'] = int(item['current_version'])
    return item


def _vault_name(company: str) -> str:
    slug = re.sub(r'[^a-z0-9-]', '', company.lower()).strip('-')[:20] or 'company'
    return f'kv-{slug}'[:24]


def _vault(db: sqlite3.Connection, company: str, user: str | None = None) -> dict[str, Any] | None:
    row = db.execute('SELECT * FROM key_vault WHERE company_id = ?', [company]).fetchone()
    if not row and user:
        db.execute('INSERT OR IGNORE INTO key_vault (vault_id, company_id, vault_name, created_by) VALUES (?, ?, ?, ?)',
                   [str(uuid.uuid4()), company, _vault_name(company), user])
        row = db.execute('SELECT * FROM key_vault WHERE company_id = ?', [company]).fetchone()
    if not row:
        return None
    vault = dict(row)
    vault['secret_count'] = db.execute(
        'SELECT COUNT(*) FROM key_vault_secret WHERE vault_id = ? AND deleted_at IS NULL',
        [vault['vault_id']]).fetchone()[0]
    return vault


def _secret(db: sqlite3.Connection, secret_id: str) -> dict[str, Any]:
    row = db.execute(f'SELECT {_COLUMNS} FROM key_vault_secret WHERE secret_id = ? AND company_id = ?',
                     [secret_id, company_id()]).fetchone()
    if not row:
        raise VaultError(404, 'secret_not_found')
    return _public(row)


def ensure_vault(user: str) -> dict[str, Any]:
    with _LOCK, _connect() as db:
        return _vault(db, company_id(), user)


def list_secrets(include_deleted: bool = False) -> list[dict[str, Any]]:
    deleted = '' if include_deleted else 'AND deleted_at IS NULL'
    with _connect() as db:
        rows = db.execute(f'SELECT {_COLUMNS} FROM key_vault_secret WHERE company_id = ? {deleted} '
                          'ORDER BY name COLLATE NOCASE', [company_id()]).fetchall()
    return [_public(row) for row in rows]


def get_secret(secret_id: str) -> dict[str, Any]:
    with _connect() as db:
        secret = _secret(db, secret_id)
        secret['versions'] = [dict(row) for row in db.execute(
            'SELECT version, created_by, created_at FROM key_vault_secret_version '
            'WHERE secret_id = ? ORDER BY version DESC', [secret_id]).fetchall()]
    return secret


def create_secret(user: str, body: 'SecretCreate') -> dict[str, Any]:
    secret_id = str(uuid.uuid4())
    encrypted = _encrypt(secret_id, 1, body.value)
    with _LOCK, _connect() as db:
        vault = _vault(db, company_id(), user)
        try:
            db.execute('BEGIN IMMEDIATE')
            db.execute(
                'INSERT INTO key_vault_secret (secret_id, vault_id, company_id, name, content_type, enabled, '
                'tags_json, expires_at, not_before, current_version, created_by, updated_by) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)',
                [secret_id, vault['vault_id'], company_id(), body.name, body.content_type, int(body.enabled),
                 json.dumps(body.tags, separators=(',', ':'), sort_keys=True), body.expires_at, body.not_before,
                 user, user])
            db.execute('INSERT INTO key_vault_secret_version (version_id, secret_id, version, encrypted_value, '
                       'created_by) VALUES (?, ?, 1, ?, ?)', [str(uuid.uuid4()), secret_id, encrypted, user])
            db.execute('COMMIT')
        except sqlite3.IntegrityError:
            db.execute('ROLLBACK')
            raise VaultError(400, 'duplicate_secret_name', 'This vault already has a secret with that name.') from None
        return _public(db.execute(f'SELECT {_COLUMNS} FROM key_vault_secret WHERE secret_id = ?',
                                  [secret_id]).fetchone())


def update_secret(user: str, secret_id: str, body: 'SecretUpdate') -> dict[str, Any]:
    fields = body.model_fields_set
    if not fields:
        raise VaultError(422, 'empty_update', 'Nothing to change.')
    with _LOCK, _connect() as db:
        current = _secret(db, secret_id)
        if current['deleted_at']:
            raise VaultError(404, 'secret_not_found')
        expires = body.expires_at if 'expires_at' in fields else current['expires_at']
        not_before = body.not_before if 'not_before' in fields else current['not_before']
        if expires and not_before and not_before > expires:
            raise VaultError(422, 'bad_activation', 'Activation must be before expiration.')
        sets, params = ['updated_by = ?', f'updated_at = {_NOW}'], [user]
        db.execute('BEGIN IMMEDIATE')
        if 'value' in fields and body.value is not None:
            version = current['current_version'] + 1
            db.execute('INSERT INTO key_vault_secret_version (version_id, secret_id, version, encrypted_value, '
                       'created_by) VALUES (?, ?, ?, ?, ?)',
                       [str(uuid.uuid4()), secret_id, version, _encrypt(secret_id, version, body.value), user])
            sets.append('current_version = ?')
            params.append(version)
        if 'content_type' in fields and body.content_type is not None:
            sets.append('content_type = ?')
            params.append(body.content_type)
        if 'enabled' in fields and body.enabled is not None:
            sets.append('enabled = ?')
            params.append(int(body.enabled))
        if 'expires_at' in fields:
            sets.append('expires_at = ?')
            params.append(body.expires_at)
        if 'not_before' in fields:
            sets.append('not_before = ?')
            params.append(body.not_before)
        if 'tags' in fields and body.tags is not None:
            sets.append('tags_json = ?')
            params.append(json.dumps(body.tags, separators=(',', ':'), sort_keys=True))
        db.execute(f'UPDATE key_vault_secret SET {", ".join(sets)} WHERE secret_id = ?', [*params, secret_id])
        db.execute('COMMIT')
        return _secret(db, secret_id)


def set_deleted(user: str, secret_id: str, deleted: bool) -> dict[str, Any]:
    with _LOCK, _connect() as db:
        current = _secret(db, secret_id)
        if bool(current['deleted_at']) == deleted:
            raise VaultError(404, 'secret_not_found')
        try:
            db.execute(f'UPDATE key_vault_secret SET deleted_at = {_NOW if deleted else "NULL"}, '
                       f'updated_at = {_NOW}, updated_by = ? WHERE secret_id = ?', [user, secret_id])
        except sqlite3.IntegrityError:
            raise VaultError(400, 'duplicate_secret_name',
                             'A live secret already uses this name. Purge one of them first.') from None
        return _secret(db, secret_id)


def purge_secret(secret_id: str) -> None:
    with _LOCK, _connect() as db:
        changed = db.execute('DELETE FROM key_vault_secret WHERE secret_id = ? AND company_id = ? '
                             'AND deleted_at IS NOT NULL', [secret_id, company_id()]).rowcount
    if not changed:
        raise VaultError(404, 'secret_not_deleted', 'Soft-delete the secret before purging it.')


def read_value(secret_id: str, version: int | None = None) -> dict[str, Any]:
    with _connect() as db:
        secret = _secret(db, secret_id)
        if secret['deleted_at']:
            raise VaultError(404, 'secret_not_found')
        wanted = int(version if version is not None else secret['current_version'])
        row = db.execute('SELECT encrypted_value FROM key_vault_secret_version WHERE secret_id = ? AND version = ?',
                         [secret_id, wanted]).fetchone()
    if not row:
        raise VaultError(404, 'version_not_found')
    return {'secret_id': secret_id, 'name': secret['name'], 'version': wanted,
            'value': _decrypt(secret_id, wanted, row[0]),
            'content_type': secret['content_type'], 'enabled': secret['enabled']}


def _active(secret: dict[str, Any], now: str) -> bool:
    return bool(secret['enabled'] and not secret['deleted_at']
                and (not secret['not_before'] or secret['not_before'] <= now)
                and (not secret['expires_at'] or now < secret['expires_at']))


def _now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def runtime_names() -> list[str]:
    now = _now()
    return [secret['name'] for secret in list_secrets() if _active(secret, now)]


def runtime_value(name: str) -> str | None:
    """The current value of an enabled, live credential, by name. None when unavailable."""
    now = _now()
    for secret in list_secrets():
        if secret['name'] == name and _active(secret, now):
            return read_value(secret['secret_id'])['value']
    return None


# --- who may use it --------------------------------------------------------------------

def may_use_vault(user_id: str) -> bool:
    """True when the WorkTwins API says this user is an active owner or admin of this company."""
    company = company_id()
    token = os.environ.get('SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN', '').strip()
    base = workflow_api()
    if not user_id or not company or not token or not base.startswith('https://'):
        return False
    cached = _ACCESS_CACHE.get(user_id)
    if cached and time.monotonic() - cached[1] < ACCESS_TTL[cached[0]]:
        return cached[0]
    try:
        with httpx.Client(timeout=10, follow_redirects=False, trust_env=False) as client:
            response = client.post(f'{base}/companies/{quote(company, safe="")}/key-vault-access',
                                   headers={'X-Workflow-Service-Token': token,
                                            'User-Agent': 'Mozilla/5.0 (Subjective vault runtime)'},
                                   json={'user': user_id})
        allowed = response.status_code == 200 and response.json().get('allowed') is True
    except (httpx.HTTPError, ValueError, AttributeError):
        return False    # not cached: a network failure is not an answer
    _ACCESS_CACHE[user_id] = (allowed, time.monotonic())
    return allowed


# --- HTTP API (same paths and payloads as the old central vault) ------------------------

def _utc(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _clean_tags(tags: dict[str, str]) -> dict[str, str]:
    if len(tags) > 15:
        raise ValueError('A secret accepts at most 15 tags.')
    cleaned = {}
    for key, raw in tags.items():
        name, value = key.strip(), raw.strip() if isinstance(raw, str) else ''
        if not _TAG_KEY.match(name) or len(value) > 256 or any(ch in value for ch in '\r\n'):
            raise ValueError("Tag keys use letters, numbers, '.', '_' or '-'. "
                             'Values are a single line up to 256 characters.')
        cleaned[name] = value
    return cleaned


class _Timed(BaseModel):
    @field_validator('expires_at', 'not_before', check_fields=False)
    @classmethod
    def check_time(cls, value):
        try:
            return _utc(value)
        except ValueError as exc:
            raise ValueError('Use an ISO-8601 timestamp.') from exc

    @field_validator('tags', check_fields=False)
    @classmethod
    def check_tags(cls, value):
        return None if value is None else _clean_tags(value)

    @field_validator('value', check_fields=False)
    @classmethod
    def check_value(cls, value):
        if value is not None and not value.strip():
            raise ValueError('Secret value is empty.')
        return value


class KeyVaultEnsure(BaseModel):
    model_config = ConfigDict(extra='forbid')
    company_id: str = Field(..., min_length=1, max_length=200)


class SecretCreate(_Timed):
    model_config = ConfigDict(extra='forbid')
    company_id: str = Field(..., min_length=1, max_length=200)
    name: str = Field(..., min_length=1, max_length=127)
    value: str = Field(..., min_length=1, max_length=_MAX_VALUE)
    content_type: str = Field(default='', max_length=255)
    enabled: bool = True
    expires_at: str | None = None
    not_before: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator('name')
    @classmethod
    def check_name(cls, value: str) -> str:
        value = value.strip()
        if not _SECRET_NAME.match(value):
            raise ValueError('Secret name must start with a letter or underscore and contain only letters, '
                             'numbers, underscores, dots, and hyphens.')
        return value


class SecretUpdate(_Timed):
    model_config = ConfigDict(extra='forbid')
    value: str | None = Field(default=None, min_length=1, max_length=_MAX_VALUE)
    content_type: str | None = Field(default=None, max_length=255)
    enabled: bool | None = None
    expires_at: str | None = None
    not_before: str | None = None
    tags: dict[str, str] | None = None


router = APIRouter(prefix='/api/company-key-vault')


def _member(request: Request, company: str | None = None) -> str:
    """The signed-in owner or admin of this server's company, or an HTTP error."""
    claims = getattr(request.state, 'devagents_claims', None) or {}
    user = claims.get('sub') or claims.get('user_id') or ''
    if not user:
        raise HTTPException(status_code=401, detail={'ok': False, 'error': 'sign_in_required'})
    if not configured():
        raise HTTPException(status_code=503, detail={'ok': False, 'error': 'encryption_unavailable',
                                                     'detail': 'The Key Vault is not set up on this server.'})
    if company is not None and company.strip() != company_id():
        raise HTTPException(status_code=404, detail={'ok': False, 'error': 'company_not_found',
                                                     'detail': 'This server holds another company\'s Key Vault.'})
    if not may_use_vault(user):
        raise HTTPException(status_code=403, detail={'ok': False, 'error': 'not_company_member',
                                                     'detail': 'Only a company owner or admin can open this key vault.'})
    return user


def _run(action, *args):
    try:
        return action(*args)
    except VaultError as error:
        raise HTTPException(status_code=error.status,
                            detail={'ok': False, 'error': error.error, **({'detail': error.detail} if error.detail else {})})


@router.post('')
def open_vault(body: KeyVaultEnsure, request: Request):
    return _run(ensure_vault, _member(request, body.company_id))


@router.get('/secrets')
def secrets(company_id: str, request: Request, include_deleted: bool = False):
    _member(request, company_id)
    return {'secrets': _run(list_secrets, include_deleted)}


@router.post('/secrets')
def create(body: SecretCreate, request: Request):
    user = _member(request, body.company_id)
    if body.expires_at and body.not_before and body.not_before > body.expires_at:
        raise HTTPException(status_code=422, detail={'ok': False, 'error': 'bad_activation',
                                                     'detail': 'Activation must be before expiration.'})
    return _run(create_secret, user, body)


@router.get('/secrets/{secret_id}/value')
def value(secret_id: str, request: Request, response: Response, version: int | None = None):
    _member(request)
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Pragma'] = 'no-cache'
    if version is not None and version < 1:
        raise HTTPException(status_code=404, detail={'ok': False, 'error': 'version_not_found'})
    return _run(read_value, secret_id, version)


@router.get('/secrets/{secret_id}')
def detail(secret_id: str, request: Request):
    _member(request)
    return _run(get_secret, secret_id)


@router.patch('/secrets/{secret_id}')
def update(secret_id: str, body: SecretUpdate, request: Request):
    return _run(update_secret, _member(request), secret_id, body)


@router.delete('/secrets/{secret_id}')
def delete(secret_id: str, request: Request):
    _run(set_deleted, _member(request), secret_id, True)
    return {'ok': True}


@router.post('/secrets/{secret_id}/recover')
def recover(secret_id: str, request: Request):
    return _run(set_deleted, _member(request), secret_id, False)


@router.delete('/secrets/{secret_id}/purge')
def purge(secret_id: str, request: Request):
    _member(request)
    _run(purge_secret, secret_id)
    return {'ok': True}
