"""Hand the newest verified member session to worktwins-ai-agents on this server.

worktwins-ai-agents (a root service in /subjective/services/worktwins_ai_agents)
turns the company AI users' chats into WorkFootPrints all the time, but it may
submit them to the semantizer only with a person's Firebase ID token: the
semantizer checks that the person is a collaborator of the company. The server
keeps no long-lived credential for that. Instead, each time a member's request
passes :func:`auth.verify_firebase_identity`, the verified user id and ID token
are written to ``<data>/worktwins_ai_agents/session/session.json`` (mode 600),
and the service submits while that token is still valid (at most one hour).

Writing is best effort and never affects the request. Nothing is written unless
the folder exists (company_setup.sh creates it), and the file is replaced only
when the new token lasts at least ten minutes longer than the one already there,
so a busy server writes about once per token, not once per request.
``SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR`` moves the folder; ``off`` disables it.

:func:`service_status` reads the service's own ``status.json`` (one folder up,
rewritten every minute, no secrets) for ``GET /api/ai-agents/status``, which the
dashboard's infrastructure test calls with the member's sign-in.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIR = "/subjective/data/worktwins_ai_agents/session"
FILE_NAME = "session.json"
REFRESH_MARGIN_SECONDS = 600

_lock = threading.Lock()
_last_expiry = 0.0
log = logging.getLogger(__name__)


def session_dir() -> Path | None:
    value = os.environ.get("SUBJECTIVE_DEVAGENTS_AI_SESSION_DIR", DEFAULT_DIR).strip()
    if not value or value.lower() in {"0", "off", "none", "false"}:
        return None
    return Path(value)


def _reset() -> None:
    """Tests: forget the last written expiry."""
    global _last_expiry
    _last_expiry = 0.0


def hand_off(user_id: str, company: str, token: str, claims: dict) -> bool:
    """Write the session if it outlasts the stored one. True when written. Never raises."""
    try:
        return _hand_off(user_id, company, token, claims)
    except Exception as exc:  # noqa: BLE001 - authentication must not fail because of this
        log.debug("AI agents session hand-off skipped: %s", type(exc).__name__)
        return False


def _hand_off(user_id: str, company: str, token: str, claims: dict) -> bool:
    global _last_expiry
    try:
        expiry = float(claims.get("exp") or 0)
    except (TypeError, ValueError):
        return False
    if expiry <= time.time() or expiry < _last_expiry + REFRESH_MARGIN_SECONDS:
        return False
    folder = session_dir()
    if folder is None or not folder.is_dir():
        return False
    with _lock:
        if expiry < _last_expiry + REFRESH_MARGIN_SECONDS:
            return False
        target = folder / FILE_NAME
        try:
            stored = float(json.loads(target.read_text(encoding="utf-8")).get("expires_at") or 0)
        except (OSError, ValueError, AttributeError, TypeError):
            stored = 0.0
        if stored > time.time() and expiry < stored + REFRESH_MARGIN_SECONDS:
            _last_expiry = max(_last_expiry, stored)
            return False
        payload = {
            "user_id": user_id,
            "company_name": company,
            "firebase_project": str(claims.get("aud") or ""),
            "id_token": token,
            "expires_at": expiry,
            "written_at": datetime.now(timezone.utc).isoformat(),
        }
        fd, temp = tempfile.mkstemp(dir=str(folder), prefix=".session.", suffix=".tmp")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(temp, target)
        except OSError:
            try:
                os.unlink(temp)
            except OSError:
                pass
            return False
        _last_expiry = expiry
        return True


HEARTBEAT_SECONDS = 180
_STATUS_KEYS = ("service", "version", "started_at", "heartbeat_at", "company_id", "live_session", "ai_users",
                "ai_user_list", "processing", "pending", "submitted", "last_submission_at", "last_error")


def service_status() -> dict:
    """worktwins-ai-agents as the dashboard sees it: installed, running (fresh heartbeat), counts."""
    folder = session_dir()
    if folder is None:
        return {"installed": False, "running": False, "detail": "session hand-off is off"}
    data_dir = folder.parent
    if not folder.is_dir():
        return {"installed": False, "running": False, "detail": "worktwins-ai-agents is not installed"}
    try:
        data = json.loads((data_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"installed": True, "running": False, "detail": "no status yet"}
    if not isinstance(data, dict):
        return {"installed": True, "running": False, "detail": "unreadable status"}
    try:
        age = max(0.0, time.time() - float(data.get("heartbeat_epoch") or 0))
    except (TypeError, ValueError):
        age = float("inf")
    status = {key: data.get(key) for key in _STATUS_KEYS if key in data}
    return {"installed": True, "running": age <= HEARTBEAT_SECONDS,
            "heartbeat_age_seconds": None if age == float("inf") else int(age), "status": status}
