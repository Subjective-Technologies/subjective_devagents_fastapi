"""FastAPI adapter over ChatCore — the backend half of Subjective DevAgents.

Replaces clients/desktop/subjective_devagents/src/webServer.js. Route paths, request
bodies, response shapes and the WebSocket event stream are identical to that server, so
the existing browser UI (clients/desktop/subjective_devagents/web + src renderer) runs
against this unchanged.

Blocking work (CLI subprocesses, pty sessions, history scans) runs in a thread pool via
asyncio.to_thread so one long agent turn never stalls the event loop.

Run locally:

    uvicorn subjective_devagents_fastapi.app:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import asyncio
import hashlib
import base64
import json
import mimetypes
import os
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from . import auth, shell_exec, ssh_terminal
from .deployment import source_fingerprint
from .chat_core import ChatCore
from .llm_service import provider_label, tail_conversation_for_client
from .system_users import is_valid_username, list_system_users
from .language_models.api import router as language_model_router
from .schedulers.api import router as scheduler_router

# Bumped by hand when shipping web UI layout/composer fixes. Also stamped at serve time
# with the live git SHA so View Source proves which build the browser loaded.
WEB_UI_RELEASE = "20260921e"

MAX_BODY_BYTES = 32 * 1024 * 1024  # room for a handful of base64 image/file attachments

# Who may embed this app in an iframe. The dashboard's ST_BACKEND -> My Agents page frames
# it from a different origin, while a zone-wide Cloudflare rule stamps
# `X-Frame-Options: SAMEORIGIN` onto every HTML response in subjectivetechnologies.com —
# which alone forbids that. CSP frame-ancestors takes precedence over X-Frame-Options in
# any browser that supports it, and it is ignored when delivered via <meta http-equiv>,
# so it has to be this header.
FRAME_ANCESTORS = (
    "frame-ancestors 'self' https://dashboard.subjectivetechnologies.com https://dashboard.worktwins.com"
)

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


def default_log(level: str, message: str, details: dict | None = None) -> None:
    stamp = datetime.now(timezone.utc).isoformat()
    detail_text = json.dumps(details, default=str) if details else ""
    print(f"{stamp} [{level}] {message} {detail_text}", flush=True)


def _client_root() -> Path:
    """Where the browser UI files live.

    Defaults to the DevAgents client next to this repo's services/ directory; override
    with SUBJECTIVE_DEVAGENTS_CLIENT_ROOT when the frontend is deployed elsewhere.
    """
    override = os.environ.get("SUBJECTIVE_DEVAGENTS_CLIENT_ROOT")
    if override:
        return Path(override).resolve()
    return (Path(__file__).resolve().parents[3] / ".." / "clients" / "desktop" / "subjective_devagents").resolve()


def resolve_git_revision(root: Path) -> str:
    """HEAD plus a -dirty suffix when the working tree has local edits."""
    sha = "nogit"
    try:
        sha = (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout.strip()
            or "nogit"
        )
    except (OSError, subprocess.SubprocessError):
        pass  # bare checkout / no git — keep fallback
    dirty = ""
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if status:
            dirty = "-dirty"
    except (OSError, subprocess.SubprocessError):
        pass
    return f"{sha}{dirty}"


def resolve_deploy_version(root: Path) -> str:
    return f"{WEB_UI_RELEASE}+{resolve_git_revision(root)}"


def deploy_stamp_comment() -> str:
    """HTML comment curl can grep: frontend and backend git SHAs, no auth needed.

    /api/version is gated, so an operator checking a live deploy with curl must
    be able to read the same commit ids from a public HTML response.
    """
    served = datetime.now(timezone.utc).isoformat()
    return (
        f"<!-- devagents-deploy version={state.deploy_version} "
        f"backend={state.backend_version} instance={state.instance_id} served={served} -->"
    )


class EventHub:
    """Fans ChatCore's event stream out to every connected browser tab.

    ChatCore emits from worker threads; each socket owns a bounded queue drained by its
    own task, so a slow tab can never block an agent turn.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.queues: set[asyncio.Queue] = set()

    def register(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self.queues.add(queue)
        return queue

    def unregister(self, queue: asyncio.Queue) -> None:
        self.queues.discard(queue)

    def publish(self, event: dict) -> None:
        """Thread-safe: called from ChatCore's threads, not the event loop."""
        try:
            self.loop.call_soon_threadsafe(self._publish_now, event)
        except RuntimeError:
            pass  # loop already closed during shutdown

    def _publish_now(self, event: dict) -> None:
        for queue in list(self.queues):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                self.queues.discard(queue)


class AppState:
    def __init__(self):
        self.core: ChatCore | None = None
        self.hub: EventHub | None = None
        self.client_root: Path = _client_root()
        self.deploy_version: str = WEB_UI_RELEASE
        self.backend_version: str = WEB_UI_RELEASE
        self.frontend_fingerprint = ""
        self.backend_fingerprint = ""
        # deploy_version is a git SHA and only changes on a commit — this process restarts
        # far more often than it commits (a plain reload of an uncommitted edit), so it is
        # the wrong signal for "does an open tab need to reload". A fresh id every startup
        # catches that case too.
        self.instance_id: str = str(uuid.uuid4())
        self.history_refreshing = False
        self._refresh_lock = asyncio.Lock()
        self.d1_last_sync: dict | None = None

    async def refresh_history(self, reason: str) -> dict:
        """Shared by the startup/interval refresh and the manual refresh API so a button
        click cannot stack a second LocalChats pipeline on top of an in-flight run."""
        if self.history_refreshing:
            return {"ok": True, "deferred": True, "status": "busy"}
        async with self._refresh_lock:
            self.history_refreshing = True
            core = self.core
            try:
                started = time.time()
                result = await asyncio.to_thread(core.llm_service.refresh_history)
                if result.get("status") == "deferred":
                    default_log("info", "Local chat history refresh deferred", {"reason": reason})
                    return {"ok": True, "deferred": True, "status": "deferred"}
                if not result.get("success"):
                    default_log("error", "Local chat history pipeline failed", {
                        "reason": reason, "status": result.get("status"), "error": result.get("error"),
                        "ms": int((time.time() - started) * 1000),
                    })
                    return {"ok": False, "status": result.get("status"), "error": result.get("error") or "History refresh failed."}
                count = core.llm_service.count_conversations()
                default_log("info", "Local chat history refreshed", {
                    "reason": reason, "count": count, "ms": int((time.time() - started) * 1000),
                })
                core.broadcast("llm-history-refreshed", {"count": count})
                d1_result = await asyncio.to_thread(self._sync_d1, reason)
                return {"ok": True, "count": count, "d1": d1_result}
            except Exception as error:  # noqa: BLE001
                default_log("error", "Local chat history pipeline crashed", {"reason": reason, "message": str(error)})
                return {"ok": False, "error": str(error)}
            finally:
                self.history_refreshing = False

    def _sync_d1(self, reason: str, conversations: list[dict] | None = None) -> dict:
        """Best-effort replica. Local JSON stays the live store if D1 is down."""
        from .d1_client import D1Client, D1Error, d1_sync_enabled
        from .d1_sync import conversations_for_sync, sync_conversations

        if not d1_sync_enabled():
            result = {"ok": True, "skipped": True, "reason": "disabled_or_no_credentials"}
            self.d1_last_sync = result
            return result
        if self.core is None:
            return {"ok": False, "error": "ChatCore is not initialized."}
        started = time.time()
        try:
            if conversations is None:
                conversations = conversations_for_sync(self.core.llm_service)
            default_log("info", "D1 conversation sync start", {"reason": reason, "conversations": len(conversations)})
            stats = sync_conversations(D1Client(), conversations)
            stats.update({"ok": stats.get("failed", 0) == 0, "reason": reason, "ms": int((time.time() - started) * 1000)})
            default_log("error" if stats.get("failed") else "info", "D1 conversation sync done", stats)
            self.d1_last_sync = stats
            return stats
        except D1Error as error:
            result = {"ok": False, "error": str(error)[:400], "reason": reason}
            default_log("error", "D1 conversation sync failed", result)
            self.d1_last_sync = result
            return result
        except Exception as error:  # noqa: BLE001
            result = {"ok": False, "error": str(error)[:400], "reason": reason}
            default_log("error", "D1 conversation sync crashed", result)
            self.d1_last_sync = result
            return result


state = AppState()


@asynccontextmanager
async def lifespan(application: FastAPI):
    from .company_key_vault import seal_key
    seal_key()
    application.state.language_model = None
    loop = asyncio.get_running_loop()
    state.hub = EventHub(loop)
    state.client_root = _client_root()
    state.deploy_version = resolve_deploy_version(state.client_root)
    # The UI can live in a different repository. Its SHA cannot identify this API.
    state.backend_version = resolve_deploy_version(Path(__file__).resolve().parents[2])
    state.frontend_fingerprint = source_fingerprint(state.client_root, ("src", "web"))
    state.backend_fingerprint = source_fingerprint(Path(__file__).resolve().parents[2], ("src",))
    state.instance_id = str(uuid.uuid4())
    core = ChatCore(
        root=str(state.client_root),
        log=default_log,
        emit=lambda event: state.hub.publish(event),
    )
    core.load_settings()
    state.core = core

    # Every "Continue as..." session's pty output is broadcast to whichever tab opened its
    # terminal panel, the moment a login is actually needed.
    original_emit = core._emit

    def emit(event: dict) -> None:
        if event.get("type") == "switchuser-terminal-needed":
            core.attach_su_viewer_broadcast(event.get("username"))
        original_emit(event)

    core._emit = emit

    # This service can read every conversation, list OS accounts and start an agent turn,
    # and it is reachable from the public internet. Say so on every boot when it is open.
    if not auth.auth_enabled():
        default_log("error", "Development authentication mode: anonymous API access enabled.", {})
    else:
        default_log("info", "API authentication enabled", {"mode": auth.auth_mode(), "protects": list(auth.PROTECTED_PREFIXES)})

    default_log("info", "Subjective DevAgents FastAPI starting", {
        "appHome": core.application_home,
        "clientRoot": str(state.client_root),
        "deployVersion": state.deploy_version,
        "webUiRelease": WEB_UI_RELEASE,
    })

    default_log("info", "LanguageModel backend selected", {"datasourceExecution": False})

    # My Agents is the LLM UI. IRC is optional and the default host is often down;
    # reconnect storms painted the status bar as errors on every send.
    if os.environ.get("SUBJECTIVE_CHAT_IRC") == "1":
        await asyncio.to_thread(core.connect_irc)
    else:
        default_log("info", "IRC skipped (set SUBJECTIVE_CHAT_IRC=1 to enable)")

    # Serve whatever the manifest already has right away (no blank sidebar), then run the
    # history pipeline. It is incremental — newest-first, skipping fingerprinted unchanged
    # files — and re-runs on a timer so chats written while the server is up appear
    # without a restart.
    core.broadcast("llm-history-refreshed", {"count": core.llm_service.count_conversations()})
    refresh_every_ms = int(os.environ.get("SUBJECTIVE_CHAT_HISTORY_REFRESH_MS") or 10 * 60 * 1000)

    async def refresh_loop() -> None:
        await state.refresh_history("startup")
        if refresh_every_ms <= 0:
            return
        while True:
            await asyncio.sleep(refresh_every_ms / 1000)
            await state.refresh_history("interval")

    # Both API surfaces share one durable execution engine.
    application.state.language_model = core.llm_service.backend.model
    async def completion_loop():
        from .collaboration import replay_completions
        while True:
            try:
                await asyncio.to_thread(replay_completions, core.llm_service.backend.model.store)
            except Exception:
                default_log('error', 'Collaboration result replay failed', {})
            await asyncio.sleep(1)
    completion_task = asyncio.create_task(completion_loop())
    pickup_task = None
    if os.environ.get('COORDINATION_DISPATCH_PICKUP') == '1':
        from .collaboration import poll_pending_dispatches
        pickup_task = asyncio.create_task(poll_pending_dispatches(core.llm_service))
    refresh_task = asyncio.create_task(refresh_loop())
    try:
        yield
    finally:
        completion_task.cancel()
        refresh_task.cancel()
        if pickup_task is not None:
            pickup_task.cancel()
            await asyncio.gather(pickup_task, return_exceptions=True)
        default_log("info", "Shutting down")
        await asyncio.to_thread(core.shutdown)
        application.state.language_model = None


app = FastAPI(title="Subjective DevAgents", lifespan=lifespan)
app.include_router(language_model_router)
app.include_router(scheduler_router)
from .company_key_vault import router as company_key_vault_router  # noqa: E402
app.include_router(company_key_vault_router)

def _serve_ui() -> bool:
    """False on the Hetzner API host. Set SUBJECTIVE_DEVAGENTS_SERVE_UI=1 to ship HTML too."""
    return os.environ.get("SUBJECTIVE_DEVAGENTS_SERVE_UI", "1").strip().lower() in {"1", "true", "yes"}


def _web_ui_url() -> str:
    return (os.environ.get("SUBJECTIVE_DEVAGENTS_WEB_URL") or "https://devagents.subjectivetechnologies.com/").rstrip("/") + "/"


@app.middleware("http")
async def require_api_token(request: Request, call_next):
    """Reject unauthenticated callers before any handler runs.

    Registered after the version middleware below, which means it runs *first* — an
    unauthenticated request must not reach a handler that reads conversations or starts a
    turn. Static UI files stay public: they are an empty shell without the API.
    """
    if request.url.path in {'/api/collaboration/schedulers/plan', '/api/collaboration/schedulers/catalog'}:
        from .schedulers.api import authorized
        if request.method != 'POST':
            return JSONResponse(status_code=405, content={'error': 'method_not_allowed'})
        content = bytearray()
        async for chunk in request.stream():
            content.extend(chunk)
            if len(content) > 24000:
                return JSONResponse(status_code=413, content={'error': 'scheduler_request_too_large'})
        if not await asyncio.to_thread(authorized, request.headers.get('X-Scheduler-Token', ''),
                                       request.headers.get('Authorization', '')):
            return JSONResponse(status_code=401, content={'error': 'scheduler_auth_required'})
        request._body = bytes(content)
        return await call_next(request)
    if request.url.path == '/api/collaboration/execute' and request.method == 'POST':
        length = request.headers.get('Content-Length', '')
        if not length.isdigit() or int(length) > 2048:
            return JSONResponse(status_code=413, content={'ok': False, 'error': 'invalid_runtime_wake'})
        content = bytearray()
        async for chunk in request.stream():
            content.extend(chunk)
            if len(content) > 2048:
                return JSONResponse(status_code=413, content={'ok': False, 'error': 'invalid_runtime_wake'})
        request._body = bytes(content)
        # This endpoint accepts bounded wake references; its handler retrieves the approved task through existing service authentication.
        return await call_next(request)
    if auth.is_workflow_read_path(request.url.path):
        # Read-only prompt access for agents: its own token, GET only.
        if request.method != "GET" or not auth.workflow_token_is_valid(request.headers):
            return JSONResponse(status_code=401, content={"ok": False, "error": "A workflow read token is required."})
        return await call_next(request)
    if auth.path_requires_token(request.url.path):
        try:
            claims = await asyncio.to_thread(auth.authenticate_headers, request.headers)
        except auth.AuthFailure as failure:
            headers = {"WWW-Authenticate": "Bearer"} if failure.status == 401 else {}
            return JSONResponse(
                status_code=failure.status,
                content={"ok": False, "error": failure.message},
                headers=headers,
            )
        request.state.devagents_claims = claims
    return await call_next(request)


@app.middleware("http")
async def add_version_and_no_store(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-DevAgents-Version", state.deploy_version)
    response.headers.setdefault("X-DevAgents-Backend-Version", state.backend_version)
    response.headers["X-DevAgents-Frontend-Source"] = state.frontend_fingerprint
    response.headers["X-DevAgents-Backend-Source"] = state.backend_fingerprint
    if request.url.path.startswith("/api/"):
        # Without this a plain reload can serve a stale cached GET
        # /api/llm/conversations (e.g. a chat name from before a rename).
        response.headers["Cache-Control"] = "no-store"
    return response


# CORS must wrap authentication: preflight needs no credential, and 401s need CORS headers.
# The UI may be served from this process or hosted separately; allow both.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in (os.environ.get("SUBJECTIVE_DEVAGENTS_CORS_ORIGINS") or "*").split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)



def core() -> ChatCore:
    if state.core is None:
        raise RuntimeError("ChatCore is not initialized.")
    return state.core


# --- API routes (1:1 with webServer.js) ------------------------------------------------


@app.get("/healthz")
async def healthz() -> dict:
    """Liveness only - deliberately says nothing about conversations, users or the host."""
    return {"ok": True}


@app.get("/api/auth/config")
async def api_auth_config() -> dict:
    return auth.public_client_config()


@app.get("/api/auth/session")
async def api_auth_session() -> dict:
    return {"ok": True}


@app.get("/api/version")
async def api_version() -> dict:
    return {
        "ok": True,
        "release": WEB_UI_RELEASE,
        "version": state.deploy_version,
        "backendVersion": state.backend_version,
        "frontendSource": state.frontend_fingerprint,
        "backendSource": state.backend_fingerprint,
        "instanceId": state.instance_id,
        "servedAt": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/config")
async def api_config() -> dict:
    return core().public_config()


@app.post("/api/save-config")
async def api_save_config(body: dict = Body(default={})) -> dict:
    connection = body.get("active") or body or {}
    await asyncio.to_thread(core().apply_connection_and_reconnect, connection, body.get("saveBookmark") is not False)
    return {"ok": True, "config": core().public_config()}


@app.post("/api/connect")
async def api_connect() -> dict:
    await asyncio.to_thread(core().reconnect_now)
    return {"ok": True}


@app.post("/api/disconnect")
async def api_disconnect() -> dict:
    await asyncio.to_thread(core().disconnect_irc, True)
    return {"ok": True}


@app.post("/api/send-message")
async def api_send_message(body: dict = Body(default={})) -> dict:
    instance = core()
    target = body.get("target") or instance.config["channel"]
    clean = " ".join(str(body.get("text") or "").split())
    if not clean:
        return {"ok": False}
    if instance.write_irc(f"PRIVMSG {target} :{clean}"):
        instance.broadcast("message", {
            "target": target,
            "from": instance.current_nick,
            "text": clean,
            "mine": True,
            "time": time.time() * 1000,
            "private": not str(target).startswith("#"),
        })
        return {"ok": True}
    return {"ok": False}


@app.post("/api/execute-command")
async def api_execute_command(body: dict = Body(default={})) -> dict:
    instance = core()
    target = body.get("target") or instance.config["channel"]
    result = await asyncio.to_thread(instance.execute_slash_command, body.get("command") or "", target)
    return {"ok": bool(result.get("ok")), "focusTarget": result.get("focusTarget") or ""}


@app.get("/api/llm/conversations")
async def api_llm_conversations(limit: int = Query(default=200), q: str = Query(default="")) -> dict:
    try:
        capped = min(500, max(1, int(limit or 200)))
    except (TypeError, ValueError):
        capped = 200
    try:
        listed = await asyncio.to_thread(core().llm_service.list_conversations, str(q or "").strip(), capped)
        return {"ok": True, "conversations": listed["conversations"], "total": listed["total"]}
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "error": str(error), "conversations": []}


def _with_turn_details(instance, conversation: dict) -> dict:
    """Each agent answer carries its steps and the diffs of the files it changed, so a reopened chat shows them."""
    messages = conversation.get("messages") or []
    turn_ids = [m.get("turnId") for m in messages if m.get("role") == "assistant" and m.get("turnId")]
    if not turn_ids:
        return conversation
    try:
        details = instance.llm_service.backend.turn_details(turn_ids)
    except Exception as error:  # noqa: BLE001
        default_log("error", "LLM conversation turn details unavailable", {"message": str(error)})
        return conversation
    if not details:
        return conversation

    def enrich(message: dict) -> dict:
        found = details.get(message.get("turnId")) if message.get("role") == "assistant" else None
        if not found:
            return message
        extra = {key: value for key, value in found.items() if value}
        return {**message, **extra} if extra else message

    return {**conversation, "messages": [enrich(m) for m in messages]}


@app.get("/api/llm/conversation")
async def api_llm_conversation(target: str = Query(default="")) -> dict:
    instance = core()
    try:
        live = await asyncio.to_thread(instance.llm_service.reload_conversation, str(target))
        conversation = tail_conversation_for_client(
            live or await asyncio.to_thread(instance.llm_service.find_conversation, str(target), True)
        )
        default_log("info" if conversation else "error", "LLM conversation hydrate", {
            "target": target,
            "ok": bool(conversation),
            "provider": (conversation or {}).get("provider") or "",
            "label": (conversation or {}).get("label") or "",
            "sessionId": (conversation or {}).get("sessionId") or "",
            "messageCount": len((conversation or {}).get("messages") or []),
            "totalMessages": (conversation or {}).get("messageCount") or 0,
            "truncated": bool((conversation or {}).get("truncated")),
            "origin": (conversation or {}).get("origin") or "",
        })
        if conversation:
            # Authoritative busy state on hydrate, so opening a chat recovers from a missed
            # llm-busy:false (dropped socket) rather than inheriting a stale wedge.
            conversation["busy"] = str(target) in instance.llm_service.busy
            conversation = await asyncio.to_thread(_with_turn_details, instance, conversation)
            return {"ok": True, "conversation": conversation}
        return {"ok": False, "error": "Conversation was not found."}
    except Exception as error:  # noqa: BLE001
        default_log("error", "LLM conversation hydrate crashed", {"target": target, "message": str(error)})
        return {"ok": False, "error": str(error)}


@app.post("/api/llm/create-conversation")
async def api_llm_create_conversation(body: dict = Body(default={})) -> dict:
    instance = core()
    try:
        # Extract provider from identity_id if provided, otherwise use provider directly
        identity_id = body.get("identity_id")
        provider = body.get("provider")

        if identity_id:
            # If identity_id is provided, extract the provider from it
            # identity_id format is typically "provider-model" (e.g., "claude-sonnet-4-5")
            provider_from_id = identity_id.split('-')[0] if '-' in identity_id else identity_id
            provider = provider_from_id

        conversation = await asyncio.to_thread(
            instance.llm_service.create_conversation,
            provider,
            body.get("name") or "",
            body.get("workspace") or "",
            body.get("osUser") or "",
            body.get("sshConnection") or "",
            body.get("model") or "",
        )

        # Store the identity_id in the conversation for future reference
        if identity_id:
            conversation["identity_id"] = identity_id

        instance.activate_llm_irc_channel(conversation)
        instance.broadcast("llm-conversation", {"conversation": conversation})
        return {"ok": True, "conversation": conversation}
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "error": str(error)}


@app.post("/api/llm/set-model")
async def api_llm_set_model(body: dict = Body(default={})) -> dict:
    from .language_models.api import invoke
    conversation = await asyncio.to_thread(
        invoke, core().llm_service.set_model, str(body.get("target") or ""), body.get("model") or "")
    return {"ok": True, "conversation": conversation}


@app.post("/api/llm/rename-conversation")
async def api_llm_rename_conversation(body: dict = Body(default={})) -> dict:
    instance = core()
    try:
        result = await asyncio.to_thread(
            instance.llm_service.rename_conversation, str(body.get("target") or ""), str(body.get("name") or "")
        )
        if result.get("ok") and result.get("conversation"):
            conversation = result["conversation"]
            default_log("info", "LLM conversation renamed", {"target": conversation["target"], "label": conversation["label"]})
            instance.broadcast("llm-conversation-renamed", {"target": conversation["target"], "label": conversation["label"]})
        return result
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "error": str(error)}


@app.post("/api/llm/delete-conversation")
async def api_llm_delete_conversation(body: dict = Body(default={})) -> dict:
    """Delete a chat created here.

    The browser has called this since the Node server it replaced; the FastAPI port
    never had it, so every delete returned 405 and the UI said only "Could not
    delete this conversation."
    """
    instance = core()
    try:
        result = await asyncio.to_thread(
            instance.llm_service.delete_conversation, str(body.get("target") or "")
        )
        if result.get("ok"):
            # Every connected tab drops the row, not just the one that clicked —
            # the same path rename uses.
            instance.broadcast("llm-conversation-deleted", {"target": result["target"]})
        return result
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "error": str(error)}


@app.post("/api/llm/clear-conversation")
async def api_llm_clear_conversation(body: dict = Body(default={})) -> dict:
    instance = core()
    target = str(body.get("target") or "")
    try:
        result = await asyncio.to_thread(instance.llm_service.clear_conversation_messages, target)
        if result.get("ok"):
            instance.broadcast("llm-conversation", {"conversation": result["conversation"]})
            result["d1"] = await asyncio.to_thread(state._sync_d1, "clear-conversation", [result["conversation"]])
        return result
    except Exception as error:
        default_log("error", "LLM conversation clear failed", {"target": target, "exceptionType": type(error).__name__})
        return {"ok": False, "error": "Could not save cleared history. Please retry."}


@app.post("/api/llm/activate-conversation")
async def api_llm_activate_conversation(body: dict = Body(default={})) -> dict:
    instance = core()
    conversation = await asyncio.to_thread(instance.llm_service.find_conversation, str(body.get("target") or ""))
    if not conversation:
        return {"ok": False, "error": "Conversation was not found."}
    await asyncio.to_thread(instance.llm_service.mark_active, conversation["target"])
    result = instance.activate_llm_irc_channel(conversation)
    # Authoritative busy state here too, not just on the one-time hydrate fetch: this call
    # runs on every activation (setActiveTarget calls it unconditionally), so it is what
    # actually recovers a conversation whose buttons got stuck disabled by a missed
    # llm-busy:false — e.g. a dropped websocket during a turn — for as long as the tab
    # stays open, not just the first time that conversation is ever opened.
    if isinstance(result, dict):
        result["busy"] = conversation["target"] in instance.llm_service.busy
    return result


@app.post("/api/llm/refresh-history")
async def api_llm_refresh_history() -> dict:
    return await state.refresh_history("manual")


@app.post("/api/llm/import-chats")
async def api_llm_import_chats(file: UploadFile = File(...)) -> dict:
    instance = core()
    try:
        data = await file.read()
        result = await asyncio.to_thread(instance.llm_service.import_chats_zip, data)
        if result.get("imported"):
            instance.broadcast("llm-history-refreshed", {"count": instance.llm_service.count_conversations()})
        return result
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "error": str(error)}


# Off by default: this lets a caller put words in an assistant's mouth without running a
# CLI turn, which is exactly what an end-to-end UI test wants and exactly what production
# must never expose. Set SUBJECTIVE_DEVAGENTS_ENABLE_TEST_ENDPOINTS=1 only on a test
# deployment, never on the public one.
TEST_ENDPOINTS_ENABLED = os.environ.get("SUBJECTIVE_DEVAGENTS_ENABLE_TEST_ENDPOINTS") == "1"


@app.post("/api/llm/test/inject-assistant-message")
async def api_llm_test_inject_assistant_message(body: dict = Body(default={})) -> dict:
    if not TEST_ENDPOINTS_ENABLED:
        return {"ok": False, "error": "Test endpoints are disabled on this deployment."}
    instance = core()
    target = str(body.get("target") or "")
    text = str(body.get("text") or "")
    result = await asyncio.to_thread(instance.llm_service.inject_test_assistant_message, target, text)
    if result.get("ok"):
        from .prompt_options import annotate_message

        provider = (result.get("conversation") or {}).get("provider") or ""
        instance.broadcast("llm-message", {
            "target": target,
            "message": annotate_message(result["assistantMessage"], provider),
            "provider": provider,
        })
    return result


@app.get("/api/d1/sync")
async def api_d1_sync_status() -> dict:
    return {"ok": True, "last": state.d1_last_sync}


@app.post("/api/d1/sync")
async def api_d1_sync_now() -> dict:
    return await asyncio.to_thread(state._sync_d1, "manual")


@app.post("/api/llm/reload-conversation")
async def api_llm_reload_conversation(body: dict = Body(default={})) -> dict:
    instance = core()
    target = str(body.get("target") or "")
    try:
        conversation = tail_conversation_for_client(await asyncio.to_thread(instance.llm_service.reload_conversation, target))
        default_log("info" if conversation else "error", "LLM conversation live reload", {
            "target": target, "ok": bool(conversation), "messageCount": len((conversation or {}).get("messages") or []),
        })
        if conversation:
            instance.broadcast("llm-conversation", {"conversation": conversation})
            return {"ok": True, "conversation": conversation}
        return {"ok": False, "error": "Conversation was not found."}
    except Exception as error:  # noqa: BLE001
        default_log("error", "LLM conversation live reload crashed", {"target": target, "message": str(error)})
        return {"ok": False, "error": str(error)}


@app.get("/api/agents")
async def api_agents() -> dict:
    """The agent registry in workflow/agents — one entry per row of registry.md."""
    from . import agents as agents_module

    return await asyncio.to_thread(agents_module.list_agents)


@app.get("/api/agents/role")
async def api_agent_role(agent: str = Query(default="")) -> dict:
    from . import agents as agents_module

    return await asyncio.to_thread(agents_module.read_role, agent)


@app.post("/api/agents/role")
async def api_save_agent_role(body: dict = Body(default={})) -> dict:
    """Save the full text of an existing agent's role file (the "Edit agent" dialog)."""
    from . import agents as agents_module

    return await asyncio.to_thread(
        agents_module.write_role, str(body.get("id") or ""), str(body.get("text") or "")
    )


@app.post("/api/agents")
async def api_create_agent(body: dict = Body(default={})) -> dict:
    """Add an agent: a role file in roles/ and a row in registry.md, or neither."""
    from . import agents as agents_module

    return await asyncio.to_thread(
        agents_module.create_agent,
        str(body.get("id") or ""),
        str(body.get("capability") or ""),
        str(body.get("model") or ""),
        str(body.get("mission") or ""),
    )


@app.post("/api/agents/model")
async def api_set_agent_model(body: dict = Body(default={})) -> dict:
    """Re-point an agent at a different CLI.

    Written to the role file's Runtime section, never the registry table: the registry's
    contract is that models are runtime metadata and not part of agent identity.
    """
    from . import agents as agents_module

    return await asyncio.to_thread(
        agents_module.set_agent_model, str(body.get("id") or ""), str(body.get("model") or "")
    )


@app.post("/api/llm/cancel-message")
async def api_llm_cancel_message(body: dict = Body(default={})) -> dict:
    """Stop the turn in flight for a conversation.

    Idempotent and safe on an idle chat: `running` says whether a turn was actually in
    flight, `stopped` whether a process was signalled. A Stop pressed in the gap before
    the CLI exists is latched and applied as soon as the process appears.
    """
    instance = core()
    target = str(body.get("target") or "")
    result = await asyncio.to_thread(instance.llm_service.cancel_message, target)
    if result.get("ok") and result.get("running"):
        instance.broadcast("llm-busy", {"target": target, "busy": False})
        instance.broadcast("system", {"target": target, "text": "Stopped."})
    return result


@app.get("/api/ai-agents/status")
async def api_ai_agents_status() -> JSONResponse:
    """worktwins-ai-agents on this server: installed, running, AI users, pending and submitted footprints.

    Signed like every /api/ call, so the call also hands this member's session to the service.
    """
    from . import ai_session_handoff

    return JSONResponse({"ok": True, **ai_session_handoff.service_status()}, headers={"Cache-Control": "no-store"})


@app.get("/api/llm/providers")
async def api_llm_providers(refresh: bool = False) -> dict:
    """Stable provider discovery, backed by standalone drivers."""
    from .language_models.legacy import PROXY_ONLY_PROVIDERS, proxy_default_model
    from .llm_service import DEFAULT_PROVIDER, WRITABLE_PROVIDERS

    def available(key: str) -> bool:
        if key == "ssh":
            return True
        if key in PROXY_ONLY_PROVIDERS:
            return bool(os.environ.get("SUBJECTIVE_DEVAGENTS_LLM_PROXY_URL", "").strip()
                        and (proxy_default_model(key, models) or models.get(key)))
        return f"cli:{key}" in core().llm_service.backend.model.strategies

    from .language_models.catalog import proxy_models
    from .language_models.contracts import ModelError
    try:
        models = await asyncio.to_thread(proxy_models, True) if refresh else await asyncio.to_thread(proxy_models)
        model_error = None
    except ModelError as error:
        models, model_error = {}, error.code
    return {
        "ok": True, "default": DEFAULT_PROVIDER, "modelError": model_error,
        "providers": [{"key": key, "label": provider["label"], "available": available(key),
                       "models": models.get(key, []),
                       # An operator default the proxy stopped serving is no default.
                       "defaultModel": (lambda default: default if default and (
                           model_error or default in models.get(key, [])) else None)(proxy_default_model(key, models))}
                      for key, provider in WRITABLE_PROVIDERS.items()],
    }


@app.get("/api/llm/status")
async def api_llm_status(provider: str = Query(default="codex")) -> dict:
    result = await asyncio.to_thread(core().llm_service.status, provider)
    return {"ok": bool(result.get("success") or result.get("status") == "ready"), **result}


@app.get("/api/llm/sessions")
async def api_llm_sessions(provider: str = Query(default="")) -> dict:
    listed = await asyncio.to_thread(core().llm_service.list_provider_sessions, provider)
    return {"ok": True, **listed}


def _workflow_company(company: str) -> str:
    return (company or os.environ.get("SUBJECTIVE_DEVAGENTS_WORKFLOW_COMPANY") or "").strip()


@app.get("/api/workflow/files")
async def api_workflow_files(company: str = Query(default="")) -> dict:
    """The company's published workflow: version and every file's path and category."""
    from . import agent_workflow

    try:
        export = await asyncio.to_thread(agent_workflow.fetch_export_as_service, _workflow_company(company))
    except agent_workflow.WorkflowUnavailable as error:
        return JSONResponse(status_code=503, content={"ok": False, "error": str(error)})
    return {
        "ok": True,
        "company_id": _workflow_company(company),
        "version": export["version"]["version"],
        "files": [{"path": item["path"], "category": item.get("category"), "revision": item.get("revision")} for item in export["files"]],
    }


@app.get("/api/workflow/file")
async def api_workflow_file(path: str = Query(default=""), company: str = Query(default="")):
    """One published workflow file as text, e.g. path=agents/roles/coder_agent.md."""
    from fastapi.responses import PlainTextResponse
    from . import agent_workflow

    wanted = path.strip().lstrip("/")
    if wanted.startswith("workflow/"):
        wanted = wanted[len("workflow/"):]
    try:
        export = await asyncio.to_thread(agent_workflow.fetch_export_as_service, _workflow_company(company))
    except agent_workflow.WorkflowUnavailable as error:
        return JSONResponse(status_code=503, content={"ok": False, "error": str(error)})
    match = next((item for item in export["files"] if item["path"] == wanted), None)
    if match is None:
        return JSONResponse(status_code=404, content={"ok": False, "error": f"No published workflow file {wanted}."})
    return PlainTextResponse(
        str(match.get("content") or ""),
        headers={"X-Workflow-Version": export["version"]["version"], "X-Workflow-Path": wanted},
    )


@app.get("/api/architecture/xmi")
async def api_architecture_xmi(company: str = Query(default="")):
    """This company's UML model, /<company>/<company>/architecture/<company>.xmi, as text.

    The company is this server's; the caller cannot choose the file. ``company``,
    when given, must name this server's company (404 company_mismatch otherwise).
    Subjective UML opens it when the company's model is opened. ``sha256`` is what
    a later save passes back as ``base_sha256``.
    """
    from . import architecture_file

    status, body = await asyncio.to_thread(architecture_file.read_company_xmi, company)
    return JSONResponse(status_code=status, content=body)


# The model plus JSON quoting; the file itself is bounded by architecture_file.MAX_BYTES.
ARCHITECTURE_XMI_MAX_BODY = 2 * 16 * 1024 * 1024 + 4096


@app.put("/api/architecture/xmi")
async def api_save_architecture_xmi(request: Request, company: str = Query(default="")):
    """Save this company's UML model from Subjective UML.

    Body: ``{"xmi_text": "...", "base_sha256": "<sha256 from the load>", "company": "...", "name": "..."}``.
    ``base_sha256`` "" means the editor loaded no file; leaving it out overwrites
    whatever is there. ``name`` saves another model beside the company's,
    ``architecture/<name>.xmi`` (a plain file name; 400 invalid_name otherwise):
    the code generation wizard saves the model an agent generates from there. 409 conflict when the file changed since the load, with the
    current ``sha256``. The XML must be well-formed and declare no entities.
    """
    from . import architecture_file

    length = request.headers.get("Content-Length", "")
    if length.isdigit() and int(length) > ARCHITECTURE_XMI_MAX_BODY:
        return JSONResponse(status_code=413, content={"ok": False, "error": "file_too_large"})
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > ARCHITECTURE_XMI_MAX_BODY:
            return JSONResponse(status_code=413, content={"ok": False, "error": "file_too_large"})
    try:
        body = json.loads(bytes(content) or b"{}")
    except ValueError:
        return JSONResponse(status_code=400, content={"ok": False, "error": "invalid_json"})
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"ok": False, "error": "invalid_json"})
    requested = company or str(body.get("company") or "")
    status, result = await asyncio.to_thread(
        architecture_file.write_company_xmi,
        body.get("xmi_text"),
        body.get("base_sha256"),
        requested,
        body.get("name") or "",
    )
    if status == 200:
        claims = getattr(request.state, "devagents_claims", None) or {}
        default_log("info", "Architecture XMI saved", {
            "path": result.get("path"),
            "size": result.get("size"),
            "sha256": result.get("sha256"),
            "user_id": str(claims.get("uid") or claims.get("user_id") or claims.get("credential") or ""),
        })
    return JSONResponse(status_code=status, content=result)


def _context_meta(raw) -> dict:
    """The client's description of how it built a prompt, reduced to short scalars."""
    if not isinstance(raw, dict):
        return {}
    meta = {}
    for key, value in list(raw.items())[:20]:
        if not isinstance(key, str) or len(key) > 64:
            continue
        if isinstance(value, (bool, int, float)) or value is None:
            meta[key] = value
        elif isinstance(value, str):
            meta[key] = value[:120]
    return meta


@app.post("/api/llm/send-message")
async def api_llm_send_message(request: Request, body: dict = Body(default={})) -> dict:
    instance = core()
    target = str(body.get("target") or "")
    text = str(body.get("text") or "").strip()
    files = body.get("files") or []
    if not target or not text:
        return {"ok": False, "status": "invalid_request", "error": "Missing target or text."}
    conversation = await asyncio.to_thread(instance.llm_service.find_conversation, target)
    if not conversation:
        return {"ok": False, "status": "not_found", "error": "Conversation was not found."}
    # Credentials decide here, not inside the turn. A DeepSeek send used to be accepted with
    # HTTP 200 and fail ~13 s later with authentication_required; the caller now gets one
    # explicit refusal, and the session chooser still opens on an auth failure.
    refusal = await asyncio.to_thread(instance.llm_service.preflight_send, target)
    if refusal is not None:
        if instance.llm_service.is_auth_failure(refusal):
            sessions = instance.llm_service.list_provider_sessions(conversation["provider"])
            instance.broadcast("llm-choose-session", {
                "target": target, "provider": conversation["provider"], "text": text,
                "currentUser": sessions.get("currentUser"), "sessions": sessions.get("users") or [],
            })
        status = 401 if refusal["status"] == "authentication_required" else 409
        return JSONResponse(status_code=status, content=refusal)
    # From here on a Stop is honoured even before the turn starts (see cancel_message).
    instance.llm_service.accept_send(target)
    # A workflow-backed AI user: build its definition here from the company's
    # published workflow, read as the caller, instead of trusting browser text.
    agent = body.get("agent")
    if isinstance(agent, dict) and agent.get("role_file") and agent.get("company_id"):
        from . import agent_workflow

        try:
            options = {}
            if isinstance(body.get('coordination'), dict):
                from .channel_coordination import ChannelSession
                from .language_models.contracts import ModelError
                binding = body['coordination']
                actor = str(agent.get('user_id') or binding.get('agent_id') or '')
                try:
                    lookup = ChannelSession(binding, actor, request.headers.get('authorization', ''))
                    assigned = (await asyncio.to_thread(lookup.call, 'snapshot'))['state'].get('workflow_version')
                except ModelError as error:
                    instance.llm_service.settle_send(target)
                    return JSONResponse(status_code=409, content={'ok': False, 'error': error.code})
                if isinstance(assigned, str) and agent_workflow._VERSION.fullmatch(assigned):
                    options['version'] = assigned
            text = await asyncio.to_thread(
                agent_workflow.prepare_turn,
                instance.llm_service.agent_turns,
                target,
                agent,
                request.headers.get("authorization", ""),
                text,
                instance.llm_service.app_home,
                **options,
            )
        except agent_workflow.WorkflowUnavailable as error:
            instance.llm_service.settle_send(target)
            return {"ok": False, "status": "workflow_unavailable", "error": str(error)}
        except Exception:
            instance.llm_service.settle_send(target)
            raise
    channel = None
    binding = body.get("coordination")
    journal = instance.llm_service.backend.model.store
    with journal.connection() as db:
        bound_channel = db.execute("SELECT channel_id,actor_id FROM channel_bindings WHERE target=?", (target,)).fetchone()
    if bound_channel and binding is None:
        instance.llm_service.settle_send(target)
        return JSONResponse(status_code=409, content={"ok": False, "error": "channel_dispatch_required"})
    if binding is not None and (target in instance.llm_service.busy or instance.llm_service.backend.active_turn(target)):
        # Refuse before the dispatch is started: a started dispatch is spent, and the page's
        # retry of the same dispatch would then come back as DISPATCH_SUPPRESSED.
        instance.llm_service.settle_send(target)
        return JSONResponse(status_code=409, content={"ok": False, "status": "busy",
                                                      "error": "Conversation is already processing a request."})
    if binding is not None:
        from .channel_coordination import ChannelSession
        from .language_models.contracts import ModelError
        try:
            actor = str((agent or {}).get("user_id") or binding.get("agent_id") or "")
            channel = ChannelSession(binding, actor, request.headers.get("authorization", ""))
            identity = await asyncio.to_thread(instance.llm_service.backend.identity, conversation)
            # Native CLIs have private tool loops that cannot honor per-tool leases.
            # Fail explicitly, never claim coordination enforcement on those runtimes.
            if identity.strategy != "api_agent":
                raise ModelError("coordinated_runtime_required", "Choose an API-agent provider for coordinated execution; native CLI tool fencing is unavailable")
            version = ((instance.llm_service.agent_turns.get(target) or {}).get("header") or ("inline",))[0]
            if bound_channel and (bound_channel["channel_id"], bound_channel["actor_id"]) != (binding.get("channel_id"), actor):
                raise ModelError("channel_binding_conflict", "Conversation belongs to another channel/agent")
            company = agent.get('company_id') if isinstance(agent, dict) else None
            await asyncio.to_thread(channel.authorize_service_callbacks, company or os.environ.get('COORDINATION_COMPANY_ID'))
            # The role name the definition told the model to sign with (header[1]), not the AI
            # user id: otherwise every correct reply was logged as WORKFLOW_VERSION_CONFLICT.
            role = ((instance.llm_service.agent_turns.get(target) or {}).get("header") or (None, None))[1]
            with journal.connection() as db:
                claimed = db.execute('INSERT OR IGNORE INTO channel_admissions VALUES(?,?)', (binding['dispatch_id'], target)).rowcount
            if not claimed:
                raise ModelError('DISPATCH_SUPPRESSED', 'Dispatch already admitted')
            channel.fence_root = str(Path(journal.path).parent / 'mutation-fences')
            channel.defer_start(identity, version, role)
            with journal.connection() as db:
                db.execute("INSERT OR IGNORE INTO channel_bindings VALUES(?,?,?)", (target, binding["channel_id"], actor))
            exported_identity = (instance.llm_service.agent_turns.get(target) or {}).get("workflow_identity", {})
            if exported_identity.get("legacy_file_version") not in (None, version):
                await asyncio.to_thread(channel.call, "gate", id="published-identity-" + binding["instance_id"],
                    kind="WORKFLOW_VERSION_DIAGNOSTIC", result="failed", metadata=exported_identity)
            instance.llm_service.agent_turns.setdefault(target, {})["coordination"] = channel
        except ModelError as error:
            (instance.llm_service.agent_turns.get(target) or {}).pop("definition", None)
            instance.llm_service.settle_send(target)
            return JSONResponse(status_code=409, content={"ok": False, "error": error.code})
    # Cloudflare (and most reverse proxies) close idle HTTP at ~100s with 524, while
    # Cursor/Claude/Codex turns are allowed 30 minutes. Accept here and deliver the
    # assistant reply on the WebSocket (llm-message / llm-busy / system).
    default_log("info", "LLM send accepted (async)", {
        "target": target, "provider": conversation["provider"], "promptChars": len(text), "files": len(files),
        # What the client put in the prompt (counts and sizes only, never content), and a
        # fingerprint of the exact text, to tell "never sent" from "sent and ignored".
        "promptSha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "context": _context_meta(body.get("context")),
    })

    async def run_send() -> None:
        # Why the dispatch ended, for the cleanup completion below when the worker never
        # owned a durable receipt of its own.
        interruption: list[str | None] = [None]
        try:
            result = await asyncio.to_thread(instance.send_llm_message, target, text, files)
            if result.get("continued"):
                interruption[0] = str(result.get("status") or "")
            if not result.get("ok"):
                # The definition did not reach the model; send it again next turn.
                (instance.llm_service.agent_turns.get(target) or {}).pop("definition", None)
            # A Stop, a service restart and a context handoff are not failures: the same
            # rule the chat layer applies (ChatCore.llm_turn_not_failed).
            delivered = bool(result.get("ok")) or instance.llm_turn_not_failed(result)
            default_log("info" if delivered else "error", "LLM send background finished", {
                "target": target, "ok": bool(result.get("ok")),
                "stopped": bool(result.get("stopped")), "continued": bool(result.get("continued")),
                "status": result.get("status") or "", "error": result.get("error") or "",
            })
        except Exception as error:  # noqa: BLE001
            default_log("error", "LLM send background crash", {"target": target, "message": str(error)})
            from .language_models.contracts import ModelError
            details = (f" ({error.code}): {error}" if isinstance(error, ModelError) else "")
            instance.broadcast("system", {
                "target": target,
                "text": f"{provider_label(conversation.get('provider'))} agent stopped before replying{details}. Runtime error recorded; retry or contact an administrator.",
            })
        finally:
            if channel and not channel.closed and not (channel.delegation and channel.completion_store):
                # Once the worker owns a durable receipt, cleanup must not replace
                # its result/error with a generic second failed completion.
                try:
                    # A dispatch the service interrupted must not be reported as a failed
                    # task: the scheduler resumes service_restarted / context_handoff and
                    # FAIL_TASK here would end it.
                    await asyncio.to_thread(channel.finish, "failed", interruption[0])
                except Exception:
                    default_log("error", "Channel dispatch requires reconciliation", {"target": target})
            (instance.llm_service.agent_turns.get(target) or {}).pop("coordination", None)
            instance.llm_service.settle_send(target)

    asyncio.create_task(run_send())
    return {"ok": True, "pending": True, "target": target}


@app.get("/api/datasources")
async def api_datasources() -> dict:
    """Preserve datasource diagnostics while making execution backend explicit."""
    from . import datasources
    from .llm_service import WRITABLE_PROVIDERS

    # Keep legacy plugin visibility for operators and older clients. These modules are
    # diagnostics/readers only after cutover; turns route through LanguageModel.
    report = datasources.available()
    model = core().llm_service.backend.model
    model_path = str(Path(__file__).with_name("language_models") / "strategies.py")
    from .language_models.legacy import (
        PROXY_KEY_ENV, PROXY_MODEL_ENV, PROXY_ONLY_PROVIDERS, PROXY_URL_ENV, proxy_configured,
    )

    for key in WRITABLE_PROVIDERS:
        entry = report.setdefault(key, {"package": f"language-model:{key}", "found": True})
        strategies = [name for name in (f"cli:{key}", f"api_agent:{key}") if name in model.strategies]
        loaded = bool(strategies) or key == "ssh"
        error = ""
        if key in PROXY_ONLY_PROVIDERS:
            # No plugin or CLI: it runs through the LLM proxy once that is configured.
            loaded = proxy_configured(key)
            strategies = ["api_agent"] if loaded else []
            error = ("" if loaded else "runs only through the LLM proxy: set "
                     f"{PROXY_URL_ENV}, {PROXY_KEY_ENV} and {PROXY_MODEL_ENV[key]}")
        entry.update({
            "found": True,
            "loaded": loaded,
            "strategies": strategies,
            "path": model_path,
            "backend": "language-model",
            "execution": "language-model",
            "error": error,
        })
    for key in ("localchats", "ssh"):
        if key in report:
            report[key]["backend"] = "history-reader" if key == "localchats" else "language-model"
            report[key]["execution"] = "read-only" if key == "localchats" else "language-model"
    return {
        "ok": True,
        "datasources": report,
        "pluginRoots": [str(root) for root in datasources.plugin_roots()],
        "usingModules": False,
        "backend": "language-model",
    }


@app.get("/api/system/users")
async def api_system_users() -> dict:
    try:
        return await asyncio.to_thread(list_system_users)
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "users": [], "error": str(error)}


@app.get("/api/switchuser/status")
async def api_switchuser_status(username: str = Query(default="")) -> dict:
    instance = core()
    if username:
        return {"ok": True, "status": instance.su_session_manager.get_status(str(username))}
    return {"ok": True, "statuses": instance.su_session_manager.list_statuses()}


@app.get("/api/context-menu")
async def api_context_menu(target: str = Query(default="")) -> dict:
    model = await asyncio.to_thread(core().build_context_menu_model, str(target))
    return {"ok": True, **model}


@app.post("/api/switchuser/continue-as")
async def api_switchuser_continue_as(body: dict = Body(default={})) -> dict:
    instance = core()
    username = str(body.get("username") or "")
    result = await asyncio.to_thread(
        instance.continue_conversation_as_user,
        str(body.get("target") or ""),
        username,
        str(body["provider"]) if body.get("provider") else None,
    )
    # Attach the broadcast viewer eagerly: continue_conversation_as_user only does this via
    # the switchuser-terminal-needed event when a login is actually needed, but attaching is
    # a cheap deduped no-op, and this way a tab that opens the terminal panel right after
    # this call never misses a race on the first chunk.
    if is_valid_username(username):
        instance.attach_su_viewer_broadcast(username)
    return result


@app.post("/api/switchuser/disconnect")
async def api_switchuser_disconnect(body: dict = Body(default={})) -> dict:
    instance = core()
    username = str(body.get("username") or "")
    await asyncio.to_thread(instance.su_session_manager.disconnect, username)
    instance.detach_su_viewer_broadcast(username)
    return {"ok": True}


@app.post("/api/switchuser/pty-input")
async def api_switchuser_pty_input(body: dict = Body(default={})) -> dict:
    core().su_session_manager.write_input(str(body.get("username") or ""), str(body.get("data") or ""))
    return {"ok": True}


@app.post("/api/switchuser/pty-resize")
async def api_switchuser_pty_resize(body: dict = Body(default={})) -> dict:
    try:
        cols = int(body.get("cols") or 0)
        rows = int(body.get("rows") or 0)
    except (TypeError, ValueError):
        cols = rows = 0
    core().su_session_manager.resize(str(body.get("username") or ""), cols, rows)
    return {"ok": True}


@app.post("/api/dcc/send-image-data")
async def api_dcc_send_image_data(body: dict = Body(default={})) -> dict:
    instance = core()
    raw = body.get("bytes")
    if isinstance(raw, str):
        buffer = base64.b64decode(raw)
    else:
        buffer = bytes(bytearray(raw or []))
    return await asyncio.to_thread(
        instance.send_dcc_buffer,
        body.get("target") or instance.config["channel"],
        buffer,
        body.get("fileName") or f"pasted-{int(time.time() * 1000)}.png",
        body.get("mimeType") or "",
    )


@app.post("/api/file/open")
async def api_file_open() -> dict:
    return {"ok": False, "error": "Opening local files is only available in the Subjective Chat desktop app."}


@app.post("/api/file/reveal")
async def api_file_reveal() -> dict:
    return {"ok": False, "error": "Show in folder is only available in the Subjective Chat desktop app."}


@app.post("/api/log")
async def api_log(body: dict = Body(default={})) -> dict:
    default_log(body.get("level") or "info", body.get("message") or "Browser log", body.get("details") or {})
    return {"ok": True}


@app.get("/api/exec/status")
async def api_exec_status() -> dict:
    """Whether the phone can run commands here, and where they run from.

    The UI reads this to decide whether to show the terminal input at all, so it reflects
    both interlocks — enabled *and* authenticated.
    """
    try:
        shell_exec.ensure_available()
        return {"ok": True, "enabled": True, "cwd": shell_exec.default_workdir()}
    except shell_exec.ExecDisabled as reason:
        return {"ok": True, "enabled": False, "reason": str(reason)}


@app.post("/api/exec")
async def api_exec(body: dict = Body(default={})) -> dict:
    """Run one shell command on this host and return its output.

    Already behind the API token (the require_api_token middleware ran before this), and
    refuses outright unless execution is explicitly enabled — see shell_exec for the
    interlocks. Every invocation is logged with its command, so the journal is the audit
    trail.
    """
    command = str(body.get("command") or "")
    try:
        shell_exec.ensure_available()
    except shell_exec.ExecDisabled as reason:
        # 403, not 401: the caller authenticated fine, the capability is switched off.
        return JSONResponse(status_code=403, content={"ok": False, "error": str(reason)})

    default_log("info", "Exec request", {
        "command": shell_exec.summarize_for_log(command),
        "cwd": body.get("cwd") or shell_exec.default_workdir(),
    })
    result = await asyncio.to_thread(
        shell_exec.run_command, command, str(body.get("cwd") or ""), body.get("timeout")
    )
    default_log("info" if result.get("ok") else "warn", "Exec result", {
        "status": result.get("status") or "", "exitCode": result.get("exit_code"),
        "ms": result.get("duration_ms"), "truncated": result.get("truncated"),
    })
    return result


# --- WebSocket -------------------------------------------------------------------------


async def _authenticate_socket(socket: WebSocket) -> tuple[bool, dict | None]:
    """Accept and authenticate a socket, or close it and report failure.

    Returns `(ok, claims)`. Browsers send the Firebase identity in the first frame
    (``token``, ``user_id``, ``company_name``) rather than the query string, because
    URLs are logged and a token in one outlives the request. Header credentials are
    accepted when the caller can set them. Shared by every socket this service
    exposes so a new one cannot quietly ship with weaker authentication than /ws.
    """
    accepted = False
    claims = None
    if auth.auth_enabled():
        try:
            claims = await asyncio.to_thread(auth.authenticate_headers, socket.headers, socket.query_params)
        except auth.AuthFailure as failure:
            if not failure.incomplete or auth.auth_mode() not in {"owner", "token"}:
                await socket.close(code=4403 if failure.status == 403 else 1008)
                return False, None
            await socket.accept()
            accepted = True
            try:
                message = await asyncio.wait_for(socket.receive_json(), timeout=5)
                if not isinstance(message, dict) or message.get("type") != "auth":
                    raise ValueError("Expected authentication")
                claims = await asyncio.to_thread(
                    auth.authenticate_headers, socket.headers, socket.query_params, message,
                )
            except auth.AuthFailure as presented:
                await socket.close(code=4403 if presented.status == 403 else 4401)
                return False, None
            except (asyncio.TimeoutError, ValueError, WebSocketDisconnect):
                await socket.close(code=4401)
                return False, None
    if not accepted:
        await socket.accept()
    return True, claims


@app.websocket("/ws")
async def websocket_events(socket: WebSocket) -> None:
    # Authenticate before registering with the broadcast hub or sending any data.
    ok, claims = await _authenticate_socket(socket)
    if not ok:
        return
    expires_at = claims.get("exp") if claims else None
    hub = state.hub
    instance = core()
    queue = hub.register()
    default_log("info", "WebSocket client connected", {"clients": len(hub.queues)})
    try:
        await socket.send_text(json.dumps({"type": "config", **instance.public_config()}))
        await socket.send_text(json.dumps({
            "type": "status",
            "state": "connected" if instance.connected else "idle",
            "text": f"Connected to {instance.config['host']}:{instance.config['port']}" if instance.connected else "Ready",
        }))

        async def pump_incoming() -> None:
            # The UI never sends over the socket; draining keeps disconnects prompt.
            while True:
                await socket.receive_text()

        reader = asyncio.create_task(pump_incoming())
        try:
            while True:
                try:
                    # A heartbeat while idle: Cloudflare closes a WebSocket with no traffic
                    # for ~100s, and when it does mid-turn the client loses the reply and the
                    # llm-busy:false that re-enables the UI. A periodic frame keeps the
                    # connection alive through the proxy so events actually arrive.
                    remaining = expires_at - time.time() if expires_at else 25
                    if remaining <= 0:
                        await socket.close(code=4401)
                        break
                    event = await asyncio.wait_for(queue.get(), timeout=min(25, remaining))
                except asyncio.TimeoutError:
                    if expires_at and time.time() >= expires_at:
                        await socket.close(code=4401)
                        break
                    event = {"type": "ping", "t": int(time.time() * 1000)}
                await socket.send_text(json.dumps(event, default=str))
                if reader.done():
                    break
        finally:
            reader.cancel()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.unregister(queue)
        default_log("info", "WebSocket client disconnected", {"clients": len(hub.queues)})


@app.websocket("/ws/ssh")
async def websocket_ssh_terminal(socket: WebSocket) -> None:
    """A live shell on another machine, for the duration of this socket.

    Protocol, client to server:
      {"type": "auth", "token": "...", "user_id": "...", "company_name": "..."}
      {"type": "open",      "host": "...", ...}      connection fields; host required
                            "pty": true, "cols": 120, "rows": 32   for terminal mode
      {"type": "input",     "command": "ls -la"}     one command (both modes)
      {"type": "data",      "data": "ls\r"}          raw keystrokes    (pty mode only)
      {"type": "resize",    "cols": 120, "rows": 32}                   (pty mode only)
      {"type": "interrupt"}
      {"type": "close"}

    Server to client:
      {"type": "hello",   "maxSessions": n, "idleTimeout": n}
      {"type": "opening", "connection": {...}}       secrets never appear here
      {"type": "ready",   "sessionId": "...", "mode": "command"|"pty", ...}
      {"type": "closed",  "code": 0}                 the remote shell is gone
      {"type": "error",   "error": "..."}
    command mode adds:
      {"type": "output",  "stream": "stdout"|"stderr", "data": "..."}
      {"type": "exit",    "code": 0, "cwd": "..."}   one per command
    pty mode adds:
      {"type": "data",    "data": "..."}             raw terminal output

    **The two modes are different products, not a flag.** Command mode frames each
    command, so a UI or an agent gets exit codes, a working directory and separated
    streams. A terminal has no machine-readable command boundary — the shell's prompt
    is cosmetic and a sentinel would be echoed back to the user — so pty mode gives
    up all of that, and in return `claude` and `codex` with no arguments, `top`, `vim`
    and `sudo` prompts work, and Ctrl-C reaches the remote job instead of dropping
    the connection.

    One session per socket: a terminal is a connection, and multiplexing several onto
    one socket would only move the bookkeeping into the client.
    """
    ok, claims = await _authenticate_socket(socket)
    if not ok:
        return

    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()
    session = None
    session_id = ""
    expires_at = claims.get("exp") if claims else None

    async def say(payload: dict) -> None:
        await socket.send_text(json.dumps(payload, default=str))

    try:
        ssh_terminal.ensure_available()
    except ssh_terminal.TerminalDisabled as error:
        await say({"type": "error", "error": str(error)})
        await socket.close(code=4403)
        return

    try:
        await say({
            "type": "hello",
            "maxSessions": ssh_terminal.max_sessions(),
            "idleTimeout": ssh_terminal.idle_timeout_seconds(),
        })

        while True:
            # The socket may carry an auth frame first; keep reading until `open`.
            message = await socket.receive_json()
            if isinstance(message, dict) and message.get("type") == "open":
                break
            if isinstance(message, dict) and message.get("type") in {"auth", "ping"}:
                continue
            await say({"type": "error", "error": "Open a session before sending anything else."})

        try:
            connection = ssh_terminal.connection_from_request(message)
        except ValueError as error:
            await say({"type": "error", "error": str(error)})
            await socket.close(code=4400)
            return

        use_pty = bool(message.get("pty"))
        cols, rows = ssh_terminal.clamp_size(message.get("cols"), message.get("rows"))
        described = ssh_terminal.describe(connection)
        await say({"type": "opening", "connection": described, "mode": "pty" if use_pty else "command"})
        default_log("info", "SSH terminal opening", {**described, "pty": use_pty})

        # Every event the shell produces is pushed onto an asyncio queue from the
        # reader threads, so the socket never polls and output reaches the browser as
        # soon as the remote writes it.
        def forward(event: dict) -> None:
            loop.call_soon_threadsafe(events.put_nowait, event)

        try:
            instance, session = await asyncio.to_thread(
                lambda: ssh_terminal.open_session(connection, pty=use_pty, cols=cols, rows=rows)
            )
        except (LookupError, ValueError) as error:
            await say({"type": "error", "error": str(error)})
            await socket.close(code=4400)
            return

        started = await asyncio.to_thread(session.start)
        if started.get("type") != "ready":
            await say({"type": "error", "error": started.get("error") or "Could not open the session."})
            await asyncio.to_thread(session.close)
            default_log("error", "SSH terminal failed to open", {
                **described, "error": started.get("error") or "",
            })
            return

        session_id = uuid.uuid4().hex
        try:
            ssh_terminal.sessions.register(session_id, session, connection)
        except ssh_terminal.TerminalBusy as error:
            await say({"type": "error", "error": str(error)})
            await asyncio.to_thread(session.close)
            await socket.close(code=4429)
            return

        session.attach(forward)
        await say({
            "type": "ready",
            "sessionId": session_id,
            "mode": "pty" if use_pty else "command",
            "cwd": started.get("cwd") or "",
            "cols": started.get("cols"),
            "rows": started.get("rows"),
            "term": started.get("term"),
        })
        default_log("info", "SSH terminal ready", {
            **described, "sessionId": session_id, "pty": use_pty,
        })

        async def pump_events() -> None:
            while True:
                event = await events.get()
                await say(event)
                if event.get("type") == "closed":
                    return

        async def pump_input() -> None:
            while True:
                frame = await socket.receive_json()
                if not isinstance(frame, dict):
                    continue
                kind = frame.get("type")
                ssh_terminal.sessions.touch(session_id)
                if kind == "input":
                    command = str(frame.get("command") or "")
                    if len(command.encode("utf-8", "replace")) > ssh_terminal.MAX_COMMAND_BYTES:
                        await say({"type": "error", "error": "That command is too long."})
                        continue
                    # In pty mode there is no command concept — a line is keystrokes
                    # plus Return, which is what a terminal's own input would be.
                    ok = await (
                        asyncio.to_thread(session.write, command + "\r")
                        if use_pty
                        else asyncio.to_thread(session.send_command, command)
                    )
                    if not ok:
                        await say({"type": "error", "error": "The remote shell is no longer accepting input."})
                        return
                elif kind == "data":
                    if not use_pty:
                        await say({"type": "error", "error": "Raw input needs a pty session."})
                        continue
                    data = str(frame.get("data") or "")
                    if len(data.encode("utf-8", "replace")) > ssh_terminal.MAX_INPUT_BYTES:
                        await say({"type": "error", "error": "That input is too large."})
                        continue
                    if not await asyncio.to_thread(session.write, data):
                        await say({"type": "error", "error": "The terminal is no longer accepting input."})
                        return
                elif kind == "resize":
                    if not use_pty:
                        continue
                    width, height = ssh_terminal.clamp_size(frame.get("cols"), frame.get("rows"))
                    await asyncio.to_thread(session.resize, width, height)
                elif kind == "interrupt":
                    await asyncio.to_thread(session.interrupt)
                elif kind == "close":
                    return
                elif kind == "ping":
                    await say({"type": "pong", "t": int(time.time() * 1000)})

        async def watch_deadlines() -> None:
            while True:
                await asyncio.sleep(15)
                if expires_at and time.time() >= expires_at:
                    await say({"type": "error", "error": "The session credential expired."})
                    return
                if ssh_terminal.sessions.idle_seconds(session_id) > ssh_terminal.idle_timeout_seconds():
                    await say({"type": "error", "error": "Closed after being idle."})
                    return

        tasks = [
            asyncio.create_task(pump_events()),
            asyncio.create_task(pump_input()),
            asyncio.create_task(watch_deadlines()),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        # Nothing here may `await` before the session is dealt with. A client
        # disconnect cancels this coroutine, and the first await in a finally then
        # raises CancelledError immediately — which would leave a registered session
        # and a live SSH connection behind for every closed tab.
        if session_id:
            ssh_terminal.sessions.unregister(session_id)
            default_log("info", "SSH terminal closed", {"sessionId": session_id})
        if session is not None:
            # Closing waits for ssh to exit, so it runs on a thread that outlives
            # this task rather than blocking the event loop.
            threading.Thread(target=session.close, daemon=True).start()
        try:
            await socket.close()
        except RuntimeError:
            pass


@app.get("/ssh")
async def ssh_terminal_page() -> Response:
    """A standalone console for /ws/ssh, for driving this service on its own.

    The DevAgents client cannot do it: its page pins the production API origin in a
    meta tag and a CSP and gates itself behind Firebase, so it will not talk to a
    local backend. This page is same-origin with the socket and has no dependencies.

    Served only while the terminal is enabled, so it cannot turn up on a deployment
    that has the feature switched off.
    """
    if not ssh_terminal.terminal_enabled():
        return JSONResponse(
            {
                "ok": False,
                "error": "The SSH terminal is disabled. Set "
                         "SUBJECTIVE_DEVAGENTS_SSH_TERMINAL_ENABLED=1 to enable it.",
            },
            status_code=404,
        )
    page = Path(__file__).parent / "static" / "ssh_terminal.html"
    return Response(
        content=page.read_text(encoding="utf-8"),
        media_type="text/html; charset=utf-8",
        # A console for opening shells is never worth serving from a cache.
        headers={"Cache-Control": "no-store"},
    )


# Only these, by exact name: the directory holds a page and a vendored terminal
# emulator, and a path parameter here would be a file-read primitive.
_SSH_ASSETS = {
    "xterm.js": "text/javascript; charset=utf-8",
    "xterm.css": "text/css; charset=utf-8",
    "xterm.LICENSE": "text/plain; charset=utf-8",
}


@app.get("/ssh/assets/{name}")
async def ssh_terminal_asset(name: str) -> Response:
    """xterm.js and its stylesheet, for the console's terminal mode.

    Vendored into this service rather than loaded from a CDN: the page must work on a
    machine with no internet, and a terminal is not something to hand to a third
    party's script host.
    """
    media_type = _SSH_ASSETS.get(name)
    if not media_type or not ssh_terminal.terminal_enabled():
        return JSONResponse({"ok": False, "error": "Not found."}, status_code=404)
    asset = Path(__file__).parent / "static" / name
    return Response(
        content=asset.read_bytes(),
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


# --- saved SSH connections -------------------------------------------------------------


def _ssh_app_home() -> str:
    """Where the connection store lives — the same app home the transcript uses."""
    return core().llm_service.app_home


@app.get("/api/ssh/connections")
async def api_ssh_connections() -> dict:
    """Saved connections, the operator's ~/.ssh keys, and their config aliases.

    All three in one response because the picker shows all three together, and two
    of them are free to read. Passwords and passphrases are never included — only
    booleans saying whether one is stored.
    """
    from . import ssh_connections

    home = _ssh_app_home()
    connections, keys, hosts = await asyncio.gather(
        asyncio.to_thread(ssh_connections.list_connections, home),
        asyncio.to_thread(ssh_connections.list_keys, home),
        asyncio.to_thread(ssh_connections.list_config_hosts),
    )
    return {
        "ok": True,
        "connections": connections,
        "keys": keys,
        "configHosts": hosts,
        "authMethods": list(ssh_connections.AUTH_METHODS),
        "hostKeyPolicies": list(ssh_connections.HOST_KEY_POLICIES),
    }


@app.post("/api/ssh/connections")
async def api_create_ssh_connection(body: dict = Body(default={})) -> Response:
    from . import ssh_connections

    try:
        created = await asyncio.to_thread(
            ssh_connections.create, _ssh_app_home(), body or {}
        )
    except ValueError as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=400)
    default_log("info", "SSH connection saved", {"id": created["id"], "host": created["host"]})
    return JSONResponse({"ok": True, "connection": created})


@app.post("/api/ssh/connections/update")
async def api_update_ssh_connection(body: dict = Body(default={})) -> Response:
    from . import ssh_connections

    try:
        updated = await asyncio.to_thread(
            ssh_connections.update, _ssh_app_home(), str(body.get("id") or ""), body or {}
        )
    except ValueError as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=400)
    except LookupError as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=404)
    return JSONResponse({"ok": True, "connection": updated})


@app.post("/api/ssh/connections/delete")
async def api_delete_ssh_connection(body: dict = Body(default={})) -> Response:
    from . import ssh_connections

    removed = await asyncio.to_thread(
        ssh_connections.delete, _ssh_app_home(), str(body.get("id") or "")
    )
    if not removed:
        return JSONResponse({"ok": False, "error": "No such connection."}, status_code=404)
    default_log("info", "SSH connection deleted", {"id": str(body.get("id") or "")})
    return JSONResponse({"ok": True})


@app.post("/api/ssh/keys")
async def api_upload_ssh_key(body: dict = Body(default={})) -> Response:
    """Take a private key from the browser and keep it for future connections.

    The server's own ~/.ssh is the *server's*: on a deployed instance it holds the
    box's keys, not the operator's, so without this there is no way to reach a
    machine the box was never set up for. The uploaded key is written private and
    then behaves exactly like one already in ~/.ssh — named by path, never read
    back, never returned.
    """
    from . import ssh_connections

    try:
        saved = await asyncio.to_thread(
            ssh_connections.save_uploaded_key,
            _ssh_app_home(),
            str(body.get("name") or ""),
            str(body.get("content") or ""),
        )
    except ValueError as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=400)
    except OSError as error:
        return JSONResponse({"ok": False, "error": f"Could not store the key: {error}"}, status_code=500)
    # The name, never the key. This line goes to a log file.
    default_log("info", "SSH key uploaded", {"name": saved["name"]})
    return JSONResponse({"ok": True, "key": saved})


@app.post("/api/ssh/keys/delete")
async def api_delete_ssh_key(body: dict = Body(default={})) -> Response:
    """Delete an uploaded key. Keys in the server's own ~/.ssh are never touched."""
    from . import ssh_connections

    removed = await asyncio.to_thread(
        ssh_connections.delete_uploaded_key, _ssh_app_home(), str(body.get("path") or "")
    )
    if not removed:
        return JSONResponse(
            {"ok": False, "error": "No such uploaded key. Keys from the server's own "
                                   "~/.ssh cannot be deleted from here."},
            status_code=404,
        )
    return JSONResponse({"ok": True})


@app.post("/api/ssh/connections/test")
async def api_test_ssh_connection(body: dict = Body(default={})) -> Response:
    """Try the connection and report what happened, without opening a chat.

    The equivalent of an SSH client's "Test" button: the failures worth catching
    here — a wrong account, an unreadable key, a changed host key — are all ones the
    operator can only otherwise discover by starting a chat and watching it fail.
    """
    from . import ssh_connections, ssh_terminal

    try:
        ssh_terminal.ensure_available()
    except ssh_terminal.TerminalDisabled as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=403)

    identifier = str(body.get("id") or "")
    try:
        if identifier:
            settings = ssh_connections.connection_settings(_ssh_app_home(), f"saved:{identifier}")
        else:
            settings = ssh_connections._clean(body or {})
            settings = {
                key: value for key, value in settings.items()
                if key in ssh_connections.EDITABLE_FIELDS and key != "name"
            }
    except ValueError as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=400)

    def probe() -> dict:
        from .ssh_runtime import SshRuntime

        return SshRuntime(settings).get_status()

    try:
        status = await asyncio.to_thread(probe)
    except LookupError as error:
        return JSONResponse({"ok": False, "error": str(error)}, status_code=400)
    return JSONResponse({
        "ok": bool(status.get("success")),
        "status": status.get("status") or "",
        "error": status.get("error") or "",
    })


@app.post("/api/llm/ssh-secret")
async def api_send_ssh_secret(body: dict = Body(default={})) -> Response:
    """Answer a password prompt in an SSH chat.

    A separate route from send-message because the secret must not be recorded:
    the transcript gets a masked placeholder and the logs get the length, never the
    value. Nothing here echoes it back either — the reply returned is whatever the
    remote said next.
    """
    instance = core()
    result = await asyncio.to_thread(
        instance.llm_service.send_ssh_secret,
        str(body.get("target") or ""),
        str(body.get("secret") or ""),
    )
    if result.get("ok"):
        state.hub.publish({"type": "llm-message", **result})
    return JSONResponse(result, status_code=200 if result.get("ok") else 400)


@app.get("/api/ssh/sessions")
async def api_ssh_sessions(request: Request) -> Response:
    """What SSH terminals are open right now. Never includes credentials."""
    return JSONResponse({
        "enabled": ssh_terminal.terminal_enabled(),
        "maxSessions": ssh_terminal.max_sessions(),
        "sessions": ssh_terminal.sessions.snapshot(),
    })


@app.get("/")
async def api_root() -> Response:
    """API index. Browser UI lives on the original web endpoint, not this process."""
    if _serve_ui():
        return _send_file(_static_files()["/"])
    return JSONResponse(
        {
            "ok": True,
            "service": "subjective_devagents_fastapi",
            "docs": "/docs",
            "openapi": "/openapi.json",
            "web": _web_ui_url(),
        }
    )


# --- static UI -------------------------------------------------------------------------


def _static_files() -> dict[str, Path]:
    """Path -> absolute file, an explicit allowlist rather than a generic "serve anything
    under these directories" rule, so a request can never walk outside the handful of
    files this app actually ships to the browser."""
    root = state.client_root
    web = root / "web"
    src = root / "src"
    return {
        "/": web / "index.html",
        "/index.html": web / "index.html",
        "/webBridge.js": web / "webBridge.js",
        "/firebaseAuth.js": web / "firebaseAuth.js",
        "/bootstrap.js": web / "bootstrap.js",
        "/auth.css": web / "auth.css",
        "/fit-app.js": web / "fit-app.js",
        "/contextMenu.css": web / "contextMenu.css",
        "/layout.css": web / "layout.css",
        "/terminal.html": web / "terminal.html",
        "/terminalWebBridge.js": web / "terminalWebBridge.js",
        "/styles.css": src / "styles.css",
        "/terminal.css": src / "terminal.css",
        "/messageRenderer.js": src / "messageRenderer.js",
        "/taggyClient.js": src / "taggyClient.js",
        "/llmModelSelector.js": web / "llmModelSelector.js",
        "/renderer.js": src / "renderer.js",
        "/terminal-renderer.js": src / "terminal-renderer.js",
    }


def _stamp_api_base(html: str) -> str:
    """Rewrite the page's API origin at serve time.

    The bundle ships a default in <meta name="devagents-api">, but which backend a page
    should talk to is a property of the deployment, not of the checkout: the same files are
    served both by a split deployment (page and API on different hosts) and by this process
    when it serves the UI itself. Baking one hostname into the file makes the second case
    wrong in the worst way — the page would drive some *other* machine's agent CLIs.

    SUBJECTIVE_DEVAGENTS_PUBLIC_API sets it explicitly. Empty (the default when this process
    serves the UI) means same-origin, so the page talks to whichever backend served it,
    which is this one. The CSP is rewritten to match, since connect-src must name the origin
    or the browser blocks the call before sending it.
    """
    import re

    configured = os.environ.get("SUBJECTIVE_DEVAGENTS_PUBLIC_API")
    if configured is None:
        return html
    base = configured.strip().rstrip("/")
    out = re.sub(
        r'(<meta\s+name="devagents-api"\s+content=")[^"]*(")',
        lambda match: f"{match.group(1)}{base}{match.group(2)}",
        html,
        count=1,
    )
    # Keep connect-src in step with whatever the meta tag now names. Anchor this to the CSP
    # meta tag rather than to the first "connect-src" in the file: the page explains the
    # directive in a comment above it, and matching that instead rewrote the prose and left
    # the real policy untouched — which fails open, since the page then looks configured
    # while the browser still blocks the call.
    def fix_csp_tag(tag_match: "re.Match[str]") -> str:
        def fix_directive(directive_match: "re.Match[str]") -> str:
            directive = re.sub(
                r"\s*https?://[^\s;]+",
                lambda match: match.group(0) if match.group(0).strip() in {
                    "https://identitytoolkit.googleapis.com", "https://securetoken.googleapis.com",
                    "https://www.googleapis.com",
                    # Cloudflare injects its Web Analytics beacon into every HTML response on
                    # the zone; the beacon posts its measurements to this origin. Dropping it
                    # here would leave script-src allowing the script and connect-src blocking
                    # what it sends, which is the CSP violation the browser logs complain about.
                    "https://cloudflareinsights.com",
                } else "", directive_match.group(1),
            ).rstrip()
            return f"{directive} {base};" if base else f"{directive};"

        return re.sub(r"(connect-src[^;\"]*);", fix_directive, tag_match.group(0), count=1)

    return re.sub(
        r'<meta\s+http-equiv="Content-Security-Policy"[^>]*>',
        fix_csp_tag,
        out,
        count=1,
        flags=re.IGNORECASE,
    )


def _firebase_auth_origin() -> str:
    domain = os.environ.get("FIREBASE_AUTH_DOMAIN", "").strip().rstrip("/")
    if not domain:
        return ""
    if domain.startswith("http://") or domain.startswith("https://"):
        return domain
    return f"https://{domain}"


def _stamp_firebase_origin(html: str) -> str:
    """Add this installation's Firebase auth host to CSP. The checkout names none."""
    import re

    origin = _firebase_auth_origin()
    if not origin or origin in html:
        return html

    def add_origin(tag_match: "re.Match[str]") -> str:
        tag = tag_match.group(0)

        def insert(directive: str, text: str) -> str:
            return re.sub(
                rf"({directive}[^;\"]*)(;)",
                lambda match: f"{match.group(1)} {origin}{match.group(2)}",
                text,
                count=1,
            )

        return insert("frame-src", insert("connect-src", tag))

    return re.sub(
        r'<meta\s+http-equiv="Content-Security-Policy"[^>]*>',
        add_origin,
        html,
        count=1,
        flags=re.IGNORECASE,
    )


def _stamp_html(html: str) -> str:
    """Replace the static placeholder so View Source / curl shows the live git SHAs."""
    import re

    out = _stamp_firebase_origin(_stamp_api_base(str(html)))
    stamp_comment = deploy_stamp_comment()
    if "DEVAGENTS_DEPLOY_VERSION" in out:
        out = out.replace("DEVAGENTS_DEPLOY_VERSION", state.deploy_version)
    if "DEVAGENTS_INSTANCE_ID" in out:
        out = out.replace("DEVAGENTS_INSTANCE_ID", state.instance_id)
    # Always inject a machine-readable comment. The shipped index.html already
    # contains DEVAGENTS_DEPLOY_VERSION, so the previous "only when the
    # placeholder is absent" branch never ran in production — curl of / showed
    # no commit id.
    if not re.search(r"<!-- devagents-deploy version=\S+", out) and re.search(r"<!doctype html>", out, flags=re.IGNORECASE):
        out = re.sub(
            r"<!doctype html>",
            lambda match: f"{match.group(0)}\n{stamp_comment}",
            out,
            count=1,
            flags=re.IGNORECASE,
        )

    def stamp_tag(match: "re.Match[str]") -> str:
        attrs = match.group(1)
        if "data-devagents-version=" in attrs:
            attrs = re.sub(r'\sdata-devagents-version="[^"]*"', f' data-devagents-version="{state.deploy_version}"', attrs)
        else:
            attrs = f'{attrs} data-devagents-version="{state.deploy_version}"'
        if "data-devagents-instance=" in attrs:
            attrs = re.sub(r'\sdata-devagents-instance="[^"]*"', f' data-devagents-instance="{state.instance_id}"', attrs)
        else:
            attrs = f'{attrs} data-devagents-instance="{state.instance_id}"'
        return f"<html{attrs}>"

    return re.sub(r"<html\b([^>]*)>", stamp_tag, out, count=1, flags=re.IGNORECASE)


def _send_file(file_path: Path, is_asset: bool = False) -> Response:
    try:
        data = file_path.read_bytes()
    except OSError:
        return Response(content="Not found", status_code=404, media_type="text/plain")
    extension = file_path.suffix.lower()
    body = data
    if extension == ".html":
        body = _stamp_html(data.decode("utf-8")).encode("utf-8")
    elif extension == ".js" and b"DEVAGENTS_DEPLOY_VERSION" in data:
        # bootstrap.js carries the ?v= tags for the scripts it loads. Those were
        # hand-maintained constants that had not been bumped since 2026-09-11, so every
        # renderer change after that reached the origin and was still served from
        # Cloudflare's edge and from browsers' own caches. Stamping the live deploy
        # version makes each deploy a new URL, which is the only thing those caches key on.
        body = data.decode("utf-8").replace("DEVAGENTS_DEPLOY_VERSION", state.deploy_version).encode("utf-8")
    headers = {
        # no-store everywhere: index.html, renderer.js and layout.css ship as a matched
        # set; a cached renderer.js against a newer index.html renders nothing.
        "Cache-Control": "public, max-age=300" if is_asset else "no-store",
        "X-DevAgents-Version": state.deploy_version,
    }
    if extension == ".html":
        headers["Content-Security-Policy"] = FRAME_ANCESTORS
    media_type = MIME_TYPES.get(extension) or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    return Response(content=body, media_type=media_type, headers=headers)


@app.get("/{path:path}")
async def serve_static(path: str) -> Response:
    if not _serve_ui():
        return JSONResponse(
            status_code=404,
            content={"ok": False, "error": "Not found", "docs": "/docs", "web": _web_ui_url()},
        )
    pathname = f"/{path}"
    target = _static_files().get(pathname)
    if target:
        return _send_file(target)

    # /assets/** mirrors the client's assets/ directory (vendored libs, icons) — the only
    # tree served generically, fenced to assets_dir by a resolved-path containment check
    # so `/assets/../../etc/passwd`-style traversal cannot escape it.
    if pathname.startswith("/assets/"):
        assets_dir = (state.client_root / "assets").resolve()
        resolved = (assets_dir / pathname[len("/assets/") :]).resolve()
        if resolved == assets_dir or str(resolved).startswith(str(assets_dir) + os.sep):
            return _send_file(resolved, is_asset=True)
    return Response(content="Not found", status_code=404, media_type="text/plain")


@app.exception_handler(Exception)
async def unhandled_error(request: Request, error: Exception) -> JSONResponse:
    default_log("error", "API handler failed", {"route": str(request.url.path), "message": str(error)})
    response = JSONResponse(status_code=400, content={"ok": False, "error": str(error)})
    response.headers.setdefault("X-DevAgents-Version", state.deploy_version)
    response.headers.setdefault("X-DevAgents-Backend-Version", state.backend_version)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.post('/api/collaboration/execute')
async def api_collaboration_execute(request: Request, body: dict = Body(...)):
    from .collaboration import execute
    from .language_models.contracts import ModelError
    started = time.monotonic()
    try:
        return await asyncio.to_thread(execute, core().llm_service, body)
    except ModelError as error:
        # The access log only said "409 Conflict"; the reason was visible nowhere on this server.
        binding = body.get('binding') if isinstance(body, dict) and isinstance(body.get('binding'), dict) else {}
        core().log('warning' if error.code != 'runtime_busy' else 'info', 'Collaboration dispatch refused', {
            'code': error.code, 'dispatchId': str(binding.get('dispatch_id') or '')[:80],
            'ms': int((time.monotonic() - started) * 1000)})
        # The message is a fixed, non-secret explanation (e.g. which Node version is missing).
        return JSONResponse(status_code=409, content={'ok': False, 'error': error.code, 'message': str(error)[:400]})


@app.post('/api/collaboration/attachments')
async def api_collaboration_attachments(request: Request, body: dict = Body(...)):
    from .collaboration import save_attachments
    from .language_models.contracts import ModelError
    claims = getattr(request.state, 'devagents_claims', {})
    owner = claims.get('sub')
    if not owner:
        return JSONResponse(status_code=401, content={'ok': False, 'error': 'firebase_identity_required'})
    try:
        reference = await asyncio.to_thread(save_attachments, core().llm_service, body.get('files', []), owner)
        return {'ok': True, 'reference': reference}
    except ModelError as error:
        return JSONResponse(status_code=422, content={'ok': False, 'error': error.code})
