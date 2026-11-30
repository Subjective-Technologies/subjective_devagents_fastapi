"""The company's UML model on this server: /<company>/<company>/architecture/<company>.xmi.

DevAgents runs on the company's own server, so the file its business analyst and
architect agents write (workflow WORKFLOW_V2_PATHS: vm_root = /${company_name}/${company_name},
xmi_path = ${vm_root}/architecture/${company_name}.xmi) is a local file here. The
company is this server's company (auth.expected_company_name). A caller may name
the company it means, but only to have the call refused when that is another
company: the file is always this server's, so the route cannot be pointed at
another file.

Subjective UML reads the model with ``read_company_xmi`` and saves edits with
``write_company_xmi``. A save names the version it edited (``base_sha256``), so an
edit made on a stale copy cannot silently overwrite what the agents wrote since.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from xml.parsers import expat

from . import auth

MAX_BYTES = 16 * 1024 * 1024
_UNSAFE = re.compile(r"[^a-z0-9_]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Another model beside the company's, architecture/<name>.xmi: a plain file name.
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
# One save at a time in this process, so check-then-replace is not interleaved.
_WRITE_LOCK = threading.Lock()


def company_slug(name: str) -> str:
    """"CardNexia" -> "cardnexia". "Gordon Brothers" -> "gordon_brothers".

    The slug the company's clone paths use. Same rule as company_setup.sh:
    letters, digits and `_` stay, everything else (spaces, hyphens) becomes `_`.
    """
    slug = _UNSAFE.sub("_", (name or "").strip().lower()).strip("_")
    return "" if not slug or ".." in slug else slug[:80]


def company_root(company_name: str) -> Path | None:
    """/<company>/<company>: the company's clone on its own server (workflow vm_root)."""
    slug = company_slug(company_name)
    if not slug:
        return None
    # Tests point the root elsewhere; production reads from the filesystem root.
    root = Path(os.environ.get("SUBJECTIVE_DEVAGENTS_ARCHITECTURE_ROOT") or "/")
    return root / slug / slug


def xmi_path(company_name: str) -> Path | None:
    base = company_root(company_name)
    if base is None:
        return None
    return base / "architecture" / f"{base.name}.xmi"


def _workspace_clone() -> Path | None:
    """The repository this server's agents work in (SUBJECTIVE_DEVAGENTS_LLM_WORKSPACE).

    The platform server has no /<company>/<company> clone: its company's code is the
    monorepo checkout its agents are pointed at. Without this, every save there was
    404 company_folder_missing (TAGGY-3558) because the route never creates folders.
    """
    configured = os.environ.get("SUBJECTIVE_DEVAGENTS_LLM_WORKSPACE", "").strip()
    if not configured:
        return None
    folder = Path(configured)
    if not folder.is_absolute() or folder == Path("/") or not folder.is_dir():
        return None
    return folder


def model_path(company_name: str) -> Path | None:
    """Where this server keeps the company's model.

    ``/<company>/<company>/architecture/<company>.xmi`` when that clone exists (a
    company server). Otherwise, on a server whose agents work in a configured
    workspace, ``<workspace>/architecture/<company>.xmi``. Reads and saves use the same
    path, so a model saved here is the one the next load returns.
    """
    path = xmi_path(company_name)
    if path is None or path.parent.parent.is_dir():
        return path
    workspace = _workspace_clone()
    if workspace is None:
        return path
    return workspace / "architecture" / path.name


def _iso(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(seconds)))


def model_name(name) -> str | None:
    """The file stem for ``architecture/<name>.xmi``: "" for the company's own
    model, None when ``name`` is not a plain file name (no folders, no ``..``)."""
    if name is None:
        return ""
    if not isinstance(name, str):
        return None
    stem = name.strip()
    if not stem:
        return ""
    if stem.lower().endswith(".xmi"):
        stem = stem[:-4]
    if not _MODEL_NAME.fullmatch(stem) or ".." in stem:
        return None
    return stem


def _target(requested_company: str, name: str = "") -> tuple[int, dict] | tuple[str, Path]:
    """(company, path) for this server, or (status, body) refusing the call.

    ``name`` picks another model in the company's architecture folder,
    ``architecture/<name>.xmi`` (Subjective UML's code generation saves the model
    it generates from there); empty is the company's own model.
    """
    company = auth.expected_company_name()
    path = model_path(company)
    if path is None:
        return 503, {"ok": False, "error": "company_not_configured"}
    stem = model_name(name)
    if stem is None:
        return 400, {"ok": False, "error": "invalid_name"}
    if stem:
        path = path.parent / f"{stem}.xmi"
    requested = (requested_company or "").strip()
    if requested and company_slug(requested) != company_slug(company):
        # This server holds one company's files. Another company's model lives on its server.
        return 404, {"ok": False, "error": "company_mismatch", "company": company}
    return company, path


def read_company_xmi(requested_company: str = "") -> tuple[int, dict]:
    """(status, body). A read that ran is 200: found false when there is no file yet."""
    target = _target(requested_company)
    if isinstance(target[0], int):
        return target  # type: ignore[return-value]
    company, path = target
    shown = str(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        return 200, {"ok": True, "found": False, "path": shown}
    except PermissionError:
        return 200, {"ok": False, "error": "permission_denied", "path": shown}
    if not path.is_file():
        return 200, {"ok": True, "found": False, "path": shown}
    if info.st_size > MAX_BYTES:
        return 200, {"ok": False, "error": "file_too_large", "path": shown, "size": info.st_size}
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
    except PermissionError:
        return 200, {"ok": False, "error": "permission_denied", "path": shown}
    except OSError:
        return 200, {"ok": False, "error": "read_failed", "path": shown}
    if len(raw) > MAX_BYTES:
        return 200, {"ok": False, "error": "file_too_large", "path": shown, "size": len(raw)}
    return 200, {
        "ok": True,
        "found": True,
        "company": company,
        "path": shown,
        "size": len(raw),
        "modified_at": _iso(info.st_mtime),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "xmi_text": raw.decode("utf-8", errors="replace"),
    }


def xml_problem(raw: bytes) -> str:
    """Empty when ``raw`` is one well-formed XML document; otherwise why not.

    Entity declarations are refused: a model never needs them, and they are how
    an XML document expands to gigabytes or reads other files.
    """
    parser = expat.ParserCreate()

    def refuse_entity(*_args):
        raise ValueError("entity declarations are not allowed")

    parser.EntityDeclHandler = refuse_entity
    parser.UnparsedEntityDeclHandler = refuse_entity
    parser.ExternalEntityRefHandler = lambda *_args: 0
    try:
        parser.Parse(raw, True)
    except ValueError as error:
        return str(error)
    except expat.ExpatError as error:
        return f"not well-formed XML: {expat.ErrorString(error.code)} at line {error.lineno}"
    return ""


def _current_sha(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            return hashlib.sha256(handle.read(MAX_BYTES + 1)).hexdigest()
    except FileNotFoundError:
        return None


def write_company_xmi(xmi_text, base_sha256=None, requested_company: str = "", name="") -> tuple[int, dict]:
    """Save the model (or, with ``name``, ``architecture/<name>.xmi``). (status, body).

    ``base_sha256`` is the ``sha256`` the editor loaded: the save is refused with 409
    when the file has changed since. ``""`` means "I loaded no file": refused when
    one exists. ``None`` overwrites whatever is there.

    The write is atomic (a temporary file in the same folder, then a rename), so a
    reader never sees half a model. The file's mode is kept. The change is not
    committed; the company's agents version the clone.
    """
    target = _target(requested_company, name)
    if isinstance(target[0], int):
        return target  # type: ignore[return-value]
    company, path = target
    shown = str(path)
    if not isinstance(xmi_text, str) or not xmi_text.strip():
        return 400, {"ok": False, "error": "xmi_text_required", "path": shown}
    if base_sha256 is not None and (not isinstance(base_sha256, str)
                                    or (base_sha256 and not _SHA256.fullmatch(base_sha256))):
        return 400, {"ok": False, "error": "invalid_base_sha256", "path": shown}
    raw = xmi_text.encode("utf-8")
    if len(raw) > MAX_BYTES:
        return 413, {"ok": False, "error": "file_too_large", "path": shown, "size": len(raw)}
    problem = xml_problem(raw)
    if problem:
        return 400, {"ok": False, "error": "invalid_xmi", "detail": problem, "path": shown}
    clone = path.parent.parent
    if not clone.is_dir():
        # The company repository is cloned by the dashboard; this route does not create it.
        return 404, {
            "ok": False,
            "error": "company_folder_missing",
            "path": shown,
            "detail": f"{clone} does not exist on this server; clone the company repository there "
                      "or set SUBJECTIVE_DEVAGENTS_LLM_WORKSPACE",
        }
    with _WRITE_LOCK:
        try:
            current = _current_sha(path)
        except PermissionError:
            return 403, {"ok": False, "error": "permission_denied", "path": shown}
        except OSError:
            return 500, {"ok": False, "error": "read_failed", "path": shown}
        if base_sha256 is not None and (current or "") != base_sha256:
            return 409, {"ok": False, "error": "conflict", "path": shown, "sha256": current or ""}
        try:
            mode = path.stat().st_mode & 0o7777 if current is not None else 0o664
            path.parent.mkdir(exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            try:
                with os.fdopen(handle, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.chmod(temporary, mode)
                os.replace(temporary, path)
            except BaseException:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
                raise
        except PermissionError:
            return 403, {"ok": False, "error": "permission_denied", "path": shown}
        except OSError:
            return 500, {"ok": False, "error": "write_failed", "path": shown}
        info = path.stat()
    return 200, {
        "ok": True,
        "saved": True,
        "company": company,
        "path": shown,
        "size": len(raw),
        "modified_at": _iso(info.st_mtime),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "previous_sha256": current or "",
    }
