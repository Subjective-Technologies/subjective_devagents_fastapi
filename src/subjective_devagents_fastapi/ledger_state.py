"""What ledger_v1 keeps for a whole task, across its turns, and how it reads the person's messages.

The ledger used to live in one turn: a turn that reached its time limit handed the task to a
successor that knew neither the plan nor what had been checked, with every counter back at zero
(TAGGY-3670, 2026-12-29/30: six executions, no confirmed result). `LedgerTurn.state()` is now
stored in the task's journal record through the ordinary checkpoint, and the next turn restores it.

Counters are an allowance: they accumulate over every turn, relaunch and hand-off, and only a new
message from the person starts a new one. The totals and the history are never reset.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess

SCHEMA = 1
SCHEDULER_ID = "ledger_v1"
# Agent time one task may use since the person last wrote (four 30-minute turns).
MAX_TASK_SECONDS = float(os.environ.get("LEDGER_MAX_TASK_SECONDS", "7200"))
# Turns in a row that reached their limit and changed nothing measurable.
MAX_IDLE_TURNS = int(os.environ.get("LEDGER_MAX_IDLE_TURNS", "2"))
# The journal refuses a larger state (task_lifecycle.SCHEDULER_STATE_LIMIT is 40 000 characters).
STATE_LIMIT = 36_000
KINDS = ("implementation", "test", "deployment", "acceptance")
ACCEPTANCE_PENDING = "FUNCTIONAL_ACCEPTANCE_PENDING"

# The request is about what a person sees or does in a browser.
_BROWSER_REQUEST = re.compile(
    r"\b(?:browser|web ?page|page|dashboard|website|iframe|embedded|screen|button|menu|modal|dialog|pop-?up|"
    r"sign(?:ed)?[- ]?in|log(?:ged)?[- ]?in|click(?:s|ed|ing)?|ui|navegador|p[aá]gina|pantalla|bot[oó]n)\b", re.I)
# A command that drives a browser. A header, a status code or a unit test does not.
_BROWSER_CHECK = re.compile(r"playwright|selenium|puppeteer|cypress|webdriver|chrom(?:e|ium)|firefox|\be2e\b", re.I)
# Commands that only read text or a response, whatever words they look for.
_READS_ONLY = re.compile(r"^\s*(?:cd\s+\S+\s*(?:&&|;)\s*)*(?:!\s*)?(?:grep|rg|curl|wget|test|\[|cat|git|ls|find|head|tail|jq|echo)\b|^\s*\[")
_FAILS = re.compile(
    r"\b(?:not|isn'?t|never|wasn'?t)\s+(?:\w+\s+){0,2}(?:fixed|working|solved|resolved|done)\b"
    r"|\b(?:doesn'?t|does not|didn'?t|did not|don'?t|won'?t|can'?t|cannot)\s+(?:\w+\s+){0,2}(?:work|show|open|load|fix|appear|download|sign|log)\b"
    r"|\bstill\s+(?:\w+\s+){0,4}(?:not|fail\w*|broken|show\w*|happen\w*|wrong|same|ask\w*|say\w*|see\w*|there|los\w+|get\w*)\b"
    r"|\b(?:same|the)\s+(?:problem|error|issue|bug)\s+(?:is\s+|as\s+)?(?:still|again|before|persists?|remains?|continues?)\b"
    r"|\bsame\s+(?:problem|error|issue|thing)\b|\b(?:it|that)\s+(?:fails|failed|is broken)\b"
    r"|\bno\s+(?:funciona|anda|est[aá]\s+arreglad\w+|se\s+arregl\w+)\b|\bsigue\s+(?:sin|igual|fallando|mal|pidiendo|mostrando)\b", re.I)
_WORKS = re.compile(
    r"\b(?:it\s+works|works\s+(?:now|fine|great|perfectly)|working\s+now|(?:it'?s|is|all)\s+(?:fixed|good|working)"
    r"|confirm(?:ed)?|verified|looks?\s+good|lgtm|ya\s+(?:funciona|anda)|funciona\s+(?:bien|perfecto)|qued[oó]\s+bien)\b", re.I)
_DOUBT = re.compile(r"\?|\b(?:not|n'?t|still|but|except|however|no|pero|sigue|if|when|unless|until|should|please)\b", re.I)
_SECRETISH = re.compile(r"Bearer\s+\S+|PRIVATE KEY|\b(?:sk-|gh[pousr]_)[A-Za-z0-9_-]{16,}"
                        r"|(?:token|secret|password|api[_-]?key)\s*[=:]\s*\S{6,}", re.I)


def reports_failure(text: str) -> bool:
    """The person says the delivered work does not do what they asked."""
    return bool(_FAILS.search(str(text or "")))


def confirms(text: str) -> bool:
    """The person plainly says it works. Any doubt, condition or question is not a confirmation."""
    text = str(text or "")
    return len(text) <= 300 and bool(_WORKS.search(text)) and not _DOUBT.search(text) and not reports_failure(text)


def browser_request(text: str) -> bool:
    return bool(_BROWSER_REQUEST.search(str(text or "")))


def browser_check(command) -> bool:
    return bool(command) and bool(_BROWSER_CHECK.search(str(command))) and not _READS_ONLY.search(str(command))


def storable(command):
    """False when a check would be withheld by the journal: it looks like it carries a credential."""
    return not _SECRETISH.search(str(command or ""))


def workspace_fingerprint(workspace: str, nested: str, timeout: float = 20.0) -> str:
    """Commits and file content of every repository in the task folder. '' when it cannot be read."""
    if not workspace or not os.path.isdir(workspace):
        return ""
    script = ("git rev-parse --is-inside-work-tree >/dev/null 2>&1 || exit 1; "
              f"for r in $({nested}); do echo \"$r $(git -C \"$r\" rev-parse HEAD 2>/dev/null)\"; "
              "git -C \"$r\" diff HEAD --ignore-submodules=all 2>/dev/null; "
              "git -C \"$r\" ls-files -z --others --exclude-standard 2>/dev/null "
              "| (cd \"$r\" && xargs -0 -r sha1sum 2>/dev/null); done | sha256sum")
    try:
        done = subprocess.run(["bash", "-c", script], cwd=workspace, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.split(" ", 1)[0][:16] if done.returncode == 0 else ""


def digest(*parts) -> str:
    return hashlib.sha256("\x1f".join(str(part) for part in parts).encode()).hexdigest()[:16]
