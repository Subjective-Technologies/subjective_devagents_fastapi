"""Credential-shaped text removed from what DevAgents stores and sends to the Chat API.

BAD_VALUE is the Chat API's own check (subjective_chat_api/coordination.py): keep the two in
step. A finish receipt is stored on this server until the journal answers it, so a token the
agent quoted in its reply used to sit in language_models.sqlite3 in plain text, and the Chat
API refused the receipt every time it was replayed (TAGGY-3639).
"""
from __future__ import annotations

import re

BAD_VALUE = re.compile(r'Bearer\s+(?![A-Z0-9_]+(?![A-Za-z0-9._~+/=-]))[A-Za-z0-9._~+/-]{8,}=*'
                       r'|-----BEGIN .*PRIVATE KEY|\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,})')
# BAD_VALUE matches a private key's header only; the key material follows it.
_PRIVATE_KEY_BLOCK = re.compile(r'-----BEGIN [^\n]*PRIVATE KEY-----.*?(?:-----END [^\n]*PRIVATE KEY-----|\Z)', re.S)
REDACTED = '[credential redacted]'


def redact(value):
    """The same structure with credential-shaped text replaced. Keys are kept as they are."""
    if isinstance(value, str):
        return BAD_VALUE.sub(REDACTED, _PRIVATE_KEY_BLOCK.sub(REDACTED, value))
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item) for item in value)
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    return value
