"""Deployment evidence for a verified push.

A repository whose CI deploys a branch declares where that build reports its commit, in
.subjective/deploy.json at the pushed commit:

    {"deploys": [{"name": "dashboard", "branch": "main",
                  "build_url": "https://dashboard.example.com/__build.json", "commit_field": "commit"}]}

After the push the runtime reads that URL until it serves the pushed commit (or the wait ends)
and the execution record says what it saw. Without a declaration the record keeps saying
"no verified deployment recorded": the runtime cannot know where an arbitrary repository goes.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import time
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)

MANIFEST = '.subjective/deploy.json'
MAX_TARGETS = 5
_SHA = re.compile(r'[0-9a-f]{7,40}')


def _seconds(name, default):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return float(default)
    return value if value >= 0 else float(default)


# How long the end of a turn waits for CI to put the pushed commit live, and how often it looks.
DEPLOY_WAIT = _seconds('COORDINATION_DEPLOY_WAIT', 300)
DEPLOY_INTERVAL = _seconds('COORDINATION_DEPLOY_INTERVAL', 15)


def _public_https(url):
    """Only public https hosts: the URL comes from repository content an agent can change."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or '').lower()
    if parts.scheme != 'https' or not host or host == 'localhost' or host.endswith(('.localhost', '.internal', '.local')):
        return False
    try:
        ipaddress.ip_address(host)
        return False                     # IP literals could reach internal services
    except ValueError:
        return '.' in host


def targets(manifest_text, branch):
    """The declared deployments of `branch`, from the manifest text at the pushed commit."""
    try:
        data = json.loads(manifest_text or '')
    except ValueError:
        return []
    entries = data.get('deploys') if isinstance(data, dict) else None
    found = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or str(entry.get('branch') or '') != branch:
            continue
        url = str(entry.get('build_url') or '')
        if not _public_https(url):
            continue
        found.append({'name': str(entry.get('name') or urlsplit(url).hostname)[:60], 'url': url,
                      'field': str(entry.get('commit_field') or 'commit')[:60]})
    return found[:MAX_TARGETS]


def live_commit(url, field, timeout=10.0):
    """The commit the build at `url` reports, or None when it cannot be read."""
    try:
        response = httpx.get(url, timeout=timeout, follow_redirects=False,
                             headers={'Cache-Control': 'no-cache', 'Accept': 'application/json'})
        if response.status_code != 200:
            return None
        value = response.json()
        for key in field.split('.'):
            value = value.get(key) if isinstance(value, dict) else None
    except (httpx.HTTPError, ValueError):
        return None
    value = str(value or '').strip().lower()
    return value if _SHA.fullmatch(value) else None


def _same(live, sha):
    return bool(live) and (live.startswith(sha.lower()) or sha.lower().startswith(live))


def verify(pending, wait=None, interval=None, read=None, sleep=time.sleep, clock=time.monotonic):
    """One line per declared deployment of the pushed commits: live, not live yet, or unreadable."""
    wait = DEPLOY_WAIT if wait is None else wait
    interval = DEPLOY_INTERVAL if interval is None else interval
    read = read or live_commit
    seen = {}
    deadline = clock() + wait
    while True:
        for key, (_name, url, field, sha) in enumerate(pending):
            if not _same(seen.get(key), sha):
                seen[key] = read(url, field)
        if all(_same(seen.get(key), item[3]) for key, item in enumerate(pending)) or clock() >= deadline:
            break
        sleep(max(0.0, min(interval, deadline - clock())))
    lines = []
    for key, (name, url, _field, sha) in enumerate(pending):
        live = seen.get(key)
        if _same(live, sha):
            lines.append(f'{name} live at {sha[:12]} ({url})')
        elif live:
            lines.append(f'{name} not live yet: {url} serves {live[:12]}, the push was {sha[:12]}')
        else:
            lines.append(f'{name} could not be checked ({url} did not report a commit)')
    return lines
