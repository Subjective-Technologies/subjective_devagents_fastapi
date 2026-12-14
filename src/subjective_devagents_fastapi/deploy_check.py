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


def _same_commit(live, sha):
    return bool(live) and (live.startswith(sha.lower()) or sha.lower().startswith(live))


_GITHUB_REMOTE = re.compile(r'(?:git@github\.com:|(?:ssh://git@|https://(?:[^/@]+@)?)github\.com/)'
                            r'([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}?)(?:\.git)?/?')
_ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
_STAMP = re.compile(r'^\d{4}-\d\d-\d\dT[\d:.]+Z ')
CI_FAILED = {'failure', 'timed_out', 'startup_failure'}
NOT_DEPLOYED = 'NOT DEPLOYED: the CI run'
CI_EXCERPT_LINES = 25
CI_EXCERPT_CHARS = 2500


def github_repository(remote_url):
    """owner/name of a github.com remote URL, or None."""
    match = _GITHUB_REMOTE.fullmatch((remote_url or '').strip())
    return match.group(1) if match else None


def failure_excerpt(log_text):
    """The lines of a failed job log that say why, most telling first: GitHub's error
    annotations, then test FAIL lines, then other error lines (a noisy test can print the
    same console error hundreds of times). Falls back to the end of the log."""
    ranked, seen = ([], [], []), set()
    for raw in (log_text or '').splitlines():
        line = ' '.join(_STAMP.sub('', _ANSI.sub('', raw)).split())
        if not line or line in seen:
            continue
        rank = (0 if line.startswith('##[error]') else 1 if re.search(r'(^| )FAIL |✗|×', line)
                else 2 if re.search(r'AssertionError|Error:|error TS\d', line) else None)
        if rank is not None:
            seen.add(line)
            ranked[rank].append(line.removeprefix('##[error]')[:300])
    lines = ranked[0] + ranked[1] + ranked[2]
    if not lines:
        lines = [' '.join(_STAMP.sub('', _ANSI.sub('', x)).split())[:300]
                 for x in (log_text or '').splitlines()[-CI_EXCERPT_LINES:]]
    return '\n'.join(lines[:CI_EXCERPT_LINES])[:CI_EXCERPT_CHARS]


def ci_status(repository, sha, token, client=None):
    """('failed', detail), ('running', None) or (None, None) for the GitHub Actions runs of `sha`.

    detail names the workflow, job and failed steps, then the error lines of the job log, so
    the agent that pushed can fix the failure instead of waiting for a deploy that never comes
    (TAGGY-3586, 2026-12-13: CI failed, the record only said 'not live yet')."""
    if not (repository and token):
        return None, None
    headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
               'User-Agent': 'Subjective-DevAgents'}
    base = 'https://api.github.com/repos/' + repository
    own = client is None
    client = client or httpx.Client(timeout=15, follow_redirects=False, trust_env=False)
    try:
        response = client.get(f'{base}/actions/runs', params={'head_sha': sha, 'per_page': 20}, headers=headers)
        if response.status_code != 200:
            return None, None
        runs = response.json().get('workflow_runs') or []
        failed = [run for run in runs if run.get('conclusion') in CI_FAILED]
        if not failed:
            pending = [run for run in runs if run.get('status') != 'completed']
            if not pending:
                return None, None
            started = [run for run in pending if run.get('status') not in {'queued', 'pending', 'waiting'}]
            if started:
                return 'running', None
            run = pending[0]
            detail = [f"CI never started: workflow {run.get('name') or '?'} is still {run.get('status') or 'queued'} "
                      f"({run.get('html_url') or ''}). Check runs-on labels and whether a matching runner is online."]
            jobs_response = client.get(f"{base}/actions/runs/{run['id']}/jobs", params={'per_page': 50}, headers=headers)
            jobs = (jobs_response.json().get('jobs') or []) if jobs_response.status_code == 200 else []
            labels = sorted({str(label) for job in jobs for label in (job.get('labels') or [])})
            if labels:
                detail.append('requested labels: ' + ', '.join(labels))
            waiting = [job.get('name') or '?' for job in jobs if job.get('status') in {'queued', 'pending', 'waiting'}]
            if waiting:
                detail.append('queued jobs: ' + ', '.join(waiting[:6]))
            return 'queued', '\n'.join(detail)
        run = failed[0]
        detail = [f"CI failed: workflow {run.get('name') or '?'} ({run.get('html_url') or ''})"]
        response = client.get(f"{base}/actions/runs/{run['id']}/jobs", params={'per_page': 50}, headers=headers)
        jobs = (response.json().get('jobs') or []) if response.status_code == 200 else []
        for job in [job for job in jobs if job.get('conclusion') in CI_FAILED][:2]:
            steps = [step.get('name') for step in job.get('steps') or [] if step.get('conclusion') in CI_FAILED]
            detail.append(f"job {job.get('name')}: failed step {', '.join(map(str, steps)) or '?'}")
            logs = client.get(f"{base}/actions/jobs/{job['id']}/logs", headers=headers)
            if logs.status_code in (301, 302, 303, 307, 308) and logs.headers.get('location', '').startswith('https://'):
                # Signed blob URL: the token must not travel with it.
                logs = client.get(logs.headers['location'], headers={'User-Agent': 'Subjective-DevAgents'})
            if logs.status_code == 200:
                detail.append(failure_excerpt(logs.text))
        return 'failed', '\n'.join(detail)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None, None
    finally:
        if own:
            client.close()


def verify(pending, wait=None, interval=None, read=None, sleep=time.sleep, clock=time.monotonic, ci=None,
           reached=None):
    """One line per declared deployment of the pushed commits: live, not live yet, or unreadable.

    `ci(sha)` returns ci_status() for a pushed commit: a failed CI run ends the wait for that
    deployment (it will never go live) and its error lines join the record. `reached(sha, live)`
    says whether a live build that is not `sha` already contains it (later pushes on the branch)."""
    wait = DEPLOY_WAIT if wait is None else wait
    interval = DEPLOY_INTERVAL if interval is None else interval
    read = read or live_commit
    seen, failures, queued = {}, {}, {}
    deadline = clock() + wait

    def _same(live, sha):
        return _same_commit(live, sha) or bool(live and reached and reached(sha, live))

    while True:
        for key, (_name, url, field, sha) in enumerate(pending):
            if not _same(seen.get(key), sha) and key not in failures:
                seen[key] = read(url, field)
                if ci and not _same(seen[key], sha):
                    state, detail = ci(sha)
                    if state == 'failed':
                        failures[key] = detail
                    elif state == 'queued':
                        queued[key] = detail
                    else:
                        queued.pop(key, None)
        if all(_same(seen.get(key), item[3]) or key in failures for key, item in enumerate(pending)) \
                or clock() >= deadline:
            break
        sleep(max(0.0, min(interval, deadline - clock())))
    lines = []
    for key, (name, url, _field, sha) in enumerate(pending):
        live = seen.get(key)
        if _same_commit(live, sha):
            lines.append(f'{name} live at {sha[:12]} ({url})')
        elif _same(live, sha):
            lines.append(f'{name} live at {live[:12]}, which contains {sha[:12]} ({url})')
        elif key in failures:
            lines.append(f'{name} {NOT_DEPLOYED} for {sha[:12]} failed, so {url} still serves '
                         f'{(live or "an older build")[:12]}. Fix the failure and push again.\n{failures[key]}')
        elif key in queued:
            lines.append(f'{name} {NOT_DEPLOYED} for {sha[:12]} failed, so {url} still serves '
                         f'{(live or "an older build")[:12]}. Fix the failure and push again.\n{queued[key]}')
        elif live:
            lines.append(f'{name} not live yet: {url} serves {live[:12]}, the push was {sha[:12]}')
        else:
            lines.append(f'{name} could not be checked ({url} did not report a commit)')
    return lines
