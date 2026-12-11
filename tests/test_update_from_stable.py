"""scripts/update_from_stable.sh: drain first, change the checkout only when nothing runs.

On 2026-12-11 the timer restarted over running turns after a 25-minute drain and cancelled
two TAGGY-3574 turns (service_restarted). A busy server now keeps its release and retries.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'update_from_stable.sh'
ENV = {'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}


def git(*args, cwd):
    return subprocess.run(['git', *args], cwd=cwd, env={**os.environ, **ENV}, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def server(tmp_path):
    seed = tmp_path / 'seed'
    seed.mkdir()
    git('init', '-q', '-b', 'main', cwd=seed)
    (seed / 'app.py').write_text('v1\n')
    git('add', '.', cwd=seed)
    git('commit', '-qm', 'v1', cwd=seed)
    git('clone', '-q', '--bare', str(seed), str(tmp_path / 'origin.git'), cwd=tmp_path)
    git('clone', '-q', str(tmp_path / 'origin.git'), 'api', cwd=tmp_path)
    (seed / 'app.py').write_text('v2\n')
    git('commit', '-qam', 'v2', cwd=seed)
    git('push', '-q', str(tmp_path / 'origin.git'), 'main', cwd=seed)
    git('tag', 'stable', cwd=seed)
    git('push', '-q', str(tmp_path / 'origin.git'), 'stable', cwd=seed)
    calls = tmp_path / 'calls'
    for name, body in {
        'drain': 'echo "drain DRAIN_MAX=$DRAIN_MAX $*" >>"$CALLS"; case "$*" in *--cancel*) exit 0;; esac; exit "${DRAIN_EXIT:-0}"',
        'restart': 'echo "restart $*" >>"$CALLS"',
    }.items():
        path = tmp_path / name
        path.write_text(f'#!/usr/bin/env bash\n{body}\n')
        path.chmod(0o755)
    (tmp_path / 'ok').write_text('ok')
    return tmp_path


def update(server, **extra):
    env = {**os.environ, 'API_DIR': str(server / 'api'), 'STATUS_FILE': str(server / 'state' / 'update.json'),
           'DRAIN_CMD': str(server / 'drain'), 'RESTART_CMD': str(server / 'restart'), 'CALLS': str(server / 'calls'),
           'HEALTH_URL': f'file://{server}/ok', 'HEALTH_TRIES': '1', **extra}
    done = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True, text=True)
    calls = (server / 'calls').read_text().splitlines() if (server / 'calls').exists() else []
    status = json.loads((server / 'state' / 'update.json').read_text())
    return done.returncode, status, calls


def test_an_idle_server_updates_after_a_short_drain(server):
    code, status, calls = update(server)
    assert code == 0 and status['outcome'] == 'updated'
    assert (server / 'api' / 'app.py').read_text() == 'v2\n'
    assert calls == ['drain DRAIN_MAX=120 --no-restart', 'restart restart subjective-devagents-fastapi.service']
    assert not (server / 'state' / 'pending').exists()


def test_a_busy_server_keeps_its_release_and_retries_later(server):
    code, status, calls = update(server, DRAIN_EXIT='1')
    assert code == 0 and status['outcome'] == 'deferred'
    assert (server / 'api' / 'app.py').read_text() == 'v1\n'
    assert calls == ['drain DRAIN_MAX=120 --no-restart', 'drain DRAIN_MAX= --cancel']
    head, since = (server / 'state' / 'pending').read_text().split()
    assert head == git('rev-parse', 'HEAD', cwd=server / 'api') and abs(int(since) - time.time()) < 60

    # The next run keeps the first time it saw the update pending.
    (server / 'state' / 'pending').write_text(f'{head} 1000\n')
    update(server, DRAIN_EXIT='1', FORCE_AFTER=str(10 ** 12))
    assert (server / 'state' / 'pending').read_text().split() == [head, '1000']


def test_an_update_pending_too_long_waits_the_full_drain_then_restarts(server):
    update(server, DRAIN_EXIT='1')
    head = git('rev-parse', 'HEAD', cwd=server / 'api')
    (server / 'state' / 'pending').write_text(f'{head} {int(time.time()) - 30000}\n')
    (server / 'calls').unlink()
    code, status, calls = update(server)
    assert code == 0 and status['outcome'] == 'updated'
    assert calls[0] == 'drain DRAIN_MAX=1500 --no-restart --force'
    assert (server / 'api' / 'app.py').read_text() == 'v2\n'
