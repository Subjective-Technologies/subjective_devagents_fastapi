"""Deployment evidence after a verified push: the execution record says what the live build serves."""
import json

import pytest

from subjective_devagents_fastapi import deploy_check, publication_scope as scope
from test_publication_scope import OwnershipJournal, repo, run, session_for  # noqa: F401  (fixture)

SHA = '7ed9f8dad3070afda329cfd7521601d466183a9a'
OLD = '031a5cf0000000000000000000000000000000aa'
URL = 'https://dashboard.example.com/__build.json'
MANIFEST = json.dumps({'deploys': [{'name': 'dashboard', 'branch': 'main', 'build_url': URL, 'commit_field': 'commit'}]})


def test_targets_keep_the_pushed_branch_and_public_https_only():
    text = json.dumps({'deploys': [
        {'name': 'dashboard', 'branch': 'main', 'build_url': URL},
        {'name': 'preview', 'branch': 'dev', 'build_url': 'https://dev.example.com/__build.json'},
        {'name': 'inside', 'branch': 'main', 'build_url': 'https://127.0.0.1:8317/v1/models'},
        {'name': 'plain', 'branch': 'main', 'build_url': 'http://dashboard.example.com/__build.json'},
        {'name': 'local', 'branch': 'main', 'build_url': 'https://localhost/__build.json'},
    ]})
    assert deploy_check.targets(text, 'main') == [{'name': 'dashboard', 'url': URL, 'field': 'commit'}]
    assert deploy_check.targets('not json', 'main') == [] and deploy_check.targets(None, 'main') == []


def test_verify_waits_until_the_build_serves_the_push():
    served = iter([OLD, OLD, SHA])
    now = [0.0]
    lines = deploy_check.verify([('dashboard', URL, 'commit', SHA)], wait=300, interval=15,
                                read=lambda url, field: next(served), sleep=lambda s: now.__setitem__(0, now[0] + s),
                                clock=lambda: now[0])
    assert lines == [f'dashboard live at {SHA[:12]} ({URL})'] and now[0] == 30


def test_verify_says_not_live_or_unreadable_when_the_wait_ends():
    now = [0.0]
    tick = dict(sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert deploy_check.verify([('dashboard', URL, 'commit', SHA)], wait=60, interval=15,
                               read=lambda *_: OLD, **tick) == [
        f'dashboard not live yet: {URL} serves {OLD[:12]}, the push was {SHA[:12]}']
    assert deploy_check.verify([('dashboard', URL, 'commit', SHA)], wait=0, read=lambda *_: None, **tick) == [
        f'dashboard could not be checked ({URL} did not report a commit)']


def test_live_commit_prints_only_a_commit_hash(monkeypatch):
    class Response:
        status_code = 200

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    monkeypatch.setattr(deploy_check.httpx, 'get', lambda *a, **k: Response({'commit': SHA.upper()}))
    assert deploy_check.live_commit(URL, 'commit') == SHA
    monkeypatch.setattr(deploy_check.httpx, 'get', lambda *a, **k: Response({'commit': 'secret-token-value'}))
    assert deploy_check.live_commit(URL, 'commit') is None


def test_a_push_of_a_declared_branch_reports_the_live_build(repo, monkeypatch):  # noqa: F811
    (repo / '.subjective').mkdir()
    (repo / '.subjective' / 'deploy.json').write_text(MANIFEST)
    run(repo, 'git', 'add', '.')
    run(repo, 'git', 'commit', '-qm', 'declare deploy')
    head = run(repo, 'git', 'rev-parse', 'HEAD')
    session = session_for(repo, OwnershipJournal())
    session._declared_deploys(str(repo), 'main', head, scope.git)
    session._declared_deploys(str(repo), 'other', head, scope.git)
    assert session.direct_deploys == [('dashboard', URL, 'commit', head)]
    monkeypatch.setattr(deploy_check, 'live_commit', lambda url, field: head)
    report = session.direct_report('completed')
    assert f'Deployment: dashboard live at {head[:12]} ({URL})' in report


def test_without_a_declaration_the_record_still_says_nothing_was_verified(repo):  # noqa: F811
    session = session_for(repo, OwnershipJournal())
    session._declared_deploys(str(repo), 'main', run(repo, 'git', 'rev-parse', 'HEAD'), scope.git)
    assert session.direct_deploys == []
    assert 'Deployment: no verified deployment recorded' in session.direct_report('completed')
