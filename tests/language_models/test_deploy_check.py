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


def test_github_repository_reads_owner_and_name_from_common_remotes():
    for url in ('git@github.com:Acme/dash.git', 'https://github.com/Acme/dash.git', 'https://github.com/Acme/dash',
                'ssh://git@github.com/Acme/dash.git', 'https://x-access-token@github.com/Acme/dash.git'):
        assert deploy_check.github_repository(url) == 'Acme/dash', url
    assert deploy_check.github_repository('https://gitlab.com/Acme/dash.git') is None
    assert deploy_check.github_repository(None) is None


def test_failure_excerpt_keeps_the_reasons_not_the_noise():
    log = '\n'.join([
        '2026-12-13T22:36:11.1136541Z [team-map] failed to relay directory users: TypeError: bad URL',
        '2026-12-13T22:38:22.7275945Z \x1b[41m\x1b[1m FAIL \x1b[22m\x1b[49m test/a.test.ts > brand > border',
        '2026-12-13T22:38:22.7506641Z ##[error]AssertionError: border on card = 2.68:1: expected 2.67 to be >= 3',
        '2026-12-13T22:38:22.7528201Z ##[error]AssertionError: border on card = 2.68:1: expected 2.67 to be >= 3',
        '2026-12-13T22:38:22.7600000Z all good here',
    ])
    text = deploy_check.failure_excerpt(log)
    assert 'FAIL test/a.test.ts > brand > border' in text
    assert text.count('AssertionError: border on card') == 1
    assert 'all good here' not in text and '\x1b' not in text and '2026-12-13T' not in text


class _Response:
    def __init__(self, status=200, body=None, text='', headers=None):
        self.status_code, self._body, self.text, self.headers = status, body, text, headers or {}

    def json(self):
        return self._body


class _GitHub:
    """Answers the three Actions endpoints ci_status reads; records which requests carried the token."""

    def __init__(self, runs):
        self.runs, self.calls = runs, []

    def get(self, url, params=None, headers=None):
        self.calls.append((url, 'Authorization' in (headers or {})))
        if url.endswith('/actions/runs'):
            return _Response(body={'workflow_runs': self.runs})
        if url.endswith('/jobs'):
            return _Response(body={'jobs': [{'id': 9, 'name': 'Test', 'conclusion': 'failure',
                                             'steps': [{'name': 'Install', 'conclusion': 'success'},
                                                       {'name': 'Test', 'conclusion': 'failure'}]}]})
        if url.endswith('/actions/jobs/9/logs'):
            return _Response(302, headers={'location': 'https://blob.example.com/log?sig=1'})
        return _Response(text='##[error]AssertionError: contrast 2.68 below 3\n')


def test_ci_status_names_the_failed_step_and_its_errors_without_sending_the_token_to_the_blob():
    github = _GitHub([{'id': 5, 'name': 'Pipeline', 'status': 'completed', 'conclusion': 'failure',
                       'html_url': 'https://github.com/Acme/dash/actions/runs/5'}])
    state, detail = deploy_check.ci_status('Acme/dash', SHA, 'ghp_x', client=github)
    assert state == 'failed'
    assert 'workflow Pipeline' in detail and 'job Test: failed step Test' in detail
    assert 'AssertionError: contrast 2.68 below 3' in detail
    assert ('https://blob.example.com/log?sig=1', False) in github.calls


def test_ci_status_running_or_passing():
    assert deploy_check.ci_status('Acme/dash', SHA, 't', client=_GitHub(
        [{'id': 1, 'status': 'in_progress', 'conclusion': None}])) == ('running', None)
    assert deploy_check.ci_status('Acme/dash', SHA, 't', client=_GitHub(
        [{'id': 1, 'status': 'completed', 'conclusion': 'success'}])) == (None, None)
    assert deploy_check.ci_status('Acme/dash', SHA, None) == (None, None)


def test_ci_status_reports_a_run_that_never_left_the_queue():
    github = _GitHub([{'id': 7, 'name': 'Pipeline', 'status': 'queued', 'conclusion': None,
                       'html_url': 'https://github.com/Acme/app/actions/runs/7'}])
    state, detail = deploy_check.ci_status('Acme/app', SHA, 't', client=github)
    assert state == 'queued'
    assert 'CI never started' in detail and 'runs-on' in detail


def test_a_ci_run_still_queued_when_the_wait_ends_is_not_deployed():
    now = [0.0]
    lines = deploy_check.verify(
        [('app', URL, 'commit', SHA)], wait=30, interval=15,
        read=lambda *_: OLD, sleep=lambda s: now.__setitem__(0, now[0] + s),
        clock=lambda: now[0],
        ci=lambda sha: ('queued', 'CI never started: workflow Pipeline is still queued'),
    )
    assert now[0] == 30
    assert lines[0].startswith(f'app NOT DEPLOYED: the CI run for {SHA[:12]} failed')
    assert 'CI never started' in lines[0]


def test_a_ci_run_that_starts_is_not_treated_as_stuck_in_the_queue():
    now = [0.0]
    states = iter([('queued', 'waiting'), ('running', None), ('running', None)])
    lines = deploy_check.verify(
        [('app', URL, 'commit', SHA)], wait=30, interval=15,
        read=lambda *_: OLD, sleep=lambda s: now.__setitem__(0, now[0] + s),
        clock=lambda: now[0],
        ci=lambda sha: next(states),
    )
    assert lines == [f'app not live yet: {URL} serves {OLD[:12]}, the push was {SHA[:12]}']


def test_a_failed_ci_run_ends_the_wait_and_tells_the_agent_why():
    now = [0.0]
    lines = deploy_check.verify([('dashboard', URL, 'commit', SHA)], wait=300, interval=15,
                                read=lambda *_: OLD, sleep=lambda s: now.__setitem__(0, now[0] + s),
                                clock=lambda: now[0], ci=lambda sha: ('failed', 'CI failed: workflow Pipeline\nboom'))
    assert now[0] == 0
    assert lines[0].startswith(f'dashboard NOT DEPLOYED: the CI run for {SHA[:12]} failed')
    assert 'Fix the failure and push again.' in lines[0] and lines[0].endswith('boom')


def test_the_deployment_wait_keeps_the_dispatch_alive(repo, monkeypatch):  # noqa: F811
    session = session_for(repo, OwnershipJournal())
    session.heartbeat_interval = 1.0
    sent = []
    monkeypatch.setattr(session, '_send_touch', lambda payload: sent.append(payload))
    clock = [100.0]
    monkeypatch.setattr('subjective_devagents_fastapi.channel_coordination.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('subjective_devagents_fastapi.channel_coordination.time.sleep',
                        lambda s: clock.__setitem__(0, clock[0] + s))
    session._last_touch = clock[0]
    session._deploy_wait_sleep(3.5)
    assert len(sent) == 3 and clock[0] == 103.5


def test_a_push_whose_ci_failed_is_not_reported_as_done(repo, monkeypatch):  # noqa: F811
    session = session_for(repo, OwnershipJournal())
    session.direct_deploys = [('dashboard', URL, 'commit', SHA)]
    session.direct_deploy_repos = {SHA: 'Acme/dash'}
    monkeypatch.setattr(session, '_ci_status', lambda sha: ('failed', 'CI failed: workflow Pipeline\nboom'))
    monkeypatch.setattr(deploy_check, 'live_commit', lambda url, field: OLD)
    report = session.direct_report('completed')
    assert session.deploy_failed is True
    assert f'dashboard NOT DEPLOYED: the CI run for {SHA[:12]} failed' in report and 'boom' in report


def test_a_later_turn_still_checks_the_deploy_of_an_earlier_push(repo, monkeypatch):  # noqa: F811
    (repo / '.subjective').mkdir()
    (repo / '.subjective' / 'deploy.json').write_text(MANIFEST)
    run(repo, 'git', 'add', '.')
    run(repo, 'git', 'commit', '-qm', 'earlier turn of the task')
    earlier = run(repo, 'git', 'rev-parse', 'HEAD')
    run(repo, 'git', 'push', '-q', 'origin', 'main')
    session = session_for(repo, OwnershipJournal())
    state = {'dispatches': {'d': {'task_id': 'T1'}, 'old': {'task_id': 'T1'}, 'other': {'task_id': 'T2'}},
             'commit_owners': {earlier: {'dispatch_id': 'old', 'repository': str(repo)},
                               OLD: {'dispatch_id': 'other', 'repository': str(repo)}}}
    real_call = session.call
    monkeypatch.setattr(session, 'call', lambda op, **kw: {'state': state} if op == 'snapshot' else real_call(op, **kw))
    monkeypatch.setattr(session, '_ci_status', lambda sha: ('failed', 'CI failed: boom') if sha == earlier else (None, None))
    monkeypatch.setattr(deploy_check, 'live_commit', lambda url, field: OLD)
    report = session.direct_report('completed')
    assert f'dashboard NOT DEPLOYED: the CI run for {earlier[:12]} failed' in report and session.deploy_failed

    # Someone pushed on top later and that build is live: the earlier commit is contained, so live.
    (repo / 'a.txt').write_text('later\n')
    run(repo, 'git', 'commit', '-qam', 'someone else')
    later = run(repo, 'git', 'rev-parse', 'HEAD')
    monkeypatch.setattr(deploy_check, 'live_commit', lambda url, field: later)
    session.deploy_failed = False
    report = session.direct_report('completed')
    assert f'dashboard live at {later[:12]}, which contains {earlier[:12]}' in report and not session.deploy_failed
