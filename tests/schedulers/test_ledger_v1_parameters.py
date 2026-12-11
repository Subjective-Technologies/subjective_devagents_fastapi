"""Strategy settings per chat (parameters) and ledger_v1's runtime-verified Publish setting."""
import asyncio
import json
import os
import subprocess
import time

import pytest

from subjective_devagents_fastapi.ledger_turn import LedgerTurn, ledger_turn_hooks
from subjective_devagents_fastapi.schedulers.api import PlanRequest, catalog, plan
from subjective_devagents_fastapi.schedulers.ledger_v1 import LedgerV1
from subjective_devagents_fastapi.schedulers.models import SchedulerError, TaskRequest, validate_parameters
from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1

ROSTER = ('ai_coder', 'ai_db', 'ai_git')


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ('COLLABORATION_DISABLED_SCHEDULERS', 'COLLABORATION_DEFAULT_DIRECT_AGENT'):
        monkeypatch.delenv(name, raising=False)


def test_catalog_declares_the_settings_of_the_new_strategies_only():
    entries = {entry['id']: entry for entry in json.loads(json.dumps(catalog()['schedulers']))}
    ledger = {spec['id']: spec for spec in entries['ledger_v1']['parameters']}
    assert ledger['agent']['kind'] == 'agent' and ledger['agent']['label'] == 'Owner'
    assert ledger['publish']['default'] == 'off'
    assert [choice['value'] for choice in ledger['publish']['choices']] == ['off', 'commit', 'push']
    assert [spec['id'] for spec in entries['simple_v1']['parameters']] == ['agent']
    assert all(entry['parameters'] == [] for key, entry in entries.items() if key not in {'ledger_v1', 'simple_v1', 'crew_v1'})


def test_validation_fills_defaults_and_refuses_bad_values():
    request = TaskRequest(ROSTER, write_capable_agents=('ai_coder', 'ai_db'), write_required=True)
    metadata = LedgerV1.metadata
    assert validate_parameters(metadata, {}, request) == {'publish': 'off'}
    assert validate_parameters(metadata, {'agent': 'ai_db', 'publish': 'push'}, request) == {
        'agent': 'ai_db', 'publish': 'push'}
    for values, code in [({'manager': 'ai_db'}, 'SCHEDULER_PARAMETER_INVALID'),
                         ({'agent': 'ai_gone'}, 'SCHEDULER_PARAMETER_INVALID'),
                         ({'agent': 'ai_git'}, 'SCHEDULER_PARAMETER_INVALID'),   # no write access
                         ({'publish': 'deploy'}, 'SCHEDULER_PARAMETER_INVALID')]:
        with pytest.raises(SchedulerError) as refused:
            validate_parameters(metadata, values, request)
        assert refused.value.code == code


def test_the_chosen_agent_starts_a_task_that_addresses_nobody():
    request = TaskRequest(ROSTER, coder_agents=('ai_coder',), implementation_owners=('ai_coder', 'ai_db'),
                          parameters={'agent': 'ai_db'})
    assert LedgerV1().start(request).agents == ('ai_db',)
    assert SimpleV1().start(request).agents == ('ai_db',)
    # An @mention still wins over the saved choice.
    addressed = TaskRequest(ROSTER, addressed=('ai_git',), parameters={'agent': 'ai_db'})
    assert LedgerV1().start(addressed).agents == ('ai_git',)


def test_plan_endpoint_validates_and_returns_the_settings():
    result = json.loads(json.dumps(plan(PlanRequest(
        agents=list(ROSTER), write_capable_agents=list(ROSTER), write_required=True, preference='ledger_v1',
        parameters={'agent': 'ai_git', 'publish': 'push'}))))
    assert result['decision']['agents'] == ['ai_git']
    assert result['parameters'] == {'agent': 'ai_git', 'publish': 'push'}
    refused = plan(PlanRequest(agents=list(ROSTER), preference='ledger_v1', parameters={'agent': 'ai_gone'}))
    assert refused.status_code == 409 and json.loads(refused.body)['error'] == 'SCHEDULER_PARAMETER_INVALID'
    # Strategies without settings answer as before, with an empty settings map.
    legacy = json.loads(json.dumps(plan(PlanRequest(agents=['ai_coder'], preference='simple_v1'))))
    assert legacy['parameters'] == {}


def test_hooks_read_the_publish_setting():
    identity = type('Identity', (), {'workspace': '/w'})()
    assert ledger_turn_hooks(identity, {'publish': 'push'}).publish == 'push'
    assert 'push origin HEAD:main' in ledger_turn_hooks(identity, {'publish': 'push'}).system()
    assert ledger_turn_hooks(identity, {'publish': 'bogus'}).publish == 'off'
    assert ledger_turn_hooks(identity).publish == 'off'
    assert 'Publishing' not in ledger_turn_hooks(identity).system()
    assert LedgerV1.execution_policy.turn_hooks(identity, {'publish': 'commit'}).publish == 'commit'


# --- publish against real Git repositories --------------------------------------------------

OLD = {'GIT_AUTHOR_DATE': '2020-01-01T00:00:00Z', 'GIT_COMMITTER_DATE': '2020-01-01T00:00:00Z'}


def git(*args, cwd, old=False):
    env = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't',
           'GIT_COMMITTER_EMAIL': 't@t', **(OLD if old else {})}
    subprocess.run(['git', '-c', 'protocol.file.allow=always', *args], cwd=cwd, env=env, check=True,
                   capture_output=True, text=True)


@pytest.fixture
def workspace(tmp_path):
    """A parent repository with a website submodule, both cloned from bare origins on main."""
    for name in ('site', 'parent'):
        seed = tmp_path / f'{name}-seed'
        seed.mkdir()
        git('init', '-q', '-b', 'main', cwd=seed)
        (seed / 'README').write_text(name)
        git('add', '.', cwd=seed)
        git('commit', '-qm', 'seed', cwd=seed, old=True)
        git('clone', '-q', '--bare', str(seed), str(tmp_path / f'{name}.git'), cwd=tmp_path)
    git('clone', '-q', str(tmp_path / 'parent.git'), 'work', cwd=tmp_path)
    work = tmp_path / 'work'
    git('submodule', 'add', '-q', str(tmp_path / 'site.git'), 'site', cwd=work)
    git('commit', '-qm', 'add site', cwd=work, old=True)
    git('push', '-q', 'origin', 'HEAD:main', cwd=work)
    return work


def real_run(command, _seconds, cwd=None):
    # Like the agent's Bash: checks run from the workspace.
    done = subprocess.run(['bash', '-c', command], capture_output=True, text=True, cwd=cwd)
    return done.stdout + done.stderr + (f'\n[exit code {done.returncode}]' if done.returncode else '')


def finish(turn):
    async def no_review(_messages):
        raise AssertionError('small change: no review')
    seen = []
    run = lambda command, seconds: real_run(command, seconds, cwd=turn.workspace)
    return asyncio.run(turn.finish('Done.', run, no_review, lambda kind, data: seen.append((kind, data)), 'm'))


def test_push_setting_is_verified_by_the_runtime(workspace):
    time.sleep(1)
    turn = LedgerTurn(workspace=str(workspace), publish='push')
    turn.call('Ledger', {'action': 'plan', 'goal': 'Form only', 'steps': ['edit'], 'size': 'small',
                         'criteria': [{'id': 'form', 'text': 'form page exists', 'check': 'test -f site/form.js'}]})
    turn.before_tool('Write', {'file_path': str(workspace / 'site/form.js'), 'content': 'x'})
    (workspace / 'site' / 'form.js').write_text('export default 1\n')

    action, feedback = finish(turn)
    assert action == 'continue' and 'Uncommitted changes' in feedback and 'site: ?? form.js' in feedback

    git('add', '.', cwd=workspace / 'site')
    git('commit', '-qm', 'TAGGY-1: form only', cwd=workspace / 'site')
    action, feedback = finish(turn)
    assert action == 'continue' and 'is not on origin/main' in feedback

    git('push', '-q', 'origin', 'HEAD:main', cwd=workspace / 'site')
    action, text = finish(turn)
    assert action == 'accept'
    assert '[pass] committed: site: committed' in text and '[pass] pushed: site:' in text and 'is on origin/main' in text


def test_commit_setting_without_a_commit_is_blocked_after_three_reminders(workspace):
    time.sleep(1)
    turn = LedgerTurn(workspace=str(workspace), publish='commit')
    turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                         'criteria': [{'id': 'readme', 'text': 'readme', 'check': 'test -f README'}]})
    turn.before_tool('Write', {'file_path': str(workspace / 'site/x'), 'content': 'x'})
    (workspace / 'site' / 'x').write_text('x')
    assert [finish(turn)[0] for _ in range(2)] == ['continue', 'continue']
    action, result = finish(turn)
    assert action == 'stop' and result.error_code == 'LEDGER_PUBLISH_FAILED'


def test_publish_off_leaves_changes_and_says_so(workspace):
    turn = LedgerTurn(workspace=str(workspace))
    turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                         'criteria': [{'id': 'readme', 'text': 'readme', 'check': 'test -f README'}]})
    turn.before_tool('Write', {'file_path': str(workspace / 'x'), 'content': 'x'})
    action, text = finish(turn)
    assert action == 'accept' and 'Publish is off for this chat' in text


def test_review_diff_still_shows_work_committed_inside_the_submodule(workspace):
    time.sleep(1)
    turn = LedgerTurn(workspace=str(workspace))
    (workspace / 'site' / 'README').write_text('changed\n')
    git('commit', '-qam', 'edit', cwd=workspace / 'site')
    diff = turn._diff(real_run)
    assert '+changed' in diff


def test_publish_off_footer_reports_a_commit_and_push_made_on_request(workspace):
    # TAGGY-3557: the person asked "commit push"; the footer still said "left uncommitted".
    time.sleep(1)
    turn = LedgerTurn(workspace=str(workspace))
    turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                         'criteria': [{'id': 'form', 'text': 'form', 'check': 'test -f site/form.js'}]})
    turn.before_tool('Write', {'file_path': str(workspace / 'site/form.js'), 'content': 'x'})
    (workspace / 'site' / 'form.js').write_text('export default 1\n')
    action, text = finish(turn)
    assert action == 'accept' and 'the changes are left uncommitted' in text

    git('add', '.', cwd=workspace / 'site')
    git('commit', '-qm', 'form', cwd=workspace / 'site')
    action, text = finish(turn)
    assert action == 'accept' and 'committed on request (not pushed)' in text and 'left uncommitted' not in text

    git('push', '-q', 'origin', 'HEAD:main', cwd=workspace / 'site')
    action, text = finish(turn)
    assert action == 'accept' and 'committed and pushed on request' in text
