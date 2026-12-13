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
    assert ledger['publish']['default'] == 'push'
    assert [choice['value'] for choice in ledger['publish']['choices']] == ['off', 'commit', 'push']
    assert [spec['id'] for spec in entries['simple_v1']['parameters']] == ['agent']
    assert all(entry['parameters'] == [] for key, entry in entries.items() if key not in {'ledger_v1', 'simple_v1', 'crew_v1', 'manager_v1'})


def test_validation_fills_defaults_and_refuses_bad_values():
    request = TaskRequest(ROSTER, write_capable_agents=('ai_coder', 'ai_db'), write_required=True)
    metadata = LedgerV1.metadata
    assert validate_parameters(metadata, {}, request) == {'publish': 'push'}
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
    assert 'push origin HEAD:refs/heads/main' in ledger_turn_hooks(identity, {'publish': 'push'}).system()
    assert ledger_turn_hooks(identity, {'publish': 'bogus'}).publish == 'off'
    assert ledger_turn_hooks(identity).publish == 'push'
    assert 'Publishing' not in ledger_turn_hooks(identity, {'publish': 'off'}).system()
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
    (workspace / 'x').write_text('x')
    action, text = finish(turn)
    assert action == 'accept' and 'Publish is off for this chat' in text


def test_a_turn_that_changed_nothing_has_no_publish_footer(workspace):
    # TAGGY-3574: a verification turn ran git fetch (counted as a write) and changed nothing;
    # the footer still said "the changes are left uncommitted".
    turn = LedgerTurn(workspace=str(workspace))
    turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                         'criteria': [{'id': 'readme', 'text': 'readme', 'check': 'test -f README'}]})
    assert turn.before_tool('Bash', {'command': 'git fetch origin main -q'}) is None and turn.wrote
    action, text = finish(turn)
    assert action == 'accept' and 'Publish is off' not in text and '[pass] readme' in text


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
    assert action == 'accept' and 'committed on request, not on the main branch yet' in text and 'left uncommitted' not in text

    git('push', '-q', 'origin', 'HEAD:main', cwd=workspace / 'site')
    action, text = finish(turn)
    assert action == 'accept' and 'committed and pushed on request' in text


def run_finish(turn, text):
    seen = []
    async def no_review(_messages):
        raise AssertionError('no review')
    return asyncio.run(turn.finish(text, lambda command, seconds: real_run(command, seconds, cwd=turn.workspace),
                                   no_review, lambda kind, data: seen.append((kind, data)), 'm'))


def test_a_closing_question_to_the_person_is_sent_back_once(tmp_path):
    # TAGGY-3574: "Want me to re-verify the remaining three ..., or is confirming #1 all you needed?"
    turn = LedgerTurn(workspace=str(tmp_path))
    asked = 'Confirmed #1.\n\nWant me to re-verify the remaining three as well, or is #1 all you needed?'
    action, feedback = run_finish(turn, asked)
    assert action == 'continue' and 'Do not ask' in feedback
    action, text = run_finish(turn, asked)
    assert action == 'accept' and text == asked


@pytest.mark.parametrize('text', [
    'All four checks pass. Let me know if you would like a timing comparison on the live page.',
    'Done.\n\nWould you like me to deploy it too?',
    'Pushed.\n\nShould I also bump the superproject pointer?',
])
def test_offers_and_questions_that_hand_work_back_are_caught(text):
    from subjective_devagents_fastapi.ledger_turn import asks_back
    assert asks_back(text)


@pytest.mark.parametrize('text', [
    'Why was it slow? Each load waited for the previous one.\n\nFixed by loading them together.',
    'If you want end-to-end numbers, the deploy log has them.\n\nAll checks pass.',
])
def test_answers_that_do_not_ask_the_person_pass(text):
    from subjective_devagents_fastapi.ledger_turn import asks_back
    assert not asks_back(text)


def test_a_plan_with_a_manual_check_can_be_redone_before_any_change(tmp_path):
    # TAGGY-3574: "site responds 200" had no check, so the person was asked to check it.
    turn = LedgerTurn(workspace=str(tmp_path))
    first = turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                                 'criteria': [{'id': 'site_live', 'text': 'site responds 200', 'check': None}]})
    assert 'site_live have no check' in first and 'action=plan again' in first
    second = turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                                  'criteria': [{'id': 'site_live', 'text': 'site responds 200',
                                                'check': 'curl -sf https://example.com/'}]})
    assert second.startswith('Ledger recorded') and 'no check' not in second
    assert turn.original == turn.ledger.criteria and not turn.replans
    turn.before_tool('Write', {'file_path': str(tmp_path / 'x'), 'content': 'x'})
    assert 'LEDGER_EXISTS' in turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'],
                                                   'criteria': [{'id': 'a', 'text': 'a', 'check': 'test -f x'}]})


def test_a_crew_builder_footer_names_what_happens_after_the_review(workspace):
    # TAGGY-3575: Builder turns of a chat set to push said "Publish is off for this chat".
    from subjective_devagents_fastapi.crew_turn import CrewTurn
    turn = CrewTurn('build', workspace=str(workspace), publish='push').ledger
    turn.call('Ledger', {'action': 'plan', 'goal': 'g', 'steps': ['s'], 'size': 'small',
                         'criteria': [{'id': 'readme', 'text': 'readme', 'check': 'test -f README'}]})
    turn.before_tool('Write', {'file_path': str(workspace / 'x'), 'content': 'x'})
    (workspace / 'x').write_text('x')
    action, text = finish(turn)
    assert action == 'accept' and 'Publish is off' not in text
    assert 'after the Reviewer approves, the Crew commits and pushes' in text
