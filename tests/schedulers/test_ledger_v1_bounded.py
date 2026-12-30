"""ledger_v1: the ledger belongs to the task, and its limits end the task (TAGGY-3670)."""
import asyncio
import json

import pytest

from subjective_devagents_fastapi import ledger_state, ledger_turn
from subjective_devagents_fastapi.crew_turn import CrewTurn
from subjective_devagents_fastapi.language_models.contracts import ModelResult
from subjective_devagents_fastapi.ledger_turn import LedgerTurn, ledger_turn_hooks
from subjective_devagents_fastapi.schedulers.ledger_v1 import LedgerV1
from subjective_devagents_fastapi.schedulers.models import Action, Assignment, ExecutionOutcome

PIN = {'id': 'ledger_v1', 'version': '1.0.0'}
FAIL = 'mismatch\n[exit code 1]'
PLAN = {'action': 'plan', 'goal': 'value.txt says after', 'steps': ['write'], 'size': 'small',
        'criteria': [{'id': 'value', 'text': 'value.txt says after', 'check': 'grep -qx after value.txt'}]}
PAGE = 'The Download page of our dashboard still says "Sign in to Download" but I am signed in'
PAGE_PLAN = {'action': 'plan', 'goal': 'Download page works embedded in the dashboard', 'steps': ['fix'], 'size': 'small',
             'criteria': [{'id': 'unit', 'text': 'bridge tests pass', 'check': 'npx vitest run bridge', 'kind': 'test'},
                          {'id': 'csp', 'text': 'frame-ancestors allows the dashboard', 'check': 'curl -sI u | grep frame',
                           'kind': 'deployment'},
                          {'id': 'page', 'text': 'signed-in user sees downloads', 'check': None, 'kind': 'acceptance'}]}


def bounded(request='', **fields):
    turn = LedgerTurn(workspace='', bounded=True, publish='off', **fields)
    turn.restore({'person': {'request': request}}, {'id': 'd1'})
    return turn


def finish(turn, outputs, text='Done.', ask=None):
    queue = list(outputs)

    async def approve(_messages):
        return {'content': 'APPROVE'}, 'stop', {}
    return asyncio.run(turn.finish(text, lambda _command, _seconds: queue.pop(0) if queue else 'ok', ask or approve,
                                   lambda *_: None, 'm'))


def successor(turn, message='', by_person=False, dispatch='d2', status='DOING'):
    """The next turn of the task, from what the journal would hold (a JSON round trip)."""
    state = json.loads(json.dumps(turn.state()))
    nxt = LedgerTurn(workspace='', bounded=True, publish=turn.publish)
    nxt.restore({'scheduler_state': {'scheduler': PIN, 'state': state}, 'status': status,
                 'person': {'request': turn.request, 'message': message}},
                {'id': dispatch, 'auto_successor': not by_person})
    return nxt


def test_successor_keeps_the_ledger_counters_and_evidence():
    turn = bounded()
    turn.call('Ledger', {**PLAN, 'criteria': PLAN['criteria'] + [{'id': 'two', 'text': 'b', 'check': 'grep b b.txt'}]})
    turn.before_tool('Write', {'file_path': '/w/value.txt'})
    assert finish(turn, ['ok', FAIL])[0] == 'continue'
    nxt = successor(turn)
    assert nxt.ledger == turn.ledger and nxt.attempts == 1 and nxt.turns == 2 and nxt.wrote
    assert nxt.status['value']['status'] == 'passed' and nxt.status['two']['status'] == 'failed'
    assert nxt.status['value']['source'] == 'runtime' and nxt.status['value']['at']
    note = nxt.system()
    assert "This task's ledger (turn 2" in note and 'two [test] failed' in note and '1 of 8 check attempts' in note
    assert nxt.call('Ledger', PLAN).startswith('Error: LEDGER_EXISTS')
    # A turn that writes nothing can no longer end the task unchecked.
    assert finish(nxt, ['ok', FAIL])[0] == 'continue' and nxt.attempts == 2


def test_attempts_end_the_task_across_turns():
    turn = bounded()
    turn.call('Ledger', {**PLAN, 'criteria': [{'id': f'c{i}', 'text': 't', 'check': f'grep {i} f'} for i in range(10)]})
    turn.before_tool('Write', {'file_path': '/w/f'})
    for attempt in range(1, 9):
        verdict, value = finish(turn, ['ok'] * attempt + [FAIL] * (10 - attempt))
        if attempt < 8:
            assert verdict == 'continue'
            turn = successor(turn, dispatch=f'd{attempt + 1}')
    assert verdict == 'stop' and (value.status, value.error_code) == ('blocked', 'LEDGER_ATTEMPTS_EXHAUSTED')
    assert value.text.startswith('BLOCKED: checks still fail after 8 attempts') and '[FAIL] c9' in value.text


def test_stall_forces_one_replan_then_ends_the_task_across_turns():
    turn = bounded()
    turn.call('Ledger', PLAN)
    for _ in range(2):
        finish(turn, [FAIL])
    assert 'action=replan' in finish(turn, [FAIL])[1]
    replan = {**PLAN, 'action': 'replan', 'reason': 'wrong file'}
    assert turn.call('Ledger', replan).startswith('Ledger recorded')
    turn = successor(turn)
    assert turn.call('Ledger', {**replan, 'reason': 'again'}).startswith('Error: LEDGER_REPLAN_LIMIT')
    finish(turn, [FAIL])
    finish(turn, [FAIL])
    verdict, value = finish(turn, [FAIL])
    assert verdict == 'stop' and value.error_code == 'LEDGER_STALLED' and 'Re-planned: wrong file' in value.text


def test_reviews_end_the_task_across_turns():
    async def reject(_messages):
        return {'content': 'CHANGES\n1. wrong'}, 'stop', {}
    turn = bounded()
    turn.call('Ledger', {**PLAN, 'size': 'large'})
    turn.before_tool('Write', {'file_path': '/w/value.txt'})
    turn._diff = lambda run: '+new line\n'
    assert finish(turn, ['ok'], ask=reject)[0] == 'continue'
    turn = successor(turn)
    turn._diff = lambda run: '+new line\n'
    verdict, value = finish(turn, ['ok'], ask=reject)
    assert verdict == 'stop' and value.error_code == 'LEDGER_REVIEW_REJECTED' and '1. wrong' in value.text


def test_publish_attempts_accumulate_and_are_never_reset():
    turn = bounded()
    turn.publish = 'commit'
    turn.call('Ledger', PLAN)
    turn.before_tool('Write', {'file_path': '/w/value.txt'})
    dirty = 'Uncommitted changes:\n M value.txt\n[exit code 1]'
    assert finish(turn, ['ok', dirty])[0] == 'continue' and turn.publish_attempts == 0   # the normal request to publish
    for attempt in (1, 2):
        turn = successor(turn, dispatch=f'd{attempt}x')
        assert finish(turn, ['ok', dirty])[0] == 'continue' and turn.publish_attempts == attempt
    turn = successor(turn, dispatch='d9')
    verdict, value = finish(turn, ['ok', dirty])
    assert verdict == 'stop' and value.error_code == 'LEDGER_PUBLISH_FAILED' and 'Uncommitted changes' in value.text


def test_time_is_one_budget_over_all_turns(monkeypatch):
    monkeypatch.setattr(ledger_state, 'MAX_TASK_SECONDS', 3000.0)
    now = [100.0]
    turn = LedgerTurn(bounded=True, clock=lambda: now[0])
    turn.restore({}, {'id': 'd1'})
    turn.call('Ledger', PLAN)
    now[0] += 1800
    assert turn.at_limit() is None
    nxt = LedgerTurn(bounded=True, clock=lambda: now[0])
    nxt.restore({'scheduler_state': {'scheduler': PIN, 'state': turn.state()}}, {'id': 'd2', 'auto_successor': True})
    now[0] += 1800
    ended = nxt.at_limit('still looking')
    assert isinstance(ended, ModelResult) and ended.error_code == 'LEDGER_BUDGET_EXHAUSTED' and 'still looking' in ended.text
    assert nxt.state()['total_seconds'] == 3600.0
    # Inside a turn too: no further "continue" once the time is used.
    assert finish(nxt, [FAIL])[1].error_code == 'LEDGER_BUDGET_EXHAUSTED'


def test_a_limit_before_any_plan_is_reported_not_crashed(monkeypatch):
    monkeypatch.setattr(ledger_state, 'MAX_TASK_SECONDS', 0.0)
    ended = bounded().at_limit('reading the code')
    assert ended.error_code == 'LEDGER_BUDGET_EXHAUSTED' and 'No plan was recorded' in ended.text


def test_an_unreadable_folder_is_not_counted_as_idle():
    turn = bounded()
    turn.call('Ledger', PLAN)
    assert [turn.at_limit() for _ in range(5)] == [None] * 5


# --- acceptance ---------------------------------------------------------------------------------

def test_a_browser_request_needs_a_browser_or_the_person():
    turn = bounded(request=PAGE)
    without = {**PAGE_PLAN, 'criteria': PAGE_PLAN['criteria'][:2]}
    assert turn.call('Ledger', without).startswith('Error: LEDGER_ACCEPTANCE_REQUIRED')
    for check in ('curl -sI https://x | grep -i frame-ancestors', 'npx vitest run download', 'grep -q playwright package.json'):
        weak = {**PAGE_PLAN, 'criteria': [{**PAGE_PLAN['criteria'][2], 'check': check}]}
        assert turn.call('Ledger', weak).startswith('Error: LEDGER_ACCEPTANCE_WEAK'), check
    real = {**PAGE_PLAN, 'criteria': [{**PAGE_PLAN['criteria'][2], 'check': 'npx playwright test download'}]}
    assert turn.call('Ledger', real).startswith('Ledger recorded')
    # A re-plan cannot swap it for an easier check, nor drop it.
    assert turn.call('Ledger', {**without, 'action': 'replan', 'reason': 'r'}).startswith('Error: LEDGER_ACCEPTANCE_REQUIRED')
    renamed = {**PAGE_PLAN, 'action': 'replan', 'reason': 'r', 'criteria': [{**PAGE_PLAN['criteria'][2], 'id': 'other'}]}
    assert turn.call('Ledger', renamed).startswith('Error: LEDGER_ACCEPTANCE_DROPPED')


def test_a_request_without_a_browser_needs_no_acceptance_criterion():
    assert bounded(request='set value.txt to after').call('Ledger', PLAN).startswith('Ledger recorded')


def test_passing_checks_do_not_verify_the_open_criterion():
    turn = bounded(request=PAGE)
    turn.call('Ledger', PAGE_PLAN)
    turn.before_tool('Edit', {'file_path': '/w/bridge.ts'})
    verdict, text = finish(turn, ['ok', 'ok'], 'Fixed and deployed.')
    assert verdict == 'accept' and text.startswith('NOT VERIFIED YET')
    assert '[pass] unit' in text and '[NOT VERIFIED, for you to check] page' in text
    assert turn.acceptance_pending and turn.status['page']['status'] == 'unverified'


def test_report_of_failure_reopens_only_the_acceptance_and_keeps_the_rest():
    turn = bounded(request=PAGE)
    turn.call('Ledger', PAGE_PLAN)
    turn.before_tool('Edit', {'file_path': '/w/bridge.ts'})
    finish(turn, ['ok', 'ok'])
    evidence = dict(turn.status['unit'])
    nxt = successor(turn, 'problem not fixed', by_person=True)
    assert nxt.status['page']['status'] == 'reopened' and nxt.status['page']['source'] == 'person'
    assert nxt.status['unit'] == evidence and nxt.attempts == 0 and nxt.total_attempts == 1
    assert 'problem not fixed' in nxt.system() and any('still fails' in line for line in nxt.history)
    # Nothing changed: asked once to explain the difference, then the task stops with that explanation.
    verdict, value = finish(nxt, ['ok', 'ok'])
    assert verdict == 'continue' and 'problem not fixed' in value
    verdict, value = finish(nxt, [], 'I have no test account, so I cannot reproduce it.')
    assert verdict == 'stop' and value.error_code == 'LEDGER_REPORT_UNRESOLVED' and 'no test account' in value.text


def test_a_check_the_person_contradicted_cannot_verify_again():
    plan = {**PAGE_PLAN, 'criteria': [{**PAGE_PLAN['criteria'][2], 'check': 'npx playwright test direct-visit'}]}
    turn = bounded(request=PAGE)
    turn.call('Ledger', plan)
    turn.before_tool('Edit', {'file_path': '/w/a'})
    assert finish(turn, ['ok'])[0] == 'accept' and not turn.acceptance_pending
    nxt = successor(turn, 'still shows sign in', by_person=True)
    nxt.before_tool('Edit', {'file_path': '/w/a'})
    verdict, value = finish(nxt, ['ok'])
    assert verdict == 'continue' and 'does not prove the criterion' in value
    better = {**plan, 'action': 'replan', 'reason': 'test it embedded',
              'criteria': [{**plan['criteria'][0], 'check': 'npx playwright test embedded'}]}
    assert nxt.call('Ledger', better).startswith('Ledger recorded')
    assert finish(nxt, ['ok'])[0] == 'accept'


def test_only_the_person_confirms():
    turn = bounded(request=PAGE)
    turn.call('Ledger', PAGE_PLAN)
    turn.before_tool('Edit', {'file_path': '/w/a'})
    finish(turn, ['ok', 'ok'], 'I verified it works in the browser.')   # the agent's words change nothing
    assert turn.status['page']['status'] == 'unverified'
    # An automatic successor is not the person, whatever message is still on record.
    assert successor(turn, 'it works now').status['page']['status'] == 'unverified'
    nxt = successor(turn, 'it works now', by_person=True)
    assert nxt.status['page'] == {**nxt.status['page'], 'status': 'confirmed', 'source': 'person'}
    verdict, text = finish(nxt, ['ok', 'ok'])
    assert verdict == 'accept' and not nxt.acceptance_pending and '[confirmed by you] page' in text


def test_a_done_task_resumes_its_ledger_only_for_a_failure_report():
    turn = bounded()
    turn.call('Ledger', PLAN)
    turn.before_tool('Write', {'file_path': '/w/value.txt'})
    finish(turn, ['ok'])
    prior = {'prior_scheduler_state': {'scheduler': PIN, 'state': turn.state()}}
    for message, kept in (('that is not fixed', True), ('now add a changelog', False)):
        nxt = LedgerTurn(bounded=True)
        nxt.restore({**prior, 'person': {'message': message, 'request': message}}, {'id': 'd5'})
        assert bool(nxt.ledger) is kept
    other = {'prior_scheduler_state': {'scheduler': {'id': 'crew_v1', 'version': '1.0.0'}, 'state': turn.state()}}
    nxt = LedgerTurn(bounded=True)
    nxt.restore({**other, 'person': {'message': 'not fixed'}}, {'id': 'd6'})
    assert nxt.ledger is None   # another strategy's state is never read


@pytest.mark.parametrize('text, fails, works', [
    ('problem not fixed', True, False), ('Not fixed', True, False), ('it still shows Sign in to download', True, False),
    ("it doesn't work", True, False), ('same problem', True, False), ('no funciona', True, False),
    ('sigue pidiendo login', True, False), ('it works now, thanks', False, True), ('all good', False, True),
    ('ya funciona', False, True), ('does it work?', False, False), ('tell me if it works', False, False),
    ('it works but the button is ugly', False, False), ('now add dark mode', False, False), ('commit and push', False, False)])
def test_reading_the_persons_reply(text, fails, works):
    assert (ledger_state.reports_failure(text), ledger_state.confirms(text)) == (fails, works)


# --- outcomes and the other strategies ------------------------------------------------------------

def test_limits_and_blockers_stop_and_technical_failures_are_still_started_again():
    assignment = Assignment('ai_coder', None, ())
    ledger = LedgerV1()
    for code in ('LEDGER_ATTEMPTS_EXHAUSTED', 'LEDGER_NO_PROGRESS', 'FUNCTIONAL_ACCEPTANCE_PENDING', None):
        assert ledger.on_outcome(ExecutionOutcome('blocked', error_code=code, assignment=assignment)).action == Action.BLOCK_TASK
    for status, code in (('failed', 'provider_error'), ('timed_out', 'timed_out'), ('failed', 'ci_failed'),
                         ('blocked', 'PUBLICATION_SCOPE_CONFLICT')):
        assert ledger.on_outcome(ExecutionOutcome(status, error_code=code, assignment=assignment)).action == Action.HANDOFF
    for code in ('service_restarted', 'context_handoff', 'rate_limited'):
        assert ledger.on_outcome(ExecutionOutcome('failed', error_code=code, assignment=assignment)).action == \
            Action.RESUME_EXECUTION


def test_crew_build_keeps_its_own_ledger_behavior():
    crew = CrewTurn('build')
    assert not crew.ledger.bounded and crew.ledger.state() is None
    assert crew.tools() == {'Ledger': ledger_turn.LEDGER_TOOL}
    assert 'kind' not in json.dumps(crew.tools()) and 'kind=acceptance' not in crew.system()
    assert not any(hasattr(crew, name) for name in ('restore', 'state', 'at_limit'))
    crew.call('Ledger', PLAN)
    assert [finish(crew.ledger, [FAIL])[0] for _ in range(12)] == ['continue'] * 12
    assert ledger_turn_hooks(type('I', (), {'workspace': '/w'})()).bounded


def test_a_chat_api_that_blanks_the_plan_keeps_the_counters():
    """An older Chat API stores the state inside the checkpoint and cuts values nested deeper than four levels."""
    turn = bounded()
    turn.call('Ledger', PLAN)
    turn.before_tool('Write', {'file_path': '/w/value.txt'})
    finish(turn, [FAIL])
    state = json.loads(json.dumps(turn.state()))
    state['ledger']['criteria'] = [dict.fromkeys(item) for item in state['ledger']['criteria']]
    nxt = LedgerTurn(bounded=True)
    nxt.restore({}, {'id': 'd2', 'auto_successor': True}, {'scheduler_state': state})
    assert nxt.ledger is None and nxt.attempts == 1 and nxt.wrote
    assert "You changed files without a ledger" in finish(nxt, [])[1]
    assert nxt.call('Ledger', PLAN).startswith('Ledger recorded') and nxt.attempts == 1


def test_each_message_starts_one_allowance_whoever_started_the_turn():
    def nxt(turn, count, dispatch, **record):
        after = LedgerTurn(bounded=True)
        after.restore({'scheduler_state': {'scheduler': PIN, 'state': json.loads(json.dumps(turn.state()))},
                       'person': {'request': '', 'message': 'not fixed', 'count': count}}, {'id': dispatch, **record})
        return after
    turn = LedgerTurn(bounded=True)
    turn.restore({'person': {'message': 'write value.txt', 'count': 1}}, {'id': 'd1'})
    turn.call('Ledger', PLAN)
    turn.before_tool('Write', {'file_path': '/w/value.txt'})
    finish(turn, [FAIL])
    same = nxt(turn, 1, 'd2', auto_successor=True)
    assert same.attempts == 1 and not same.reports
    # The dispatch the person started never ran; its automatic replacement reads the message.
    unread = nxt(same, 2, 'd4', auto_successor=True)
    assert unread.attempts == 0 and len(unread.reports) == 1
    unread.before_tool('Write', {'file_path': '/w/value.txt'})
    finish(unread, [FAIL])
    again = nxt(unread, 2, 'd5', auto_successor=True)
    assert again.attempts == 1 and len(again.reports) == 1   # read once, never a second allowance


def test_a_new_request_gets_its_own_rules_and_the_old_one_is_not_forgotten():
    turn = bounded(request=PAGE)
    turn.call('Ledger', PAGE_PLAN)
    turn.before_tool('Edit', {'file_path': '/w/a'})
    finish(turn, ['ok', 'ok'])
    nxt = successor(turn, 'now write value.txt', by_person=True)
    assert nxt.call('Ledger', PLAN).startswith('Ledger recorded')   # no browser criterion for a file
    nxt.before_tool('Write', {'file_path': '/w/value.txt'})
    verdict, text = finish(nxt, ['ok'])
    assert verdict == 'accept' and not nxt.acceptance_pending
    assert 'Still NOT VERIFIED from your earlier request: signed-in user sees downloads' in text


def test_a_question_about_the_task_is_answered_without_running_or_closing_it():
    turn = bounded(request=PAGE)
    turn.call('Ledger', PAGE_PLAN)
    turn.before_tool('Edit', {'file_path': '/w/a'})
    finish(turn, ['ok', 'ok'])
    nxt = successor(turn, 'which files did you change?', by_person=True)
    verdict, text = finish(nxt, [FAIL, FAIL], 'bridge.ts')
    assert verdict == 'accept' and text.startswith('bridge.ts') and nxt.acceptance_pending and nxt.attempts == 0


def test_the_largest_plan_still_fits_the_journal():
    turn = bounded()
    turn.call('Ledger', {**PLAN, 'goal': 'g' * 2000, 'steps': ['s' * 500] * 30, 'criteria': [
        {'id': f'c{i}', 'text': 't' * 500, 'check': f'grep {i} ' + 'x' * 900} for i in range(12)]})
    finish(turn, ['e' * 3000 + FAIL] * 12)
    state = turn.state()
    assert len(json.dumps(state)) <= ledger_state.STATE_LIMIT
    nxt = successor(turn)
    assert nxt.ledger.criteria == turn.ledger.criteria and nxt.attempts == 1 and len(nxt.status) == 12
