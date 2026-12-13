"""ledger_v1: registration, agent choice, outcome mapping and the per-turn ledger hooks."""
import asyncio
import json

import pytest

from subjective_devagents_fastapi.language_models.contracts import ModelResult
from subjective_devagents_fastapi.ledger_turn import LedgerTurn
from subjective_devagents_fastapi.schedulers import configured_registry
from subjective_devagents_fastapi.schedulers.api import PlanRequest, catalog, plan
from subjective_devagents_fastapi.schedulers.ledger_v1 import LedgerV1
from subjective_devagents_fastapi.schedulers.models import (
    Action, ExecutionOutcome, SchedulerError, SchedulerPin, TaskRequest,
)
from subjective_devagents_fastapi.schedulers.selector import select
from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1


def test_registered_beside_the_others_and_the_default_since_2026_12_12(monkeypatch):
    for name in ('COLLABORATION_EXECUTION_MODE', 'COLLABORATION_DEFAULT_SCHEDULER', 'COLLABORATION_DISABLED_SCHEDULERS',
                 'COLLABORATION_RETIRED_SCHEDULERS'):
        monkeypatch.delenv(name, raising=False)
    registry = configured_registry()
    entries = {entry.id: entry for entry in registry.list()}
    assert set(entries) == {'legacy_multi_agent', 'single_owner', 'simple_v1', 'ledger_v1', 'crew_v1', 'manager_v1'}
    assert entries['ledger_v1'].display_name == 'Plan, Build, Verify'
    assert entries['ledger_v1'].is_default and not entries['legacy_multi_agent'].is_default
    # Without a preference Plan, Build, Verify plans the task.
    assert select(registry, TaskRequest(('ai_a', 'ai_b'))).metadata.id == 'ledger_v1'
    assert 'ledger_v1' in {entry['id'] for entry in catalog()['schedulers']}


def test_can_be_disabled(monkeypatch):
    monkeypatch.setenv('COLLABORATION_DISABLED_SCHEDULERS', 'ledger_v1')
    assert 'ledger_v1' not in {entry.id for entry in configured_registry().list(enabled_only=True)}


def test_plan_endpoint_picks_the_addressed_agent_with_structured_outcomes(monkeypatch):
    monkeypatch.delenv('COLLABORATION_DISABLED_SCHEDULERS', raising=False)
    result = json.loads(json.dumps(plan(PlanRequest(
        agents=['ai_a', 'ai_b'], addressed=['ai_b'], write_capable_agents=['ai_a', 'ai_b'],
        write_required=True, preference='ledger_v1'))))
    assert result['scheduler'] == {'id': 'ledger_v1', 'version': '1.0.0'}
    assert result['decision']['action'] == 'DISPATCH_AGENT' and result['decision']['agents'] == ['ai_b']
    assert result['structured_outcomes'] is True
    pinned = json.loads(json.dumps(plan(PlanRequest(agents=['ai_a', 'ai_b'], active_agent='ai_a',
                                                    pinned=SchedulerPin('ledger_v1', '1.0.0')))))
    assert pinned['decision']['agents'] == ['ai_a']


ROSTER = ('ai_release', 'ai_database', 'ai_coder', 'ai_git')


def test_unaddressed_task_goes_to_the_coder_instead_of_being_refused():
    request = TaskRequest(ROSTER, implementation_owners=('ai_database', 'ai_coder'), coder_agents=('ai_coder',),
                          write_capable_agents=ROSTER, write_required=True)
    assert LedgerV1().start(request).agents == ('ai_coder',)
    # Direct LLM keeps asking for one addressed AI user.
    with pytest.raises(SchedulerError) as refused:
        SimpleV1().start(request)
    assert refused.value.code == 'SCHEDULER_AGENT_SELECTION_REQUIRED'


def test_unaddressed_task_without_a_coder_goes_to_an_implementation_owner():
    request = TaskRequest(ROSTER, implementation_owners=('ai_database',), write_capable_agents=ROSTER,
                          write_required=True)
    assert LedgerV1().start(request).agents == ('ai_database',)
    # A Coder without write access is passed over.
    request = TaskRequest(ROSTER, implementation_owners=('ai_coder', 'ai_database'), coder_agents=('ai_coder',),
                          write_capable_agents=('ai_database',), write_required=True)
    assert LedgerV1().start(request).agents == ('ai_database',)


@pytest.mark.parametrize('request_', [
    TaskRequest(ROSTER),  # nobody can implement
    TaskRequest(ROSTER, addressed=('ai_release', 'ai_git'), coder_agents=('ai_coder',),
                implementation_owners=('ai_coder',)),  # two addressed: the person must pick one
])
def test_still_refuses_when_no_single_owner_follows(request_):
    with pytest.raises(SchedulerError) as refused:
        LedgerV1().start(request_)
    assert refused.value.code == 'SCHEDULER_AGENT_SELECTION_REQUIRED'


def test_plan_endpoint_uses_the_coder_sent_by_chat(monkeypatch):
    monkeypatch.delenv('COLLABORATION_DISABLED_SCHEDULERS', raising=False)
    monkeypatch.delenv('COLLABORATION_DEFAULT_DIRECT_AGENT', raising=False)
    result = json.loads(json.dumps(plan(PlanRequest(
        agents=list(ROSTER), implementation_owners=['ai_database', 'ai_coder'], coder_agents=['ai_coder', 'ai_other'],
        write_capable_agents=list(ROSTER), write_required=True, preference='ledger_v1'))))
    assert result['scheduler']['id'] == 'ledger_v1' and result['decision']['agents'] == ['ai_coder']


@pytest.mark.parametrize('outcome, action', [
    (ExecutionOutcome('completed'), Action.COMPLETE_TASK),
    (ExecutionOutcome('blocked', error_code='LEDGER_STALLED'), Action.BLOCK_TASK),
    (ExecutionOutcome('blocked', decision_id='dec_1'), Action.REQUEST_USER_INPUT),
    (ExecutionOutcome('failed', error_code='service_restarted'), Action.RESUME_EXECUTION),
    (ExecutionOutcome('failed', error_code='provider_error'), Action.FAIL_TASK),
    (ExecutionOutcome('cancelled'), Action.CANCEL_EXECUTION),
])
def test_outcomes_match_direct_llm(outcome, action):
    assert LedgerV1().on_outcome(outcome).action == action == SimpleV1().on_outcome(outcome).action


def test_policy_differs_from_direct_llm_only_by_turn_hooks_and_running_without_the_person():
    from dataclasses import replace
    ledger, direct = LedgerV1.execution_policy, SimpleV1.execution_policy
    assert ledger.turn_hooks is not None and direct.turn_hooks is None
    assert ledger.autonomous and not direct.autonomous
    assert replace(ledger, turn_hooks=None, autonomous=False) == direct
    assert isinstance(ledger.turn_hooks(type('Identity', (), {'workspace': '/w'})()), LedgerTurn)


# --- the per-turn hooks -------------------------------------------------------------------

PLAN = {'action': 'plan', 'goal': 'Set value to after', 'steps': ['edit', 'check'], 'size': 'small',
        'criteria': [{'id': 'value', 'text': 'value.txt says after', 'check': 'grep -qx after value.txt'},
                     {'id': 'looks', 'text': 'Reads well', 'check': None}]}


def events():
    seen = []
    return seen, lambda kind, data: seen.append((kind, data))


def finish(turn, text, outputs, ask=None):
    """Run finish() with scripted check outputs (a list consumed in order)."""
    queue = list(outputs)

    def run(command, _seconds):
        return queue.pop(0)

    async def no_model(_messages):
        raise AssertionError('no review expected')

    seen, emit = events()
    return asyncio.run(turn.finish(text, run, ask or no_model, emit, 'model')), seen


def test_question_without_changes_is_answered_directly():
    turn = LedgerTurn()
    assert turn.before_tool('Read', {'file_path': 'x'}) is None
    assert turn.before_tool('Bash', {'command': 'ls -la'}) is None
    (action, text), _ = finish(turn, 'The answer is 4.', [])
    assert (action, text) == ('accept', 'The answer is 4.')


def test_changes_need_a_plan_first():
    turn = LedgerTurn()
    refusal = turn.before_tool('Write', {'file_path': '/w/value.txt', 'content': 'x'})
    assert refusal.startswith('Error: LEDGER_PLAN_REQUIRED')
    assert turn.before_tool('Bash', {'command': 'rm -f value.txt'}).startswith('Error: LEDGER_PLAN_REQUIRED')
    assert turn.call('Ledger', PLAN).startswith('Ledger recorded: 2 criteria, 1 checked by the runtime')
    assert turn.before_tool('Write', {'file_path': '/w/value.txt', 'content': 'x'}) is None
    assert turn.call('Ledger', PLAN).startswith('Error: LEDGER_EXISTS')


@pytest.mark.parametrize('criteria, message', [
    ([], 'at least one criterion'),
    ([{'id': 'a', 'text': 't', 'check': 'true'}], 'real command'),
    ([{'id': 'a', 'text': 't', 'check': 'echo ok'}], 'real command'),
    ([{'id': 'a', 'text': 't'}, {'id': 'a', 'text': 'u'}], 'unique'),
    ([{'id': 'a b', 'text': 't'}], 'unique'),
])
def test_invalid_ledgers_are_refused(criteria, message):
    result = LedgerTurn().call('Ledger', {**PLAN, 'criteria': criteria})
    assert result.startswith('Error: LEDGER_INVALID') and message in result


def test_failures_go_back_then_pass_is_reported_with_human_checks():
    turn = LedgerTurn()
    turn.call('Ledger', PLAN)
    (action, feedback), seen = finish(turn, 'Done.', ['grep: value.txt: No such file\n[exit code 2]'])
    assert action == 'continue' and '0 of 1 pass' in feedback and 'No such file' in feedback
    assert ('activity', {'text': 'Ledger: 0 of 1 checks passed (attempt 1)'}) in seen
    (action, text), _ = finish(turn, 'Done now.', ['(no output)'])
    assert action == 'accept'
    assert text.startswith('Done now.')
    assert '[pass] value: value.txt says after (`grep -qx after value.txt`)' in text
    assert '[for you to check] looks: Reads well' in text


def test_stall_forces_one_replan_then_blocks():
    turn = LedgerTurn()
    turn.call('Ledger', PLAN)
    fail = 'mismatch\n[exit code 1]'
    assert finish(turn, 'a', [fail])[0][0] == 'continue'   # first attempt sets the baseline
    assert finish(turn, 'b', [fail])[0][0] == 'continue'   # stall 1
    action, feedback = finish(turn, 'c', [fail])[0]          # stall 2: re-plan required
    assert action == 'continue' and 'action=replan' in feedback
    assert turn.call('Ledger', {**PLAN, 'action': 'replan'}).startswith('Error: LEDGER_INVALID: replan needs a reason')
    replanned = {**PLAN, 'action': 'replan', 'reason': 'wrong file',
                 'criteria': [{'id': 'value', 'text': 'value.txt says after', 'check': 'grep -qx after ./value.txt'}]}
    assert turn.call('Ledger', replanned).startswith('Ledger recorded')
    assert turn.call('Ledger', {**replanned, 'reason': 'again'}).startswith('Error: LEDGER_REPLAN_LIMIT')
    finish(turn, 'd', [fail])
    finish(turn, 'e', [fail])
    (action, result), _ = finish(turn, 'f', [fail])
    assert action == 'stop' and isinstance(result, ModelResult)
    assert result.status == 'blocked' and result.error_code == 'LEDGER_STALLED'
    assert 'Re-planned: wrong file' in result.text and 'Criteria changed during the task' in result.text


def test_attempts_are_bounded_even_with_progress():
    turn = LedgerTurn()
    many = [{'id': f'c{i}', 'text': f'criterion {i}', 'check': f'test -f f{i}'} for i in range(10)]
    turn.call('Ledger', {**PLAN, 'criteria': many})
    for attempt in range(1, 9):
        outputs = ['ok'] * attempt + ['[exit code 1]'] * (10 - attempt)
        (action, value), _ = finish(turn, 'x', outputs)
    assert action == 'stop' and value.error_code == 'LEDGER_ATTEMPTS_EXHAUSTED'


def finish_with_git(turn, text, diff, ask, created=''):
    """finish() where Git answers by command: the workspace root, its diff and its new files."""
    commands = []

    def run(command, _seconds):
        commands.append(command)
        if 'rev-parse --show-toplevel' in command:
            return '/w'
        if '--submodule=diff' in command:
            return diff
        if 'ls-files --others' in command:
            return created
        return '(no output)'

    seen, emit = events()
    return asyncio.run(turn.finish(text, run, ask, emit, 'model')), seen, commands


SUBMODULE_DIFF = (
    'Submodule site contains modified content\n'
    'diff --git a/site/pages/playground.js b/site/pages/playground.js\n'
    '--- a/site/pages/playground.js\n+++ b/site/pages/playground.js\n@@ -1 +1 @@\n-<Sidebar/>\n+<Form/>\n')
POINTER_ONLY = ('diff --git a/site b/site\n--- a/site\n+++ b/site\n@@ -1 +1 @@\n'
                '-Subproject commit 9a0ed6d\n+Subproject commit 9a0ed6d-dirty\n')


def large_turn():
    turn = LedgerTurn(workspace='/w')
    turn.call('Ledger', {**PLAN, 'size': 'large'})
    return turn


def test_large_change_gets_one_independent_review():
    turn = large_turn()
    turn.before_tool('Write', {'file_path': '/w/value.txt', 'content': 'after'})
    verdicts = iter(['CHANGES\n1. Missing newline', 'APPROVE'])
    seen_prompts = []

    async def reviewer(messages):
        seen_prompts.append(messages)
        return {'content': next(verdicts)}, 'stop', {'input_tokens': 10}

    diff = 'diff --git a/value.txt b/value.txt\n-before\n+after\n'
    (action, feedback), _, _ = finish_with_git(turn, 'Done.', diff, reviewer)
    assert action == 'continue' and 'Missing newline' in feedback
    assert 'diff --git a/value.txt' in seen_prompts[0][1]['content']
    assert 'Set value to after' in seen_prompts[0][1]['content']
    (action, text), seen, _ = finish_with_git(turn, 'Fixed.', diff, reviewer)
    assert action == 'accept' and 'Independent review: approved.' in text
    assert any(kind == 'model_usage' and data.get('status') == 'completed' for kind, data in seen)


def test_review_sees_edits_inside_a_submodule():
    turn = large_turn()
    prompts = []

    async def reviewer(messages):
        prompts.append(messages)
        return {'content': 'APPROVE'}, 'stop', {}

    (action, _text), _, commands = finish_with_git(turn, 'Done.', SUBMODULE_DIFF, reviewer)
    assert action == 'accept'
    assert any('--submodule=diff' in command for command in commands)
    assert '+<Form/>' in prompts[0][1]['content']


def test_review_is_told_what_it_must_not_ask_for():
    turn = large_turn()
    prompts = []

    async def reviewer(messages):
        prompts.append(messages)
        return {'content': 'APPROVE'}, 'stop', {}

    finish_with_git(turn, 'Done.', SUBMODULE_DIFF, reviewer)
    system, user = prompts[0][0]['content'], prompts[0][1]['content']
    assert 'never ask for them' in system and 'uncommitted on purpose' in system
    # The criterion without a check is the person's, and the reviewer is told so.
    assert 'looks: Reads well (checked by the person, not here)' in user


def test_no_readable_diff_skips_the_review_instead_of_blocking():
    async def no_model(_messages):
        raise AssertionError('a review of nothing must not run')

    for diff in ('', POINTER_ONLY):
        (action, text), _, _ = finish_with_git(large_turn(), 'Done.', diff, no_model)
        assert action == 'accept' and 'no readable diff of the changes' in text


def test_new_untracked_files_count_as_reviewable_changes():
    prompts = []

    async def reviewer(messages):
        prompts.append(messages)
        return {'content': 'APPROVE'}, 'stop', {}

    (action, _text), _, _ = finish_with_git(large_turn(), 'Done.', POINTER_ONLY, reviewer,
                                            created='+++ new file: site/pages/form.js\nexport default 1\n')
    assert action == 'accept' and 'site/pages/form.js' in prompts[0][1]['content']


def test_review_outage_does_not_block_a_passing_task():
    async def down(_messages):
        return ModelResult('failed', error_code='provider_error')

    (action, text), _, _ = finish_with_git(large_turn(), 'Done.', SUBMODULE_DIFF, down)
    assert action == 'accept' and 'Independent review did not run (provider_error).' in text


def test_a_runtime_without_shell_blocks_honestly():
    turn = LedgerTurn()
    turn.call('Ledger', PLAN)
    (action, result), _ = finish(turn, 'Done.', ["Error: tool 'Bash' is not permitted in this session."])
    assert action == 'stop' and result.error_code == 'LEDGER_CHECKS_UNAVAILABLE'


def test_a_slow_check_counts_as_failing_not_as_a_failed_task():
    turn = LedgerTurn()
    turn.call('Ledger', PLAN)
    (action, feedback), _ = finish(turn, 'Done.', [ModelResult('timed_out', error_code='tool_timed_out')])
    assert action == 'continue' and 'did not finish in time' in feedback
    (action, result), _ = finish(turn, 'Done.', [ModelResult('interrupted', error_code='remote_outcome_unknown')])
    assert action == 'stop' and result.error_code == 'remote_outcome_unknown'


def test_the_review_diff_leaves_out_lock_files_and_repeats_and_keeps_every_source_file():
    """2026-12-13: a package-lock.json diff filled the 60,000-character review diff, the reviewer saw
    no TaskCard.tsx change and blocked a task whose six checks passed."""
    from subjective_devagents_fastapi.ledger_turn import DIFF_LIMIT, review_diff

    lock = 'diff --git a/package-lock.json b/package-lock.json\n--- a/package-lock.json\n+++ b/package-lock.json\n' + \
        '+  "node_modules/x": {}\n' * 5000
    card = ('diff --git a/src/TaskCard.tsx b/src/TaskCard.tsx\n--- a/src/TaskCard.tsx\n+++ b/src/TaskCard.tsx\n'
            '@@ -1 +1 @@\n-old\n+createPortal(menu, document.body)\n')
    again = card.replace('a/src/', 'a/web/src/').replace('b/src/', 'b/web/src/')
    big = 'diff --git a/src/big.ts b/src/big.ts\n' + '+x\n' * 20000
    text = review_diff('# /repo/web\n' + lock + card + big + '# /repo\n' + again)
    assert len(text) < DIFF_LIMIT
    assert 'createPortal(menu, document.body)' in text and text.count('createPortal') == 1
    assert 'lock file changed' in text and 'node_modules/x' not in text
    assert 'more characters of this file not shown' in text


def test_a_blocked_or_failed_attempt_is_started_again_for_the_same_agent():
    from subjective_devagents_fastapi.schedulers.models import Action, Assignment, ExecutionOutcome
    ledger = LedgerV1()
    assignment = Assignment('ai_coder', None, (), parameters=())
    for status, code in (('blocked', 'LEDGER_REVIEW_REJECTED'), ('failed', 'incomplete_provider_output')):
        again = ledger.on_outcome(ExecutionOutcome(status, error_code=code, assignment=assignment))
        assert (again.action, again.agents, again.stage) == (Action.HANDOFF, ('ai_coder',), 'build')
    assert ledger.on_outcome(ExecutionOutcome('blocked', decision_id='q1', assignment=assignment)).action == \
        Action.REQUEST_USER_INPUT
    assert ledger.on_outcome(ExecutionOutcome('failed', error_code='rate_limited', assignment=assignment)).action == \
        Action.RESUME_EXECUTION
    assert ledger.on_outcome(ExecutionOutcome('completed', assignment=assignment)).action == Action.COMPLETE_TASK


def test_reading_without_a_plan_is_bounded():
    """TAGGY-3579 (2026-12-13): 166 reads in 30 minutes with no plan and no edit."""
    from subjective_devagents_fastapi import ledger_turn
    turn = ledger_turn.LedgerTurn(workspace='/tmp')
    for _ in range(ledger_turn.READS_BEFORE_PLAN):
        assert turn.before_tool('Read', {'file_path': 'a.py'}) is None
    refused = turn.before_tool('Grep', {'pattern': 'x'})
    assert refused and 'LEDGER_PLAN_DUE' in refused
    assert turn.before_tool('Ledger', {'action': 'plan'}) is None  # the plan itself is never refused
    turn.ledger = ledger_turn.Ledger(goal='g', criteria=[], steps=[], size='small')
    assert turn.before_tool('Read', {'file_path': 'a.py'}) is None


def test_reading_after_the_plan_without_a_change_is_bounded():
    """TAGGY-3579 (2026-12-13): 160 reads after the plan, the same files read again after each compaction."""
    from subjective_devagents_fastapi import ledger_turn
    turn = ledger_turn.LedgerTurn(workspace='/tmp')
    turn.ledger = ledger_turn.Ledger(goal='g', criteria=[], steps=[], size='small')
    for _ in range(ledger_turn.READS_BEFORE_CHANGE):
        assert turn.before_tool('Read', {'file_path': 'a.py'}) is None
    refused = turn.before_tool('Bash', {'command': 'cat a.py'})
    assert refused and 'LEDGER_CHANGE_DUE' in refused
    assert turn.before_tool('Edit', {'file_path': 'a.py'}) is None  # a change is always allowed
    assert turn.before_tool('Read', {'file_path': 'a.py'}) is None  # and reading resumes after it
