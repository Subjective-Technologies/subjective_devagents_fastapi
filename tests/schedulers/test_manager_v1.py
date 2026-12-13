"""manager_v1 (Manager Strategy): the Manager takes unaddressed messages and directs the team with @names."""
import asyncio
import json

import pytest

from subjective_devagents_fastapi.manager_turn import ManagerTurn
from subjective_devagents_fastapi.schedulers import configured_registry
from subjective_devagents_fastapi.schedulers.api import catalog
from subjective_devagents_fastapi.schedulers.manager_v1 import ManagerV1, mentioned
from subjective_devagents_fastapi.schedulers.models import (
    Action, Assignment, ExecutionOutcome, SchedulerError, TaskRequest, validate_parameters,
)

TEAM = {'manager': 'ai_mgr', 'coder': 'ai_code', 'tester': 'ai_test', 'logs': 'ai_logs'}
NAMES = {'ai_mgr': 'Manager Agent', 'ai_code': 'Coder Agent', 'ai_test': 'Selenium Agent',
         'ai_logs': 'Log Inspector', 'ai_arch': 'Architect Agent'}
ROSTER = tuple((agent, (name, agent)) for agent, name in NAMES.items())


def outcome(stage, agent, reply='', status='completed', parameters=TEAM, **extra):
    return ExecutionOutcome(status, assignment=Assignment(agent, None, ROSTER, stage=stage,
                                                          parameters=tuple(sorted(parameters.items()))),
                            reply=reply, **extra)


def step(decision):
    return decision.action, decision.agents, decision.stage


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ('COLLABORATION_DISABLED_SCHEDULERS', 'COLLABORATION_DEFAULT_SCHEDULER', 'COLLABORATION_RETIRED_SCHEDULERS'):
        monkeypatch.delenv(name, raising=False)


def test_offered_with_manager_coder_tester_and_logs_slots_for_autoinvite():
    entry = next(e for e in json.loads(json.dumps(catalog()['schedulers'])) if e['id'] == 'manager_v1')
    assert entry['display_name'] == 'Manager Strategy' and not entry['is_default']
    assert {spec['id']: spec['kind'] for spec in entry['parameters']} == {
        'manager': 'agent', 'coder': 'agent', 'tester': 'agent', 'logs': 'agent', 'publish': 'choice'}
    publish = next(spec for spec in entry['parameters'] if spec['id'] == 'publish')
    assert publish['default'] == 'push' and [c['value'] for c in publish['choices']] == ['off', 'commit', 'push']
    manager = next(spec for spec in entry['parameters'] if spec['id'] == 'manager')
    assert manager['required'] and 'manager_agent' in manager['description']
    assert 'manager_v1' in {row.id for row in configured_registry().candidates()}


def test_the_manager_is_required():
    request = TaskRequest(tuple(TEAM.values()))
    with pytest.raises(SchedulerError) as missing:
        validate_parameters(ManagerV1.metadata, {'coder': 'ai_code'}, request)
    assert missing.value.code == 'SCHEDULER_PARAMETER_REQUIRED'


def test_an_unaddressed_message_goes_to_the_manager_and_a_named_agent_answers_directly():
    agents = (*TEAM.values(), 'ai_arch')
    start = lambda **kw: step(ManagerV1().start(TaskRequest(agents, parameters=TEAM, **kw)))
    assert start() == (Action.DISPATCH_AGENT, ('ai_mgr',), 'manage')
    assert start(active_agent='ai_code') == (Action.DISPATCH_AGENT, ('ai_mgr',), 'manage')
    assert start(addressed=('ai_mgr',)) == (Action.DISPATCH_AGENT, ('ai_mgr',), 'manage')
    assert start(addressed=('ai_code',)) == (Action.DISPATCH_AGENT, ('ai_code',), 'direct')
    # Two names: the Manager sorts it out.
    assert start(addressed=('ai_code', 'ai_test')) == (Action.DISPATCH_AGENT, ('ai_mgr',), 'manage')


def test_the_manager_hands_work_out_by_name_and_every_report_comes_back():
    manager = ManagerV1()
    hand = manager.on_outcome(outcome('manage', 'ai_mgr', 'Plan: two steps.\n@Coder Agent implement the queue in renderer.js.'))
    assert step(hand) == (Action.HANDOFF, ('ai_code',), 'code')
    report = manager.on_outcome(outcome('code', 'ai_code', 'Done, tests pass. Commit abc123.'))
    assert step(report) == (Action.HANDOFF, ('ai_mgr',), 'manage')
    assert step(manager.on_outcome(outcome('manage', 'ai_mgr', '@Log Inspector check the deploy logs'))) == (
        Action.HANDOFF, ('ai_logs',), 'logs')
    assert step(manager.on_outcome(outcome('manage', 'ai_mgr', '@ai_test run the selenium smoke tests'))) == (
        Action.HANDOFF, ('ai_test',), 'test')
    # Any other agent of the chat can be given work too.
    assert step(manager.on_outcome(outcome('manage', 'ai_mgr', '@Architect Agent review the design'))) == (
        Action.HANDOFF, ('ai_arch',), 'work')
    # No teammate named: the Manager's answer to the person ends the task.
    assert step(manager.on_outcome(outcome('manage', 'ai_mgr', 'All done: deployed and verified.'))) == (
        Action.COMPLETE_TASK, (), None)


def test_the_first_teammate_named_gets_the_work_and_the_manager_naming_itself_does_not_count():
    reply = '@Manager Agent here. First @Selenium Agent runs the tests, then @Coder Agent fixes them.'
    assert mentioned(reply, ROSTER, exclude=('ai_mgr',)) == ('ai_test', 'ai_code')
    assert step(ManagerV1().on_outcome(outcome('manage', 'ai_mgr', reply))) == (Action.HANDOFF, ('ai_test',), 'test')
    # A longer name is not matched inside another word.
    assert mentioned('email@Coder Agentx', ROSTER) == ()


def test_a_direct_answer_ends_and_failures_follow_the_usual_recovery():
    manager = ManagerV1()
    assert step(manager.on_outcome(outcome('direct', 'ai_code', 'Here is the answer @Manager Agent'))) == (
        Action.COMPLETE_TASK, (), None)
    assert manager.on_outcome(outcome('code', 'ai_code', status='failed', error_code='rate_limited')).action == \
        Action.RESUME_EXECUTION
    assert manager.on_outcome(outcome('code', 'ai_code', status='failed', error_code='context_handoff')).action == \
        Action.RESUME_EXECUTION
    assert manager.on_outcome(outcome('manage', 'ai_mgr', decision_id='q1')).action == Action.REQUEST_USER_INPUT


def test_policies_per_stage():
    manager = ManagerV1()
    assign = lambda stage: Assignment('ai_x', None, ROSTER, stage=stage, parameters=tuple(sorted(TEAM.items())))
    assert not manager.policy_for(assign('manage')).auto_acquire_write
    assert manager.policy_for(assign('code')).auto_acquire_write
    assert manager.policy_for(assign('manage')).outcome_reply


def test_manager_turn_names_the_team_and_does_not_write_while_a_coder_is_set():
    assignment = Assignment('ai_mgr', None, ROSTER, stage='manage', parameters=tuple(sorted(TEAM.items())))
    turn = ManagerTurn('manage', assignment)
    system = turn.system()
    assert '@Coder Agent (Coder)' in system and '@Log Inspector (Logs agent)' in system
    assert '@Architect Agent (teammate)' in system and '@Manager Agent' not in system
    assert 'MANAGER_DELEGATES' in turn.before_tool('Write', {'file_path': 'a.py', 'content': ''})
    assert turn.before_tool('Read', {'file_path': 'a.py'}) is None
    alone = ManagerTurn('manage', Assignment('ai_mgr', None, ROSTER, stage='manage',
                                             parameters=(('manager', 'ai_mgr'),)))
    assert alone.before_tool('Write', {'file_path': 'a.py', 'content': ''}) is None
    assert 'you may change files yourself' in alone.system()


def test_a_teammate_reports_to_the_manager_instead_of_asking_the_person():
    assignment = Assignment('ai_code', None, ROSTER, stage='code', parameters=tuple(sorted(TEAM.items())))
    turn = ManagerTurn('code', assignment)
    assert '@Manager Agent' in turn.system() and 'the Coder' in turn.system()
    verdict, _ = asyncio.run(turn.finish('Implemented it.\n\nShould I also add tests?', None, None, None))
    assert verdict == 'continue'
    assert asyncio.run(turn.finish('Implemented it.\n\nShould I also add tests?', None, None, None))[0] == 'accept'
    assert ManagerTurn('direct', assignment).system() == ''


def test_a_teammate_turn_that_failed_goes_back_to_the_manager():
    """2026-12-13: the Selenium agent's 30-minute tool timeout ended the whole MCP grid task."""
    manager = ManagerV1()
    for status, code in (('failed', 'tool_timed_out'), ('failed', 'incomplete_provider_output'),
                         ('blocked', 'LEDGER_REVIEW_REJECTED')):
        decision = manager.on_outcome(outcome('test', 'ai_test', status=status, error_code=code))
        assert step(decision) == (Action.HANDOFF, ('ai_mgr',), 'manage') and code in decision.note
    # The Manager's own failure, a cancel and a question follow the usual handling.
    again = manager.on_outcome(outcome('manage', 'ai_mgr', status='blocked', error_code='MANAGER_PUBLISH_FAILED'))
    assert step(again) == (Action.HANDOFF, ('ai_mgr',), 'manage')   # the Manager tries again
    assert manager.on_outcome(outcome('code', 'ai_code', status='cancelled')).action != Action.HANDOFF
    assert manager.on_outcome(outcome('code', 'ai_code', status='blocked', decision_id='q1')).action == \
        Action.REQUEST_USER_INPUT


def test_every_manager_strategy_turn_decides_instead_of_asking_the_person():
    manager = ManagerV1()
    assign = lambda stage: Assignment('ai_x', None, ROSTER, stage=stage, parameters=tuple(sorted(TEAM.items())))
    assert manager.policy_for(assign('manage')).autonomous and manager.policy_for(assign('code')).autonomous
    assert not manager.policy_for(assign('direct')).autonomous


class FakeRun:
    def __init__(self, dirty=False, pushed=True, commits=True):
        self.dirty, self.pushed, self.commits, self.commands = dirty, pushed, commits, []

    def __call__(self, command, seconds):
        self.commands.append(command)
        if 'status --porcelain' in command:
            return 'Uncommitted changes:\n M src/a.ts\n[exit code 1]' if self.dirty else 'clean'
        if not self.commits:
            return 'No commit of this task to push.'
        return '.: abc123 is on origin/main' if self.pushed else '.: abc123 is not on origin/main\n[exit code 1]'


def manager_finish(text, run, publish='push', coder=True):
    parameters = {**TEAM, 'publish': publish}
    if not coder:
        parameters.pop('coder')
    turn = ManagerTurn('manage', Assignment('ai_mgr', None, ROSTER, stage='manage',
                                            parameters=tuple(sorted(parameters.items()))), workspace='/w')
    return turn, asyncio.run(turn.finish(text, run, None, lambda *_: None))


def test_the_manager_cannot_finish_before_the_change_is_committed_and_pushed():
    """2026-12-13: the Manager told the Coder not to commit or push, then asked the person
    whether to; the change never reached main."""
    run = FakeRun(dirty=True)
    turn, (verdict, feedback) = manager_finish('Done: the dialog works.', run)
    assert verdict == 'continue' and '@Coder Agent' in feedback and 'push to main' in feedback
    assert 'Do not ask the person' in feedback
    _, (verdict, feedback) = manager_finish('Done.', FakeRun(pushed=False))
    assert verdict == 'continue' and 'not pushed' in feedback
    turn, (verdict, text) = manager_finish('Done.', FakeRun())
    assert verdict == 'accept' and 'committed and pushed to main' in text
    # Nothing was changed (a question answered): nothing to publish.
    _, (verdict, text) = manager_finish('The page already does that.', FakeRun(commits=False))
    assert verdict == 'accept' and text == 'The page already does that.'
    # Handing work to a teammate is not the end: no check yet.
    run = FakeRun(dirty=True)
    assert manager_finish('@Coder Agent please commit and push.', run)[1][0] == 'accept' and not run.commands
    # Publish off: no check; commit: no push check.
    assert manager_finish('Done.', FakeRun(dirty=True), publish='off')[1][0] == 'accept'
    assert manager_finish('Done.', FakeRun(pushed=False), publish='commit')[1][0] == 'accept'
    # No Coder: the Manager publishes itself.
    _, (verdict, feedback) = manager_finish('Done.', FakeRun(dirty=True), coder=False)
    assert verdict == 'continue' and 'yourself' in feedback


def test_the_manager_is_stopped_when_publishing_keeps_failing():
    run = FakeRun(dirty=True)
    turn = ManagerTurn('manage', Assignment('ai_mgr', None, ROSTER, stage='manage',
                                            parameters=tuple(sorted(TEAM.items()))), workspace='/w')
    verdicts = [asyncio.run(turn.finish('Done.', run, None, lambda *_: None)) for _ in range(3)]
    assert [v for v, _ in verdicts] == ['continue', 'continue', 'stop']
    assert verdicts[-1][1].status == 'blocked' and verdicts[-1][1].error_code == 'MANAGER_PUBLISH_FAILED'


def test_the_manager_prompt_makes_commit_and_push_part_of_done():
    turn = ManagerTurn('manage', Assignment('ai_mgr', None, ROSTER, stage='manage',
                                            parameters=tuple(sorted(TEAM.items()))))
    system = turn.system()
    assert 'pushed to main' in system and 'never tell a teammate not to commit or push' in system
    assert 'Nobody answers questions' in system and 'ask them' not in system
