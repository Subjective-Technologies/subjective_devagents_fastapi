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
        'manager': 'agent', 'coder': 'agent', 'tester': 'agent', 'logs': 'agent'}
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
