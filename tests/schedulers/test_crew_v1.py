"""crew_v1 (Crew): stage routing, roles as AutoInvite slots, and the per-stage turn hooks."""
import asyncio
import json
import os
import subprocess

import pytest

from subjective_devagents_fastapi.crew_turn import CrewTurn, is_test_path, marker
from subjective_devagents_fastapi.schedulers import configured_registry
from subjective_devagents_fastapi.schedulers.api import PlanRequest, catalog, plan
from subjective_devagents_fastapi.schedulers.crew_v1 import CrewV1
from subjective_devagents_fastapi.schedulers.models import (
    Action, Assignment, ExecutionOutcome, SchedulerError, TaskRequest, validate_parameters,
)

TEAM = {'planner': 'ai_plan', 'tester': 'ai_test', 'builder': 'ai_build', 'reviewer': 'ai_review'}
ROSTER = tuple((agent, (agent,)) for agent in (*TEAM.values(), 'ai_other'))


def outcome(stage, agent, reply='', publish='off', status='completed', **extra):
    parameters = tuple(sorted({**TEAM, 'publish': publish}.items()))
    return ExecutionOutcome(status, assignment=Assignment(agent, None, ROSTER, stage=stage, parameters=parameters),
                            reply=reply, **extra)


def step(decision):
    return decision.action, decision.agents, decision.stage


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ('COLLABORATION_DISABLED_SCHEDULERS', 'COLLABORATION_DEFAULT_SCHEDULER', 'COLLABORATION_EXECUTION_MODE'):
        monkeypatch.delenv(name, raising=False)


def test_listed_with_one_agent_setting_per_role_for_autoinvite():
    entry = next(e for e in json.loads(json.dumps(catalog()['schedulers'])) if e['id'] == 'crew_v1')
    assert entry['display_name'] == 'Crew' and not entry['is_default']
    kinds = {spec['id']: spec['kind'] for spec in entry['parameters']}
    assert kinds == {'planner': 'agent', 'tester': 'agent', 'builder': 'agent', 'reviewer': 'agent', 'publish': 'choice'}
    builder = next(spec for spec in entry['parameters'] if spec['id'] == 'builder')
    assert builder['required'] and builder['write_access'] and 'coder_agent' in builder['description']


def test_start_goes_to_the_first_role_present():
    agents = (*TEAM.values(),)
    start = lambda parameters, **kw: step(CrewV1().start(TaskRequest(agents, parameters=parameters, **kw)))
    assert start(TEAM) == (Action.DISPATCH_AGENT, ('ai_plan',), 'plan')
    assert start({**TEAM, 'planner': None}) == (Action.DISPATCH_AGENT, ('ai_test',), 'test')
    assert start({'builder': 'ai_build'}) == (Action.DISPATCH_AGENT, ('ai_build',), 'build')
    # @Reviewer: that role's stage. An answer to a stage agent's question continues where it is.
    assert start(TEAM, addressed=('ai_review',)) == (Action.DISPATCH_AGENT, ('ai_review',), 'review')
    assert start(TEAM, active_agent='ai_test') == (Action.DISPATCH_AGENT, ('ai_test',), None)
    assert start(TEAM, active_agent='ai_review', addressed=('ai_review',)) == (Action.DISPATCH_AGENT, ('ai_review',), None)
    with pytest.raises(SchedulerError):
        CrewV1().start(TaskRequest(agents, parameters={}))


def test_a_person_naming_one_agent_moves_the_relay_to_it():
    # TAGGY-3579: "@Coder Agent do what the code review agent said" went to the Reviewer again.
    agents = (*TEAM.values(),)
    start = lambda **kw: step(CrewV1().start(TaskRequest(agents, parameters=TEAM, **kw)))
    assert start(active_agent='ai_review', addressed=('ai_build',)) == (Action.DISPATCH_AGENT, ('ai_build',), 'build')
    # Two names, or a name outside the roster, leave the relay where it is.
    assert start(active_agent='ai_review', addressed=('ai_build', 'ai_plan')) == (Action.DISPATCH_AGENT, ('ai_review',), None)
    assert start(active_agent='ai_review', addressed=('ai_nobody',)) == (Action.DISPATCH_AGENT, ('ai_review',), None)


def test_builder_is_required_and_must_be_in_the_chat():
    request = TaskRequest(('ai_build', 'ai_plan'), write_capable_agents=('ai_build',), write_required=True)
    with pytest.raises(SchedulerError) as missing:
        validate_parameters(CrewV1.metadata, {'planner': 'ai_plan'}, request)
    assert missing.value.code == 'SCHEDULER_PARAMETER_REQUIRED'
    with pytest.raises(SchedulerError):
        validate_parameters(CrewV1.metadata, {'builder': 'ai_plan'}, request)     # cannot write
    assert validate_parameters(CrewV1.metadata, {'builder': 'ai_build'}, request) == {'builder': 'ai_build', 'publish': 'push'}


def test_the_full_relay_plan_test_build_review_ship():
    crew = CrewV1()
    assert step(crew.on_outcome(outcome('plan', 'ai_plan', 'Spec...\nHANDOFF: test'))) == (Action.HANDOFF, ('ai_test',), 'test')
    assert step(crew.on_outcome(outcome('test', 'ai_test', 'HANDOFF: build'))) == (Action.HANDOFF, ('ai_build',), 'build')
    assert step(crew.on_outcome(outcome('build', 'ai_build', '**HANDOFF:** review'))) == (Action.HANDOFF, ('ai_review',), 'review')
    sent_back = crew.on_outcome(outcome('review', 'ai_review', '1. null check\nVERDICT: CHANGES'))
    assert step(sent_back) == (Action.HANDOFF, ('ai_build',), 'build') and 'changes' in sent_back.note
    assert step(crew.on_outcome(outcome('review', 'ai_review', 'VERDICT: APPROVE', publish='push'))) == (
        Action.HANDOFF, ('ai_build',), 'ship')
    assert crew.on_outcome(outcome('review', 'ai_review', 'VERDICT: APPROVE')).action == Action.COMPLETE_TASK
    assert crew.on_outcome(outcome('ship', 'ai_build', 'pushed')).action == Action.COMPLETE_TASK


def test_shortcuts_and_the_way_back_to_the_planner():
    crew = CrewV1()
    assert step(crew.on_outcome(outcome('plan', 'ai_plan', 'Tiny.\nHANDOFF: build'))) == (Action.HANDOFF, ('ai_build',), 'build')
    assert step(crew.on_outcome(outcome('build', 'ai_build', 'Wrong file.\nHANDOFF: plan'))) == (Action.HANDOFF, ('ai_plan',), 'plan')


def test_a_finished_change_goes_from_the_planner_straight_to_review_and_ship():
    # "commit push deploy all" on built work became a new plan and another review loop.
    crew = CrewV1()
    assert step(crew.on_outcome(outcome('plan', 'ai_plan', 'Already built.\nHANDOFF: review', publish='push'))) == (
        Action.HANDOFF, ('ai_review',), 'review')
    no_reviewer = ExecutionOutcome('completed', reply='HANDOFF: review', assignment=Assignment(
        'ai_plan', None, ROSTER, stage='plan',
        parameters=tuple(sorted({**TEAM, 'reviewer': '', 'publish': 'push'}.items()))))
    assert step(crew.on_outcome(no_reviewer)) == (Action.HANDOFF, ('ai_build',), 'ship')
    assert 'HANDOFF: review' in CrewTurn('plan').system()
    assert finish(CrewTurn('plan'), 'Built.\nHANDOFF: review') == ('accept', 'Built.\nHANDOFF: review')


def test_the_reviewer_sends_back_only_real_defects_and_converges():
    system = CrewTurn('review').system()
    assert 'notes after `VERDICT: APPROVE`' in system and 'From round 2 of the REVIEW stage' in system


def test_failures_questions_and_restarts_keep_their_meaning():
    crew = CrewV1()
    # A failed or blocked step starts again with a fresh turn of the same agent (bounded by the Chat API).
    for status in ('failed', 'blocked'):
        again = crew.on_outcome(outcome('build', 'ai_build', status=status, error_code='LEDGER_REVIEW_REJECTED'))
        assert (again.action, again.agents, again.stage) == (Action.HANDOFF, ('ai_build',), 'build')
        assert 'LEDGER_REVIEW_REJECTED' in again.note
    assert crew.on_outcome(outcome('build', 'ai_build', status='failed', error_code='model_not_served')).action == \
        Action.FAIL_TASK
    assert crew.on_outcome(outcome('build', 'ai_build', status='cancelled')).action == Action.CANCEL_EXECUTION
    assert crew.on_outcome(outcome('plan', 'ai_plan', status='blocked', decision_id='q1')).action == Action.REQUEST_USER_INPUT
    assert crew.on_outcome(outcome('test', 'ai_test', status='failed', error_code='service_restarted')).action == \
        Action.RESUME_EXECUTION


def test_each_stage_gets_its_own_policy_and_hooks():
    crew = CrewV1()
    for stage in ('plan', 'test', 'build', 'review', 'ship'):
        policy = crew.policy_for(Assignment('a', None, (), stage=stage))
        assert policy.direct_prompt and policy.outcome_reply and not policy.parse_legacy_reply
        assert policy.turn_hooks(type('I', (), {'workspace': '/w'})(), {}).stage == stage
    assert not crew.policy_for(Assignment('a', None, (), stage='review')).auto_acquire_write
    assert crew.policy_for(Assignment('a', None, (), stage='build')).auto_acquire_write


def test_plan_endpoint_returns_the_first_stage(monkeypatch):
    result = json.loads(json.dumps(plan(PlanRequest(
        agents=list(TEAM.values()), write_capable_agents=['ai_test', 'ai_build'],
        parameters={**TEAM, 'publish': 'push'}, preference='crew_v1'))))
    assert result['scheduler']['id'] == 'crew_v1' and result['structured_outcomes'] is True
    assert result['decision']['agents'] == ['ai_plan'] and result['decision']['stage'] == 'plan'


# --- the stage hooks ----------------------------------------------------------------------------

def test_markers_and_test_paths():
    assert marker('text\nHANDOFF: test\nmore\n`HANDOFF: build`', 'HANDOFF') == 'build'
    assert marker('**VERDICT: APPROVE**', 'VERDICT') == 'approve'
    assert marker('no line', 'VERDICT') is None
    for path in ('tests/test_x.py', 'src/a.test.tsx', 'pkg/x_test.go', 'src/__tests__/a.ts', 'e2e/login.spec.ts',
                 'conftest.py'):
        assert is_test_path(path), path
    for path in ('src/app.py', 'src/latest.ts', 'contest.py'):
        assert not is_test_path(path), path


def test_read_only_roles_and_the_tester_stay_in_their_lane():
    plan_turn, review_turn, test_turn = CrewTurn('plan'), CrewTurn('review'), CrewTurn('test')
    for turn in (plan_turn, review_turn):
        assert turn.before_tool('Edit', {'file_path': 'src/a.py'}).startswith('Error: CREW_READ_ONLY')
        assert turn.before_tool('Bash', {'command': 'rm -rf build'}).startswith('Error: CREW_READ_ONLY')
        assert turn.before_tool('Bash', {'command': 'git diff && grep -rn foo src'}) is None
        assert turn.before_tool('Bash', {'command': 'npx vitest run'}) is None      # checks may run
    assert test_turn.before_tool('Write', {'file_path': 'src/app.py'}).startswith('Error: CREW_TESTS_ONLY')
    assert test_turn.before_tool('Write', {'file_path': 'tests/test_app.py'}) is None
    assert CrewTurn('ship').before_tool('Edit', {'file_path': 'src/a.py'}).startswith('Error: CREW_SHIP_ONLY')
    # The Builder works under the ledger: no change before a plan.
    assert CrewTurn('build').before_tool('Edit', {'file_path': 'src/a.py'}).startswith('Error: LEDGER_PLAN_REQUIRED')
    assert 'Ledger' in CrewTurn('build').tools() and CrewTurn('plan').tools() == {}


def finish(turn, text, run=lambda command, seconds: 'ok'):
    async def no_review(_messages):
        raise AssertionError('no review in this test')
    return asyncio.run(turn.finish(text, run, no_review, lambda *_: None, 'm'))


def test_a_missing_routing_line_is_asked_for_once():
    turn = CrewTurn('review')
    verdict, feedback = finish(turn, 'Looks fine.')
    assert verdict == 'continue' and 'VERDICT: APPROVE' in feedback and 'VERDICT: CHANGES' in feedback
    assert finish(turn, 'Looks fine.') == ('accept', 'Looks fine.')
    assert finish(CrewTurn('plan'), 'Spec\nHANDOFF: build') == ('accept', 'Spec\nHANDOFF: build')
    assert 'Crew stage SHIP' in CrewTurn('ship', publish='push').system()
    assert 'push origin HEAD:refs/heads/main' in CrewTurn('ship', publish='push').system()
    assert 'do not push' in CrewTurn('ship', publish='commit').system()


def git(*args, cwd):
    env = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't',
           'GIT_COMMITTER_EMAIL': 't@t'}
    subprocess.run(['git', *args], cwd=cwd, env=env, check=True, capture_output=True, text=True)


def real_run(cwd):
    def run(command, _seconds):
        done = subprocess.run(['bash', '-c', command], capture_output=True, text=True, cwd=cwd)
        return done.stdout + done.stderr + (f'\n[exit code {done.returncode}]' if done.returncode else '')
    return run


def test_ship_is_verified_against_git(tmp_path):
    seed = tmp_path / 'seed'
    seed.mkdir()
    git('init', '-q', '-b', 'main', cwd=seed)
    (seed / 'a.txt').write_text('a\n')
    git('add', '.', cwd=seed)
    git('commit', '-qm', 'seed', cwd=seed)
    git('clone', '-q', '--bare', str(seed), str(tmp_path / 'origin.git'), cwd=tmp_path)
    git('clone', '-q', str(tmp_path / 'origin.git'), 'base', cwd=tmp_path)
    base = tmp_path / 'base'
    git('worktree', 'add', '-q', '-b', 'task/x', str(tmp_path / 'task'), cwd=base)
    work = tmp_path / 'task'
    turn = CrewTurn('ship', workspace=str(work), publish='push')
    run = real_run(work)

    (work / 'a.txt').write_text('changed\n')
    verdict, feedback = finish(turn, 'Shipped.', run)
    assert verdict == 'continue' and 'Uncommitted changes' in feedback
    git('commit', '-qam', 'TASK: change', cwd=work)
    verdict, feedback = finish(turn, 'Shipped.', run)
    assert verdict == 'continue' and 'is not on origin/main' in feedback
    git('push', '-q', 'origin', 'HEAD:main', cwd=work)
    verdict, text = finish(turn, 'Shipped.', run)
    assert verdict == 'accept' and 'committed and pushed to main' in text


def test_only_ship_pushes():
    for stage in ('test', 'build'):   # Planner and Reviewer already refuse every write
        turn = CrewTurn(stage)
        for name, arguments in (('Bash', {'command': 'git -C site push origin HEAD:task/x'}),
                                ('Bash', {'command': 'cd site && git push'}),
                                ('PushWithCompanyCredential', {'repository': 'site'})):
            assert 'CREW_PUSH_AT_SHIP' in (turn.before_tool(name, arguments) or ''), (stage, arguments)
    assert 'Error' in CrewTurn('review').before_tool('Bash', {'command': 'git push'})
    build = CrewTurn('build')
    assert 'CREW_PUSH_AT_SHIP' not in (build.before_tool('Bash', {'command': 'git commit -m "push the fix"'}) or '')
    assert 'CREW_PUSH_AT_SHIP' not in (build.before_tool('Bash', {'command': 'git log --oneline | grep push'}) or '')
    assert CrewTurn('ship', publish='push').before_tool('Bash', {'command': 'git push origin HEAD:refs/heads/main'}) is None
