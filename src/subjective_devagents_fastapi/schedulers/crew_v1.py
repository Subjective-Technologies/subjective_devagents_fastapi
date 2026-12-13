"""crew_v1: Crew. Plan, Test, Build, Review, Ship, by a small team that hands the task along.

Four roles, one task revision, one agent at a time, every handoff a message in the chat:

1. Planner (read-only) writes the spec: acceptance criteria with check commands, files, risks.
2. Tester writes failing tests for those criteria, test files only (skipped for tiny changes).
3. Builder, the only writer of product code, makes them pass under the task ledger: the runtime
   runs the checks itself and returns failures to the Builder.
4. Reviewer (read-only) reads the diff against the spec and runs the tests: APPROVE, or CHANGES
   that go back to the Builder.
5. Ship: after approval the Builder commits (and pushes), verified by the runtime.

Why this shape:
- Huang et al., AgentCoder (arXiv 2312.13010): tests written by an agent other than the one that
  writes the code catch more defects than self-written tests.
- Hong et al., MetaGPT (arXiv 2308.00352): fixed procedures and structured handoff documents
  instead of free conversation.
- Cemri et al., MAST (arXiv 2503.13657): most multi-agent failures are misalignment between
  agents and missing verification, so the routing is code, not a Manager model, and the
  runtime checks what the agents claim.
- Khatua et al., CooperBench (arXiv 2601.13295): concurrent writers conflict, so only one
  agent writes at a time and only the Builder touches product code.

Each role is a setting of kind 'agent', so the start wizard's AutoInvite fills it from the
company's AI users. The Chat API applies HANDOFF (same task revision, next agent, stage) and
bounds the number of handoffs per revision.
"""
from .models import (
    Action, ExecutionOutcome, ExecutionPolicy, SchedulerChoice, SchedulerDecision, SchedulerError, SchedulerMetadata,
    SchedulerParameter, TaskRequest,
)
from .simple_v1 import SimpleV1, relaunch

SLOTS = {'plan': 'planner', 'test': 'tester', 'build': 'builder', 'review': 'reviewer', 'ship': 'builder'}


def _hooks(stage):
    def factory(identity, parameters=None):
        from ..crew_turn import crew_turn_hooks
        return crew_turn_hooks(stage)(identity, parameters)
    return factory


def _policy(stage):
    return ExecutionPolicy(
        guard_coder_scoping=False, auto_acquire_write=stage in {'test', 'build', 'ship'}, fixed_deadline=True,
        publish_task_workspace=False, parse_legacy_reply=False, direct_prompt=True, outcome_reply=True,
        turn_hooks=_hooks(stage), autonomous=True)


POLICIES = {stage: _policy(stage) for stage in SLOTS}


class CrewV1:
    metadata = SchedulerMetadata(
        'crew_v1', '1.0.0', 'Crew',
        'A team hands the task along in the chat: the Planner writes the spec and its checks, the Tester '
        'writes failing tests, the Builder makes them pass (the runtime runs the checks), the Reviewer '
        'approves or sends it back, then the Builder publishes. One writer at a time.',
        parameters=(
            SchedulerParameter(
                'planner', 'Planner', 'agent', 'Reads the code and writes the spec: acceptance criteria with check '
                'commands, files to change, risks. Never changes files (architect_agent). Empty: the Builder '
                'plans its own work.'),
            SchedulerParameter(
                'tester', 'Tester', 'agent', 'Writes failing tests for the acceptance criteria before the build, '
                'test files only (pytest_agent or selenium_agent). Empty: no test-first stage.', write_access=True),
            SchedulerParameter(
                'builder', 'Builder', 'agent', 'The only agent that changes product code: makes the tests and checks '
                'pass, fixes review findings, publishes (coder_agent).', required=True, write_access=True),
            SchedulerParameter(
                'reviewer', 'Reviewer', 'agent', 'Reads the diff against the spec and runs the tests, then approves '
                'or lists concrete changes. Never changes files (code_review_agent). Empty: no review stage.'),
            SchedulerParameter(
                'publish', 'Publish', 'choice', 'What happens after the Reviewer approves. The runtime verifies '
                'the commit and the push itself; a push to main starts the repository\'s CI deploy.', default='push',
                choices=(SchedulerChoice('off', 'Leave the changes uncommitted'),
                         SchedulerChoice('commit', 'Commit'),
                         SchedulerChoice('push', 'Commit and push to main'))),
        ),
    )
    execution_policy = POLICIES['build']

    def compatible(self, request: TaskRequest) -> bool:
        return bool(request.agents)

    def policy_for(self, assignment):
        return POLICIES.get(getattr(assignment, 'stage', '') or 'build', POLICIES['build'])

    @staticmethod
    def first_stage(parameters, agents):
        for stage in ('plan', 'test', 'build'):
            if parameters.get(SLOTS[stage]) in agents:
                return stage
        return None

    def start(self, request: TaskRequest) -> SchedulerDecision:
        parameters = request.parameters or {}
        addressed = tuple(agent for agent in request.addressed if agent in request.agents)
        named = addressed[0] if len(request.addressed) == 1 and len(addressed) == 1 else None
        if request.active_agent and named in (None, request.active_agent):
            if request.active_agent not in request.agents:
                raise SchedulerError('SCHEDULER_AGENT_UNAVAILABLE', 'The current Crew agent is unavailable')
            # The task continues where it is (an answer to the stage agent's question).
            return SchedulerDecision(Action.DISPATCH_AGENT, (request.active_agent,))
        if named:
            # The person @mentioned one agent: it takes the task, at its own stage, even while
            # the relay is with another agent ("@Coder Agent do what the code review agent said"
            # went to the Reviewer again, TAGGY-3579, 2026-12-12).
            stage = next((stage for stage in ('plan', 'test', 'build', 'review')
                          if parameters.get(SLOTS[stage]) == named), 'build')
            return SchedulerDecision(Action.DISPATCH_AGENT, (named,), stage=stage)
        stage = self.first_stage(parameters, request.agents)
        if not stage:
            raise SchedulerError('SCHEDULER_PARAMETER_REQUIRED', 'Choose the Builder for Crew')
        return SchedulerDecision(Action.DISPATCH_AGENT, (parameters[SLOTS[stage]],), stage=stage)

    def on_outcome(self, result: ExecutionOutcome) -> SchedulerDecision:
        assignment = result.assignment
        again = relaunch(result, getattr(assignment, 'agent_id', None), getattr(assignment, 'stage', None) or 'build')
        if again:
            return again
        if result.decision_id or result.error_code in SimpleV1.RESUMABLE or result.status != 'completed':
            return SimpleV1().on_outcome(result)
        assignment = result.assignment
        if not assignment:
            return SchedulerDecision(Action.COMPLETE_TASK)
        from ..crew_turn import marker

        parameters = dict(assignment.parameters)
        roster = {agent for agent, _names in assignment.roster}
        slot = lambda name: parameters.get(name) if parameters.get(name) in roster else None
        stage = assignment.stage or 'build'
        builder = slot('builder') or assignment.agent_id
        publish = parameters.get('publish', 'push')

        def to(next_stage, agent, note=''):
            return SchedulerDecision(Action.HANDOFF, (agent,), stage=next_stage, note=note)

        def after_build():
            if slot('reviewer'):
                return to('review', slot('reviewer'), 'The Builder finished; review the change.')
            return after_review()

        def after_review():
            if publish in {'commit', 'push'}:
                return to('ship', builder, 'Approved; publish the change.')
            return SchedulerDecision(Action.COMPLETE_TASK)

        if stage == 'plan':
            wanted = marker(result.reply, 'HANDOFF')
            if wanted == 'review':
                # The work is built and the person only asked to finish or publish it: "commit push
                # deploy all" became a new plan and another review loop (TAGGY-3575, 2026-12-12).
                if slot('reviewer'):
                    return to('review', slot('reviewer'), 'The change is already built; review it so it can ship.')
                return after_review()
            if wanted != 'build' and slot('tester'):
                return to('test', slot('tester'), 'The Planner wrote the spec; write the tests first.')
            return to('build', builder, 'The Planner wrote the spec; build it.')
        if stage == 'test':
            return to('build', builder, 'The Tester wrote the tests; make them pass.')
        if stage == 'build':
            if marker(result.reply, 'HANDOFF') == 'plan' and slot('planner'):
                return to('plan', slot('planner'), 'The Builder says the plan does not work; revise it.')
            return after_build()
        if stage == 'review':
            if marker(result.reply, 'VERDICT') == 'changes':
                return to('build', builder, 'The Reviewer asked for changes; fix each point.')
            return after_review()
        return SchedulerDecision(Action.COMPLETE_TASK)
