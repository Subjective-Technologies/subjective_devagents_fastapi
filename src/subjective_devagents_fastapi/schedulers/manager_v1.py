"""manager_v1: Manager Strategy. One Manager owns the task and directs the team with @mentions.

- A message that @mentions no agent goes to the Manager. The Manager reads the request, decides
  what is needed and hands work to one teammate at a time by writing its @name in the reply.
- The teammate (Coder, Tester, Logs agent, or any other AI user of the chat) does that part and
  its reply goes back to the Manager, who decides the next step.
- The Manager's reply without an @mention of a teammate is its answer to the person: the task
  is done (or the Manager asked the person something).
- A message that @mentions one agent goes to that agent; its reply goes to the person.

The routing is the Crew relay's HANDOFF (same task revision, one agent at a time, the chat
shows every step). Each slot is a setting of kind 'agent', so the start wizard's AutoInvite
fills the Manager, Coder, Tester and Logs agent from the company's AI users.
"""
import re

from .models import (
    Action, ExecutionOutcome, ExecutionPolicy, SchedulerChoice, SchedulerDecision, SchedulerMetadata,
    SchedulerParameter, TaskRequest,
)
from .simple_v1 import SimpleV1, relaunch

# Setting id -> the stage its agent works in.
WORKER_SLOTS = {'coder': 'code', 'tester': 'test', 'logs': 'logs'}
MANAGE, WORK, DIRECT = 'manage', 'work', 'direct'
STAGES = (MANAGE, *WORKER_SLOTS.values(), WORK, DIRECT)


def mentioned(text, roster, exclude=()):
    """The roster agents @mentioned in text, in the order they first appear."""
    found = []
    for agent, names in roster:
        if agent in exclude:
            continue
        positions = [match.start() for name in names if name
                     for match in re.finditer(r'@' + re.escape(str(name).lstrip('@')) + r'(?![\w-])', text or '', re.I)]
        if positions:
            found.append((min(positions), agent))
    return tuple(agent for _position, agent in sorted(found))


def _policy(stage, assignment=None):
    def factory(identity, parameters=None):
        from ..manager_turn import ManagerTurn
        return ManagerTurn(stage, assignment, workspace=str(getattr(identity, 'workspace', '') or ''))
    return ExecutionPolicy(
        guard_coder_scoping=False, auto_acquire_write=stage != MANAGE, fixed_deadline=True,
        publish_task_workspace=False, parse_legacy_reply=False, direct_prompt=True, outcome_reply=True,
        turn_hooks=factory, autonomous=stage != DIRECT)


class ManagerV1:
    metadata = SchedulerMetadata(
        'manager_v1', '1.0.0', 'Manager Strategy',
        'A Manager owns the task: it takes every message that names no agent, gives each part of the work '
        'to a teammate with @name (Coder, Tester, Logs agent), reads their replies and decides the next step '
        'until the task is done. One agent works at a time; every step is a message in the chat.',
        parameters=(
            SchedulerParameter(
                'manager', 'Manager', 'agent', 'Owns the task end to end: plans it, hands each part to a teammate '
                'with @name, checks their reports and answers the person (manager_agent).', required=True),
            SchedulerParameter(
                'coder', 'Coder', 'agent', 'Changes the code when the Manager asks: implements, fixes, commits and '
                'pushes (coder_agent).', write_access=True),
            SchedulerParameter(
                'tester', 'Tester', 'agent', 'Writes and runs the tests the Manager asks for and reports what '
                'passed and failed (pytest_agent or selenium_agent).', write_access=True),
            SchedulerParameter(
                'logs', 'Logs agent', 'agent', 'Reads service logs, telemetry and deployment status for the Manager '
                '(loginspector_agent, observability_agent or incident_agent).'),
            SchedulerParameter(
                'publish', 'Publish', 'choice', 'What "done" includes. The runtime checks the task folder before the '
                'Manager answers the person; a push to main starts the repository\'s CI deploy.', default='push',
                choices=(SchedulerChoice('off', 'Leave the changes uncommitted'),
                         SchedulerChoice('commit', 'Commit'),
                         SchedulerChoice('push', 'Commit and push to main'))),
        ),
    )
    execution_policy = _policy(MANAGE)

    def compatible(self, request: TaskRequest) -> bool:
        return bool(request.agents)

    def policy_for(self, assignment):
        stage = getattr(assignment, 'stage', '') or MANAGE
        return _policy(stage if stage in STAGES else WORK, assignment)

    @staticmethod
    def stage_of(agent, parameters):
        if agent == parameters.get('manager'):
            return MANAGE
        return next((stage for slot, stage in WORKER_SLOTS.items() if parameters.get(slot) == agent), WORK)

    def start(self, request: TaskRequest) -> SchedulerDecision:
        parameters = request.parameters or {}
        manager = parameters.get('manager')
        addressed = tuple(agent for agent in request.addressed if agent in request.agents)
        named = addressed[0] if len(request.addressed) == 1 and len(addressed) == 1 else None
        if named and named != manager:
            # The person asked one teammate directly: it answers the person, not the Manager.
            return SchedulerDecision(Action.DISPATCH_AGENT, (named,), stage=DIRECT)
        if manager in request.agents:
            return SchedulerDecision(Action.DISPATCH_AGENT, (manager,), stage=MANAGE)
        # No Manager chosen yet (or it left the chat): the chat's only agent, or ask for one.
        return SimpleV1().start(request)

    def on_outcome(self, result: ExecutionOutcome) -> SchedulerDecision:
        failed_worker = self._failed_worker(result)
        if failed_worker:
            return failed_worker
        assignment = result.assignment
        if assignment and (assignment.stage or MANAGE) == MANAGE:
            again = relaunch(result, assignment.agent_id, MANAGE)
            if again:
                return again
        if result.decision_id or result.error_code in SimpleV1.RESUMABLE or result.status != 'completed':
            return SimpleV1().on_outcome(result)
        assignment = result.assignment
        if not assignment:
            return SchedulerDecision(Action.COMPLETE_TASK)
        parameters = dict(assignment.parameters)
        roster = assignment.roster
        members = {agent for agent, _names in roster}
        manager = parameters.get('manager') if parameters.get('manager') in members else None
        stage = assignment.stage or MANAGE
        if stage == DIRECT or not manager:
            return SchedulerDecision(Action.COMPLETE_TASK)
        if assignment.agent_id == manager:
            targets = mentioned(result.reply, roster, exclude=(manager,))
            if not targets:
                # No teammate named: this is the Manager's answer to the person.
                return SchedulerDecision(Action.COMPLETE_TASK)
            target = targets[0]
            return SchedulerDecision(Action.HANDOFF, (target,), stage=self.stage_of(target, parameters),
                                     note='The Manager gave you the work above. Do it, then report back to the Manager.')
        return SchedulerDecision(Action.HANDOFF, (manager,), stage=MANAGE,
                                 note='Your teammate reported back. Check the report and decide the next step.')

    # A teammate's turn that ended without a report (a timeout, a provider error, a block) goes
    # back to the Manager, who decides: retry with smaller steps, another teammate, or without it
    # (2026-12-13: the Selenium agent's 30-minute timeout ended the whole MCP grid task).
    WORKER_FAILURES = {'failed', 'timed_out', 'blocked'}

    def _failed_worker(self, result):
        assignment = result.assignment
        if (not assignment or result.decision_id or result.error_code in SimpleV1.RESUMABLE
                or result.status not in self.WORKER_FAILURES):
            return None
        parameters = dict(assignment.parameters)
        members = {agent for agent, _names in assignment.roster}
        manager = parameters.get('manager') if parameters.get('manager') in members else None
        stage = assignment.stage or MANAGE
        if not manager or assignment.agent_id == manager or stage in (MANAGE, DIRECT):
            return None
        reason = result.error_code or result.status
        return SchedulerDecision(
            Action.HANDOFF, (manager,), stage=MANAGE,
            note=(f'Your teammate\'s turn ended without a report ({reason}). Its messages above show how far it '
                  'got. Decide the next step: give it the remaining work again in smaller steps (a server or '
                  'watcher must run in the background), give it to another teammate, or finish without it.'))
