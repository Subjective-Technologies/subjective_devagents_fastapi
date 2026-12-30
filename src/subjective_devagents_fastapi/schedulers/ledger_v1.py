"""ledger_v1: Plan, Build, Verify.

One agent owns the whole task (one writer, full context). It records a task ledger before
its first change; the runtime, not the agent, runs the acceptance checks when the agent
finishes, sends failures back to the same agent, forces one re-plan when progress stalls,
and gives large changes one independent read-only review. Built on these findings:

- Cemri et al., "Why Do Multi-Agent LLM Systems Fail?" (MAST, arXiv 2503.13657): most
  failures are design, inter-agent misalignment and missing verification.
- Fourney et al., Magentic-One (arXiv 2411.04468): task ledger, progress ledger, re-plan
  when stalled.
- Xia et al., Agentless (arXiv 2407.01489): fixed localize, repair, validate pipeline.
- Khatua et al., CooperBench (arXiv 2601.13295) and Jwalapuram et al., The Illusion of
  Multi-Agent Advantage (arXiv 2606.13003): several writers lose to one.

The ledger, its evidence and its counters belong to the task, not to one turn (TAGGY-3670): they are
kept in the task's journal record. A technical failure still gets a fresh turn, and a turn that ran out
of time a successor, but attempts, re-plans, reviews, publish attempts, idle turns and agent time are
one allowance since the person last wrote. Used up, the task stops with the reason. A criterion only
the person can check leaves the task waiting for them, never done.

Settings per chat (the dialog shown when the strategy is picked): Owner, and Publish
(off, commit, or commit and push, each verified by the runtime). Outcome mapping is the same as simple_v1. Agent choice too, except that a message that
addresses nobody in a channel of several AI users goes to the Coder (or, without one, to an
implementation owner) instead of being refused: one owner does the whole task here.
"""
from .models import (
    Action, ExecutionPolicy, SchedulerChoice, SchedulerDecision, SchedulerError, SchedulerMetadata, SchedulerParameter,
)
from .simple_v1 import SimpleV1, relaunch


def _turn_hooks(identity, parameters=None):
    from ..ledger_turn import ledger_turn_hooks
    return ledger_turn_hooks(identity, parameters)


class LedgerV1(SimpleV1):
    metadata = SchedulerMetadata(
        'ledger_v1', '1.0.0', 'Plan, Build, Verify',
        'One agent plans acceptance checks, builds, and the runtime runs the checks itself; '
        'failures go back to the agent, stalls force a re-plan, large changes get an independent review.',
        parameters=(
            SchedulerParameter(
                'agent', 'Owner', 'agent', 'The AI user that plans, builds and verifies a task that @mentions nobody. '
                'Empty: the Coder, or another AI user that can write code.', write_access=True),
            SchedulerParameter(
                'publish', 'Publish', 'choice', 'What happens after the checks pass. The runtime verifies the '
                'commit and the push itself; a push to main starts the repository\'s CI deploy.', default='push',
                choices=(SchedulerChoice('off', 'Leave the changes uncommitted'),
                         SchedulerChoice('commit', 'Commit'),
                         SchedulerChoice('push', 'Commit and push to main'))),
        ),
    )
    execution_policy = ExecutionPolicy(
        guard_coder_scoping=False, auto_acquire_write=True, fixed_deadline=True,
        publish_task_workspace=False, parse_legacy_reply=False, direct_prompt=True,
        turn_hooks=_turn_hooks, autonomous=True,
    )

    def on_outcome(self, result):
        # A limit of the task's ledger, criteria that wait for the person, or a blocker the agent
        # recorded (no error code): a fresh turn meets the same wall, so the task stops with the
        # reason. The ledger's counters belong to the task; only the person's next message resets them.
        if result.status == 'blocked' and (
                not result.error_code or result.error_code.startswith('LEDGER_')
                or result.error_code == 'FUNCTIONAL_ACCEPTANCE_PENDING'):
            return super().on_outcome(result)
        assignment = result.assignment
        again = relaunch(result, getattr(assignment, 'agent_id', None), 'build')
        return again or super().on_outcome(result)

    def start(self, request):
        try:
            return super().start(request)
        except SchedulerError as error:
            if error.code != 'SCHEDULER_AGENT_SELECTION_REQUIRED' or request.addressed:
                raise
        eligible = set(request.write_capable_agents if request.write_required else request.agents)
        for agent in (*request.coder_agents, *request.implementation_owners):
            if agent in eligible:
                return SchedulerDecision(Action.DISPATCH_AGENT, (agent,))
        raise SchedulerError('SCHEDULER_AGENT_SELECTION_REQUIRED',
                             'Address one available AI user to start this task')
