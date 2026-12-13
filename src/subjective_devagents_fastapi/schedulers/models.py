"""Versioned scheduler inputs and actions. No transport or execution dependencies."""
from dataclasses import dataclass, field, replace
from enum import Enum


@dataclass(frozen=True)
class SchedulerPin:
    id: str
    version: str


@dataclass(frozen=True)
class SchedulerChoice:
    value: str
    label: str


@dataclass(frozen=True)
class SchedulerParameter:
    """A setting a person gives a strategy for one chat, in the dialog shown when picking it.

    kind 'agent': one AI user of the chat (write_access: it must be allowed to write).
    kind 'choice': one of choices. Values travel as strings; the scheduler validates them.
    """
    id: str
    label: str
    kind: str
    description: str = ''
    required: bool = False
    default: str | None = None
    choices: tuple[SchedulerChoice, ...] = ()
    write_access: bool = False


@dataclass(frozen=True)
class SchedulerMetadata:
    id: str
    version: str
    display_name: str
    description: str
    enabled: bool = True
    is_default: bool = False
    # Settings the person can give this strategy per chat; none for the original strategies.
    parameters: tuple[SchedulerParameter, ...] = ()

    @property
    def pin(self) -> SchedulerPin:
        return SchedulerPin(self.id, self.version)


@dataclass(frozen=True)
class TaskRequest:
    agents: tuple[str, ...]
    addressed: tuple[str, ...] = ()
    orchestrators: tuple[str, ...] = ()
    dedicated_orchestrators: tuple[str, ...] = ()
    implementation_owners: tuple[str, ...] = ()
    write_capable_agents: tuple[str, ...] = ()
    write_required: bool = False
    repository_available: bool = False
    active_agent: str | None = None
    default_agent: str | None = None
    unbound_agents: tuple[str, ...] = ()
    # The chat's validated strategy settings (SchedulerParameter id -> value).
    parameters: dict = field(default_factory=dict)
    # Agents bound to the Coder role (Chat sends them; older Chat versions send none).
    coder_agents: tuple[str, ...] = ()

    def published_role_request(self) -> "TaskRequest":
        bound = tuple(agent for agent in self.agents if agent not in self.unbound_agents)
        if any(agent not in bound for agent in self.addressed):
            bound = ()
        return replace(self, agents=bound,
                       orchestrators=tuple(a for a in self.orchestrators if a in bound),
                       dedicated_orchestrators=tuple(a for a in self.dedicated_orchestrators if a in bound),
                       implementation_owners=tuple(a for a in self.implementation_owners if a in bound))


class Action(str, Enum):
    DISPATCH_AGENT = 'DISPATCH_AGENT'
    START_PIPELINE = 'START_PIPELINE'
    COMPLETE_TASK = 'COMPLETE_TASK'
    FAIL_TASK = 'FAIL_TASK'
    RESUME_EXECUTION = 'RESUME_EXECUTION'
    BLOCK_TASK = 'BLOCK_TASK'
    REQUEST_USER_INPUT = 'REQUEST_USER_INPUT'
    CANCEL_EXECUTION = 'CANCEL_EXECUTION'
    APPLY_COMPATIBILITY_RESULT = 'APPLY_COMPATIBILITY_RESULT'
    ROUTE_LEGACY_RESULT = 'ROUTE_LEGACY_RESULT'
    REQUEST_RESCOPE = 'REQUEST_RESCOPE'
    BLOCK_IMPLEMENTATION_SCOPE = 'BLOCK_IMPLEMENTATION_SCOPE'
    # A structured strategy passes the same task revision to the next agent (crew_v1).
    HANDOFF = 'HANDOFF'


@dataclass(frozen=True)
class SchedulerDecision:
    action: Action
    agents: tuple[str, ...] = ()
    decision_id: str | None = None
    manager: str | None = None
    mentioned_agents: tuple[str, ...] = ()
    # The strategy's stage the dispatched agent works in (crew_v1), and a short note for it.
    stage: str | None = None
    note: str = ''


@dataclass(frozen=True)
class Assignment:
    agent_id: str
    manager: str | None
    roster: tuple[tuple[str, tuple[str, ...]], ...]
    # The strategy stage of this dispatch and the chat's strategy settings, as (id, value) pairs.
    stage: str = ''
    parameters: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ExecutionOutcome:
    status: str
    decision_id: str | None = None
    error_code: str | None = None
    assignment: Assignment | None = None
    reply: str = ''


@dataclass(frozen=True)
class ExecutionPolicy:
    guard_coder_scoping: bool = True
    auto_acquire_write: bool = False
    fixed_deadline: bool = False
    publish_task_workspace: bool = True
    parse_legacy_reply: bool = True
    prompt_suffix: str = ''
    direct_prompt: bool = False
    # Give on_outcome the agent's reply with structured outcomes too (crew_v1 reads its handoff line).
    outcome_reply: bool = False
    # Optional per-turn hooks factory ((identity, chat strategy settings) -> hooks object) that the agent loop consults;
    # None for every scheduler that does not supply one, so their turns run unchanged.
    turn_hooks: object = None
    # The task runs to the end without the person: AskUser gets "decide yourself" instead of
    # stopping the task on a question (authorization questions still go to the person).
    autonomous: bool = False


class SchedulerError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_parameters(metadata: SchedulerMetadata, values: dict, request: TaskRequest) -> dict:
    """The chat's settings for this strategy, checked against the roster; defaults filled in.

    Settings saved for another strategy, or an agent that has left, are refused with a message
    the dialog shows, instead of silently doing something else.
    """
    specs = {spec.id: spec for spec in metadata.parameters}
    unknown = sorted(set(values or {}) - set(specs))
    if unknown:
        raise SchedulerError('SCHEDULER_PARAMETER_INVALID', f'{metadata.display_name} has no setting {unknown[0]}')
    cleaned = {}
    for spec in metadata.parameters:
        value = (values or {}).get(spec.id)
        value = spec.default if value in (None, '') else value
        if value in (None, ''):
            if spec.required:
                raise SchedulerError('SCHEDULER_PARAMETER_REQUIRED', f'Choose {spec.label} for {metadata.display_name}')
            continue
        if not isinstance(value, str):
            raise SchedulerError('SCHEDULER_PARAMETER_INVALID', f'{spec.label} must be text')
        if spec.kind == 'choice' and value not in {choice.value for choice in spec.choices}:
            raise SchedulerError('SCHEDULER_PARAMETER_INVALID', f'{spec.label}: {value} is not an option')
        if spec.kind == 'agent':
            if value not in request.agents:
                raise SchedulerError('SCHEDULER_PARAMETER_INVALID',
                                     f'{spec.label} is no longer an available AI user in this chat')
            if spec.write_access and request.write_required and value not in request.write_capable_agents:
                raise SchedulerError('SCHEDULER_PARAMETER_INVALID',
                                     f'{spec.label} lacks authorized workspace write access')
        cleaned[spec.id] = value
    return cleaned
