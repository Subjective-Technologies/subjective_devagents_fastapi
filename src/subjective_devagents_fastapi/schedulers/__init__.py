"""Collaboration schedulers hosted by DevAgents."""
import os

from .crew_v1 import CrewV1
from .ledger_v1 import LedgerV1
from .legacy import LegacyMultiAgent
from .manager_v1 import ManagerV1
from .registry import SchedulerRegistry
from .simple_v1 import SimpleV1
from .single_owner import SingleOwner

# Strategies Crew and Plan, Build, Verify replaced (2026-12-12). They are no longer offered or
# chosen for new work; a chat set to one plans with the default, and a task already running on
# one still finishes on it. Their code goes once no task uses them.
RETIRED = frozenset({'legacy_multi_agent', 'single_owner', 'simple_v1'})
DEFAULT = 'ledger_v1'


def retired() -> frozenset:
    """COLLABORATION_RETIRED_SCHEDULERS (comma list, may be empty) brings one back without a release."""
    value = os.environ.get('COLLABORATION_RETIRED_SCHEDULERS')
    return RETIRED if value is None else frozenset(item.strip() for item in value.split(',') if item.strip())


def configured_registry() -> SchedulerRegistry:
    registry = SchedulerRegistry()
    gone = retired()
    default = os.environ.get('COLLABORATION_DEFAULT_SCHEDULER', DEFAULT).strip()
    if default in gone:
        default = DEFAULT
    disabled = {value.strip() for value in os.environ.get('COLLABORATION_DISABLED_SCHEDULERS', '').split(',')}
    for scheduler in (LegacyMultiAgent(), SingleOwner(), SimpleV1(), LedgerV1(), CrewV1(), ManagerV1()):
        identifier = scheduler.metadata.id
        registry.register(scheduler, enabled=identifier not in disabled, default=identifier == default,
                          retired=identifier in gone)
    return registry
