"""Production catalogue since 2026-12-12: Crew and Plan, Build, Verify; the older strategies are retired."""
from subjective_devagents_fastapi.schedulers import configured_registry
from subjective_devagents_fastapi.schedulers.api import PlanRequest, catalog, plan
from subjective_devagents_fastapi.schedulers.models import SchedulerPin
from subjective_devagents_fastapi.schedulers.selector import select
from subjective_devagents_fastapi.schedulers.models import TaskRequest


def production(monkeypatch):
    for name in ('COLLABORATION_RETIRED_SCHEDULERS', 'COLLABORATION_DEFAULT_SCHEDULER',
                 'COLLABORATION_DISABLED_SCHEDULERS', 'COLLABORATION_EXECUTION_MODE'):
        monkeypatch.delenv(name, raising=False)


def test_only_crew_and_plan_build_verify_are_offered_and_pbv_is_the_default(monkeypatch):
    production(monkeypatch)
    rows = catalog(repository_available=True)['schedulers']
    assert {row['id'] for row in rows} == {'crew_v1', 'ledger_v1', 'manager_v1'}
    assert [row['id'] for row in rows if row['is_default']] == ['ledger_v1']
    # A configured default that is retired falls back to Plan, Build, Verify.
    monkeypatch.setenv('COLLABORATION_DEFAULT_SCHEDULER', 'legacy_multi_agent')
    assert [row['id'] for row in catalog()['schedulers'] if row['is_default']] == ['ledger_v1']


def test_a_chat_set_to_a_retired_strategy_plans_with_the_default(monkeypatch):
    production(monkeypatch)
    for retired in ('legacy_multi_agent', 'simple_v1', 'single_owner'):
        result = plan(PlanRequest(agents=['ai_coder'], preference=retired))
        assert result['scheduler'] == {'id': 'ledger_v1', 'version': '1.0.0'}
        assert result['retired_preference']['id'] == retired
        assert result['retired_preference']['replacement'] == 'Plan, Build, Verify'
        assert result['retired_preference']['name'] in {'Legacy multi-agent', 'Direct LLM', 'Single owner'}
        assert list(result['decision']['agents']) == ['ai_coder']
    assert 'retired_preference' not in plan(PlanRequest(agents=['ai_coder'], preference='crew_v1',
                                                        parameters={'builder': 'ai_coder'}))


def test_a_task_already_running_on_a_retired_strategy_finishes_on_it(monkeypatch):
    production(monkeypatch)
    registry = configured_registry()
    pinned = select(registry, TaskRequest(('ai_coder',)), pinned=SchedulerPin('legacy_multi_agent', '1.0.0'))
    assert pinned.metadata.id == 'legacy_multi_agent'


def test_one_setting_brings_them_back(monkeypatch):
    production(monkeypatch)
    monkeypatch.setenv('COLLABORATION_RETIRED_SCHEDULERS', '')
    assert {row['id'] for row in catalog(repository_available=True)['schedulers']} == {
        'legacy_multi_agent', 'single_owner', 'simple_v1', 'ledger_v1', 'crew_v1', 'manager_v1'}
