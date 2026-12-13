"""Runtime capability routing: the assigned action, not the role name, selects the runtime.

Production 2026-11-15: Coder ran with Node 22, Integration got /usr/bin/node v18 and a
read-only shell that refused `npm run build`/`tsc`, although Manager assigned tests, tsc
and build, and the project's CI pins Node 22.
"""
from dataclasses import replace
import json
import os
import stat
import time

import pytest

from subjective_devagents_fastapi import runtime_profiles as rp
from subjective_devagents_fastapi.channel_coordination import ChannelSession
from subjective_devagents_fastapi.language_models import ApiAgent, Identity, ModelRequest
from subjective_devagents_fastapi.language_models.contracts import ModelError
from test_api_agent import ScriptedProxy, completion, tool_call
from test_channel_coordination import Journal


def fake_node(root, version):
    folder = root / version / 'bin'
    folder.mkdir(parents=True)
    binary = folder / 'node'
    binary.write_text(f'#!/bin/sh\necho fake-{version}\n')
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    return folder


@pytest.fixture
def toolchains(tmp_path, monkeypatch):
    nodes = tmp_path / 'nvm' / 'versions' / 'node'
    bins = {v: fake_node(nodes, v) for v in ('v18.20.4', 'v22.23.4', 'v24.20.0')}
    monkeypatch.setenv('SUBJECTIVE_RUNTIME_NODE_DIRS', str(nodes))
    monkeypatch.setenv('NVM_DIR', str(tmp_path / 'no-nvm'))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    rp._PINS.clear()
    rp.node_toolchains(refresh=True)
    yield bins
    rp._PINS.clear()
    rp._TOOLCHAINS.clear()


def test_semver_constraints_map_to_installed_majors(toolchains):
    pick = lambda spec: rp.select_node(rp._major_constraints(spec)).major
    assert pick('22') == 22 and pick('v22.1.0') == 22 and pick('^22.0.0') == 22 and pick('22.x') == 22
    assert pick('>=18 <23') == 22 and pick('>=20') == 24 and pick('18 || 22') == 22
    assert rp._major_constraints('lts/*') is None
    assert rp.select_node(rp._major_constraints('26')) is None


def test_project_pin_precedence_nvmrc_engines_ci(tmp_path, toolchains):
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    (repo / '.github' / 'workflows').mkdir(parents=True)
    (repo / '.github' / 'workflows' / 'ci.yml').write_text("steps:\n  - uses: actions/setup-node@v4\n    with:\n      node-version: '22'\n")
    web = repo / 'web' / 'src'
    web.mkdir(parents=True)
    alternatives, source = rp.project_node_pin(web, repo)
    assert rp.select_node(alternatives).major == 22 and source.endswith('ci.yml#node-version')
    (repo / 'web' / 'package.json').write_text(json.dumps({'engines': {'node': '>=24'}}))
    rp._PINS.clear()
    alternatives, source = rp.project_node_pin(web, repo)
    assert rp.select_node(alternatives).major == 24 and source.endswith('package.json#engines.node')
    (repo / 'web' / '.nvmrc').write_text('18\n')
    rp._PINS.clear()
    alternatives, source = rp.project_node_pin(web, repo)
    assert rp.select_node(alternatives).major == 18 and source.endswith('.nvmrc')


def test_pinned_node_is_first_on_the_agent_path(tmp_path, toolchains, monkeypatch):
    """Coder and verifier both get the project's Node, not /usr/bin/node."""
    workspace = tmp_path / 'workspace'
    (workspace / 'dashboard').mkdir(parents=True)
    (workspace / 'dashboard' / '.nvmrc').write_text('22')
    identity = Identity('runtime', 'codex', model='m', strategy='api_agent', workspace=str(workspace),
                        home=str(tmp_path), sandbox='workspace-write', api_base_url='http://unused', api_key_env='TEST_KEY')
    monkeypatch.setenv('TEST_KEY', 'fixture')
    with ScriptedProxy([completion(tool_calls=[tool_call('1', 'Bash', command='cd dashboard && node --version')]),
                        completion(tool_calls=[tool_call('2', 'Bash', command='node --version')]),
                        completion(content='done')]) as proxy:
        result = ApiAgent().run(ModelRequest('t', replace(identity, api_base_url=proxy.url), 'check', timeout=10),
                                lambda *_: None, lambda: False)
    assert result.status == 'completed'
    outputs = [m['content'] for m in proxy.requests[-1][2]['messages'] if m['role'] == 'tool']
    assert outputs[0].strip() == 'fake-v22.23.4'
    # No pin at the workspace root: the host default stays as it was.
    assert 'fake-' not in outputs[1]


def test_requirements_come_from_the_latest_instruction(tmp_path, toolchains):
    req = rp.requirements_for('History mentions on Node 20 long ago.' + 'x' * 7000 + '@Integration Agent: run tests, run tsc and build on Node 22')
    assert req.test_exec and req.build_exec and req.node_majors == {22}
    assert rp.requirements_for('run Node 22 tests').node_majors == {22}
    # Quoted history is not an instruction.
    assert rp.requirements_for('Integration got Node 18 and Node 20 is EOL').node_majors == set()
    workspace = tmp_path / 'ws'
    (workspace / 'clients' / 'web').mkdir(parents=True)
    (workspace / 'clients' / 'web' / '.nvmrc').write_text('24')
    req = rp.requirements_for('verify clients/web please', workspace)
    assert req.node_majors == {24} and req.node_sources[24].endswith('.nvmrc')


def test_capability_mismatch_selects_the_compatible_profile(toolchains):
    """Runtime A: Node 18, read-only. Runtime B: Node 22 with build. The task needs B."""
    a = rp.RuntimeProfile('A', 'read-only', ('v18.20.4',))
    b = rp.RuntimeProfile('B', 'read-only', ('v22.23.4',), test_exec=True, build_exec=True)
    need = rp.Requirements(test_exec=True, build_exec=True, node_majors={22})
    assert rp.select_profile(need, [a, b]).runtime_id == 'B'


def test_no_compatible_runtime_is_an_immediate_explicit_blocker(toolchains):
    need = rp.Requirements(test_exec=True, node_majors={26})
    with pytest.raises(ModelError) as error:
        rp.select_profile(need, rp.available_profiles('id', 'read-only', verify_allowed=True))
    assert error.value.code == 'BLOCKED_NO_COMPATIBLE_RUNTIME' and 'Node 26 not installed' in str(error.value)


def test_browser_assignment_is_blocked_when_the_runtime_has_no_browser(monkeypatch, toolchains):
    """A browser task must fail before any model call. Reading the repo is not a substitute."""
    monkeypatch.delenv('SUBJECTIVE_BROWSER_EXEC', raising=False)
    need = rp.requirements_for('Run the browser test and click Apply in the UML code view')
    assert need.browser_exec is True
    profiles = rp.available_profiles('id', 'workspace-write', verify_allowed=True)
    assert all(profile.browser_exec is False for profile in profiles)
    with pytest.raises(ModelError) as error:
        rp.select_profile(need, profiles)
    assert error.value.code == 'BLOCKED_NO_COMPATIBLE_RUNTIME'
    assert 'missing browser_exec' in str(error.value)
    compatible = rp.RuntimeProfile('browser', 'read-only', (), test_exec=True, browser_exec=True)
    assert rp.select_profile(need, [compatible]).runtime_id == 'browser'


def test_select_runtime_rejects_browser_work_without_a_model(tmp_path, monkeypatch):
    monkeypatch.delenv('SUBJECTIVE_BROWSER_EXEC', raising=False)
    from subjective_devagents_fastapi.collaboration import select_runtime
    identity = Identity('runtime', 'claude', model='t', strategy='api_agent', workspace=str(tmp_path), home=str(tmp_path),
                        sandbox='read-only', api_base_url='http://unused', api_key_env='K')
    with pytest.raises(ModelError) as error:
        select_runtime({'mode': 'read', 'role_file': 'agents/roles/architecture_compliance_agent.md'}, identity,
                       'Exercise the browser and click Apply')
    assert error.value.code == 'BLOCKED_NO_COMPATIBLE_RUNTIME'
    assert 'browser_exec' in str(error.value)


def test_a_test_run_also_gets_the_browser_when_the_host_has_one(tmp_path, monkeypatch):
    """Production 2026-12-13: a Tester's `npx playwright test` was refused mid-turn."""
    from subjective_devagents_fastapi import collaboration
    identity = Identity('tester', 'claude', model='t', strategy='api_agent', workspace=str(tmp_path), home=str(tmp_path),
                        sandbox='read-only', api_base_url='http://unused', api_key_env='K')
    tester = {'mode': 'read', 'role_file': 'agents/roles/pytest_agent.md'}
    monkeypatch.setattr(rp, 'browser_runtime_validated', lambda: True)
    selected, _ = collaboration.select_runtime(tester, identity, 'Run the tests', capabilities=['test_exec'])
    assert selected.test_exec and selected.browser_exec
    selected, _ = collaboration.select_runtime(tester, identity, 'Run the tests', capabilities=['test_exec'],
                                               grants=['fs_read', 'test_exec'])
    assert selected.test_exec and not selected.browser_exec
    monkeypatch.setattr(rp, 'browser_runtime_validated', lambda: False)
    selected, _ = collaboration.select_runtime(tester, identity, 'Run the tests', capabilities=['test_exec'])
    assert selected.test_exec and not selected.browser_exec


def test_editor_rename_does_not_require_host_write(tmp_path):
    from subjective_devagents_fastapi.collaboration import select_runtime

    identity = Identity('architect', 'codex', workspace=str(tmp_path), sandbox='workspace-write')
    architect = {'mode': 'read', 'role_file': 'agents/roles/architect_agent.md'}
    request = 'Change the interface name of Scheduler by MyScheduler'
    with pytest.raises(ModelError, match='no write access'):
        select_runtime(architect, identity, request, capabilities=['fs_write'])

    selected, requirements = select_runtime(architect, identity, request, capabilities=['fs_write'], editor=True)
    assert selected.sandbox == 'read-only'
    assert not requirements.runtime_capabilities()
    assert not any((selected.fs_read, selected.fs_write, selected.git_read, selected.git_write,
                    selected.shell_exec, selected.test_exec, selected.build_exec, selected.browser_exec,
                    selected.network_access))


def test_least_privileged_profile_wins(toolchains):
    profiles = rp.available_profiles('id', 'read-only', verify_allowed=True)
    assert rp.select_profile(rp.Requirements(), profiles).runtime_id == 'id:read'
    assert rp.select_profile(rp.Requirements(build_exec=True), profiles).runtime_id == 'id:verify'


@pytest.mark.parametrize('command', [
    'npm test', 'npm run build', 'npx tsc --noEmit', 'tsc -p .', 'cd web && npm run build && npm test',
    'npm run typecheck 2>&1 | tail -n 40', 'pnpm build', 'yarn test', 'python -m pytest -q', 'go test ./...',
    'make test', '. ~/.nvm/nvm.sh && nvm use 22 && npm test', 'CI=1 npx vitest run', 'npm run test:unit',
])
def test_verification_commands_are_recognized(command):
    assert rp.is_verification_command(command)


@pytest.mark.parametrize('command', [
    'npm install', 'npm ci', 'npm run deploy', 'rm -rf dist', 'npm test > out.txt', 'npm test; rm x',
    'npm test || rm x', 'npm test & sleep 1', 'npx tsc $(echo)', 'npm run build | tee log', 'cd web',
    'git commit -am x', 'npx wrangler deploy', 'npm test | sed -i s/a/b/ f',
])
def test_non_verification_commands_are_rejected(command):
    assert not rp.is_verification_command(command)


def verify_session(tmp_path, verification):
    root = tmp_path / 'workspace'
    root.mkdir(exist_ok=True)
    identity = Identity('runtime', 'codex', model='t', strategy='api_agent', workspace=str(root), home=str(tmp_path),
                        sandbox='read-only', api_base_url='http://unused', api_key_env='TEST_KEY')
    session = ChannelSession({'channel_id': 'c', 'dispatch_id': 'd', 'instance_id': 'ai_integration:1', 'workflow_id': 'workflow'},
                             'ai_integration', 'Bearer test-only', client=Journal())
    session.verification = verification
    session.start(identity, 'published', 'integration_agent')
    return session


def test_verify_profile_runs_build_and_tsc_but_never_edits(tmp_path):
    session = verify_session(tmp_path, True)
    for command in ('npm run build', 'npx tsc --noEmit', 'cd web && npm run build && npm test 2>&1 | tail -n 20'):
        session.guard('Bash', {'command': command})
    for command in ('rm -rf src', 'echo x > src/a.ts', 'npm install left-pad', 'git commit -am x'):
        with pytest.raises(ModelError):
            session.guard('Bash', {'command': command})
    with pytest.raises(ModelError):
        session.guard('Write', {'file_path': 'src/a.ts'})


def test_plain_read_profile_still_blocks_build(tmp_path):
    session = verify_session(tmp_path, False)
    with pytest.raises(ModelError) as error:
        session.guard('Bash', {'command': 'npm run build'})
    assert 'no verify profile' in str(error.value)


def test_runtime_profile_is_reported_at_start(tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    journal = Journal()
    session = ChannelSession({'channel_id': 'c', 'dispatch_id': 'd', 'instance_id': 'i', 'workflow_id': 'workflow'},
                             'ai_integration', 'Bearer x', client=journal)
    session.runtime_profile = {'runtime_id': 'r:verify', 'sandbox': 'read-only'}
    identity = Identity('runtime', 'codex', model='t', strategy='api_agent', workspace=str(root), home=str(tmp_path),
                        sandbox='read-only', api_base_url='http://unused', api_key_env='K')
    session.start(identity, 'published', 'integration_agent')
    assert next(c for c in journal.calls if c['op'] == 'start')['runtime_profile']['runtime_id'] == 'r:verify'


def test_select_runtime_gives_integration_the_verify_profile(tmp_path, toolchains):
    from subjective_devagents_fastapi.collaboration import select_runtime
    identity = Identity('runtime', 'claude', model='t', strategy='api_agent', workspace=str(tmp_path), home=str(tmp_path),
                        sandbox='workspace-write', api_base_url='http://unused', api_key_env='K')
    profile, requirements = select_runtime({'mode': 'read', 'role_file': 'agents/roles/integration_agent.md'}, identity,
                                           'Manager: @Integration Agent run tests, run tsc, run build on Node 22')
    assert profile.runtime_id.endswith(':verify') and profile.build_exec and requirements.node_majors == {22}
    writer, _ = select_runtime({'mode': 'write', 'role_file': 'agents/roles/coder_agent.md'}, identity, 'Implement it')
    assert writer.sandbox == 'workspace-write'
    with pytest.raises(ModelError) as error:
        select_runtime({'mode': 'read', 'role_file': 'agents/roles/integration_agent.md'}, identity, 'run tests on Node 26')
    assert error.value.code == 'BLOCKED_NO_COMPATIBLE_RUNTIME'


@pytest.mark.parametrize(('stage', 'assignment', 'needs', 'suffix'), [
    ('planning', 'Plan XMI editing. The feature must pass end-to-end browser verification before DONE.',
     ['fs_read'], ':read'),
    ('implementation', 'Implement the XMI Code view. Later the verifier will run Playwright end-to-end tests.',
     ['fs_read', 'fs_write'], ''),
    ('verification', 'Run unit and build checks without running the browser suite.',
     ['fs_read', 'test_exec', 'build_exec'], ':verify'),
])
def test_approved_stage_selects_least_privileged_profile(tmp_path, monkeypatch, stage, assignment, needs, suffix):
    from subjective_devagents_fastapi.collaboration import select_runtime
    monkeypatch.delenv('SUBJECTIVE_BROWSER_EXEC', raising=False)
    identity = Identity('runtime', 'codex', workspace=str(tmp_path), sandbox='workspace-write')
    agent = {'mode': 'write', 'role_file': 'agents/roles/constellation.md', 'display_name': 'January'}
    selected, required = select_runtime(agent, identity, assignment, stage=stage, capabilities=needs,
                                        grants=['fs_read', 'fs_write', 'test_exec', 'build_exec', 'browser_exec'])
    assert selected.runtime_id == 'runtime' + suffix
    assert required.summary()['required_runtime_capabilities'] == sorted(needs)
    assert not selected.browser_exec


def test_verified_browser_and_write_permissions_are_independent(tmp_path, monkeypatch):
    from subjective_devagents_fastapi.collaboration import select_runtime
    identity = Identity('runtime', 'codex', workspace=str(tmp_path), sandbox='workspace-write')
    agent = {'mode': 'read', 'role_file': 'agents/roles/november.md'}
    needs = ['fs_read', 'test_exec', 'browser_exec']
    monkeypatch.setattr(rp, 'browser_runtime_validated', lambda: False)
    with pytest.raises(ModelError, match='missing browser_exec'):
        select_runtime(agent, identity, 'Verify XMI', stage='functional_verification', capabilities=needs, grants=needs)
    monkeypatch.setattr(rp, 'browser_runtime_validated', lambda: True)
    selected, _ = select_runtime(agent, identity, 'Verify XMI', stage='functional_verification', capabilities=needs, grants=needs)
    assert selected.sandbox == 'read-only' and selected.browser_exec and not selected.fs_write
    assert not selected.build_exec
    with pytest.raises(ModelError, match='not authorized for browser_exec'):
        select_runtime(agent, identity, '', stage='functional_verification', capabilities=needs, grants=needs[:-1])
    with pytest.raises(ModelError, match='no write access'):
        select_runtime(agent, identity, '', stage='implementation', capabilities=['fs_write'], grants=['fs_write'])


# --- a follow-up message must not downgrade the dispatch -------------------------------
#
# Reported 2026-11-21 under the Direct LLM scheduler: the user answered "go ahead" to a
# plan, and the dispatch that ran came back
#   "This dispatch is read-only with no test_exec and no git write capability:
#    vitest and git commands are rejected with BLOCKED_EXECUTION_CAPABILITY."
# Capability intent was re-derived from that one message. "go ahead" names no task kind,
# so nothing was required, and select_profile correctly returned the least-privileged
# profile for a dispatch that was asked for nothing.

GRANTS = ['fs_read', 'fs_write', 'shell_exec', 'git_read', 'git_write', 'test_exec', 'build_exec']


def runtime_identity(tmp_path, sandbox='workspace-write'):
    return Identity('runtime', 'claude', model='t', strategy='api_agent', workspace=str(tmp_path),
                    home=str(tmp_path), sandbox=sandbox, api_base_url='http://unused', api_key_env='K')


def test_a_direct_dispatch_keeps_its_granted_tools_when_the_message_says_nothing(tmp_path, toolchains):
    from subjective_devagents_fastapi.collaboration import select_runtime

    identity = runtime_identity(tmp_path)
    agent = {'mode': 'write', 'role_file': 'agents/roles/coder_agent.md'}
    weak, _ = select_runtime(agent, identity, 'go ahead', grants=GRANTS)
    assert not weak.test_exec and not weak.git_write, 'precondition: nothing is asked for'

    chosen, requirements = select_runtime(agent, identity, 'go ahead', grants=GRANTS, direct=True)
    assert chosen.test_exec and chosen.git_write and chosen.fs_write
    assert {'test_exec', 'git_write'} <= requirements.runtime_capabilities()


def test_widening_never_exceeds_the_agents_grants(tmp_path, toolchains):
    """Authorization still decides: a read-only agent stays read-only, with no hard block."""
    from subjective_devagents_fastapi.collaboration import select_runtime

    identity = runtime_identity(tmp_path, sandbox='read-only')
    agent = {'mode': 'read', 'role_file': 'agents/roles/integration_agent.md'}
    chosen, requirements = select_runtime(agent, identity, 'go ahead', grants=['fs_read', 'test_exec'],
                                          direct=True)
    assert chosen.sandbox == 'read-only' and not chosen.git_write and not chosen.fs_write
    assert 'git_write' not in requirements.runtime_capabilities()
    assert chosen.test_exec, 'a granted capability the host offers is still available'


def test_a_publication_contract_can_run_the_tests_it_was_asked_for(tmp_path, toolchains):
    """STAGE_REQUIREMENTS['publication'] is git_write alone, so "run the tests, then push"
    selected a runtime that could push but not test."""
    from subjective_devagents_fastapi.collaboration import select_runtime

    identity = runtime_identity(tmp_path)
    agent = {'mode': 'write', 'role_file': 'agents/roles/git_agent.md'}
    chosen, requirements = select_runtime(agent, identity, 'Run the tests, then push the branch',
                                          stage='publication', capabilities=['git_write'], grants=GRANTS)
    assert chosen.git_write and chosen.test_exec
    assert 'test_exec' in requirements.runtime_capabilities()


def test_an_ungranted_capability_is_left_alone_rather_than_blocking_the_dispatch(tmp_path, toolchains):
    from subjective_devagents_fastapi.collaboration import select_runtime

    identity = runtime_identity(tmp_path)
    agent = {'mode': 'write', 'role_file': 'agents/roles/git_agent.md'}
    chosen, requirements = select_runtime(agent, identity, 'Run the tests, then push the branch',
                                          stage='publication', capabilities=['git_write'],
                                          grants=['fs_read', 'fs_write', 'git_read', 'git_write', 'shell_exec'])
    assert chosen.git_write and not chosen.test_exec
    assert 'test_exec' not in requirements.runtime_capabilities()


# --- limits that have to agree with each other ----------------------------------------
#
# Every incident below was two independently reasonable numbers that did not know about
# each other. Each assertion here is the cheapest possible guard against the next one.


def test_the_history_byte_budget_stays_under_the_handoff_threshold():
    """2026-11-22: fit_history admitted 307 KiB while handoff fired at 239 KiB, so a turn
    could hand off before making a single model call and its successor inherited the same
    oversized input - up to COORDINATION_MAX_CHAIN_SUCCESSORS times."""
    from subjective_devagents_fastapi.language_models.strategies import history_budget
    from subjective_devagents_fastapi.language_models.task_context import CHARS_PER_TOKEN, ContextBudget

    budget = ContextBudget()
    handoff_bytes = budget.max_tokens * budget.handoff_at * CHARS_PER_TOKEN
    assert history_budget() < handoff_bytes, 'a fitted prompt must not start the turn over budget'


def test_the_coordination_backoff_fits_inside_the_close_deadline():
    """A finish retrying 1+2+4+8 s outlasted the shutdown that was waiting for it."""
    from subjective_devagents_fastapi import channel_coordination as cc
    from subjective_devagents_fastapi.language_models.model import _close_timeout

    assert sum(cc.CALL_BACKOFF) + cc.CALL_TIMEOUT < 30.0, 'one coordination call must fit the unit stop timeout'
    assert _close_timeout() < 30.0, 'close() must return before systemd SIGKILLs the unit'


def test_every_stage_contract_can_at_least_read():
    """A dispatch that cannot read cannot do any stage's work, whatever else it was given."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'subjective_api_chat' / 'src'))
    chat_api = pytest.importorskip('subjective_chat_api.agent_capabilities',
                                   reason='Companion Chat API checkout is needed')
    for stage, requirement in chat_api.STAGE_REQUIREMENTS.items():
        capabilities = requirement['required_runtime_capabilities']
        assert 'fs_read' in capabilities or 'git_write' in capabilities, stage


def test_a_roleless_direct_llm_agent_sealed_for_write_gets_a_writable_runtime(tmp_path, toolchains):
    """Production 2026-11-24: Direct LLM agents with no role ran read-only and answered
    "Change not made due to read-only session". Chat now seals mode=write for them; the
    runtime must honor it even without a role file or installation grants."""
    from subjective_devagents_fastapi.collaboration import select_runtime

    identity = runtime_identity(tmp_path)
    chosen, _ = select_runtime({'mode': 'write'}, identity, 'Replace the UML menu', grants=None, direct=True)
    assert chosen.sandbox == 'workspace-write' and chosen.fs_write
    chosen, _ = select_runtime({'mode': 'write'}, identity, 'what does the menu do?', grants=None, direct=True)
    assert chosen.fs_write, 'a direct agent keeps write access on a question turn too'
