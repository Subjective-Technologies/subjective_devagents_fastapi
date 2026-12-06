import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from subjective_devagents_fastapi import vault_context
from subjective_devagents_fastapi.language_models.contracts import ModelError


TOKEN = 'fixture-company-vault-runtime-token'
VALUE = 'github_pat_fixture_only'


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setenv('COORDINATION_COMPANY_ID', 'company-test')
    monkeypatch.setenv('SUBJECTIVE_KEY_VAULT_RUNTIME_TOKEN', TOKEN)
    monkeypatch.setattr(vault_context, 'workflow_api', lambda: 'https://dashboard.test/api/worktwins')
    monkeypatch.setattr(vault_context.pwd, 'getpwnam', lambda _: SimpleNamespace(pw_uid=123456))
    return SimpleNamespace(
        delegation={'owner_id': 'dispatch-owner'}, start_acknowledged=True,
        closed=False, blocked=False, terminal=None, runtime_profile={'network_access': True},
        identity=SimpleNamespace(os_user='agent-shell'), call=Mock(),
    )


def _mock_http(monkeypatch, handler):
    original = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs))


def test_vault_uses_live_dispatch_owner_and_runtime_only_github_value(monkeypatch, session):
    def handler(request):
        if request.url.host == 'dashboard.test':
            assert request.url.path == '/api/worktwins/companies/company-test/key-vault-runtime'
            assert request.headers['x-key-vault-runtime-token'] == TOKEN
            assert 'Authorization' not in request.headers
            body = json.loads(request.content)
            assert body['owner'] == 'dispatch-owner'
            if 'name' in body:
                assert body['name'] == 'GITHUB_TOKEN'
                return httpx.Response(200, json={'value': VALUE})
            return httpx.Response(200, json={'names': ['GITHUB_TOKEN'], 'value': VALUE})
        assert str(request.url) == 'https://api.github.com/repos/Example/Repo'
        assert request.headers['authorization'] == 'Bearer ' + VALUE
        assert 'X-Key-Vault-Runtime-Token' not in request.headers
        return httpx.Response(200, json={'ignored': VALUE})

    _mock_http(monkeypatch, handler)
    names = vault_context.run_tool('ListCompanyCredentials', {}, session)
    result = vault_context.run_tool('CheckGitHubRepositoryAccess', {
        'credential': 'GITHUB_TOKEN', 'repository': 'Example/Repo',
    }, session)
    assert json.loads(names) == {'names': ['GITHUB_TOKEN']}
    assert json.loads(result) == {'repository': 'Example/Repo', 'read_access': True}
    assert session.call.call_count == 2
    session.call.assert_called_with('touch')


def test_vault_refuses_unapproved_runtime_and_invalid_target(monkeypatch, session):
    called = Mock(side_effect=AssertionError('must not contact vault'))
    _mock_http(monkeypatch, called)
    session.start_acknowledged = False
    with pytest.raises(ModelError, match='active company assignment'):
        vault_context.run_tool('ListCompanyCredentials', {}, session)
    session.start_acknowledged = True
    with pytest.raises(ModelError, match='owner/repository'):
        vault_context.run_tool('CheckGitHubRepositoryAccess', {
            'credential': 'GITHUB_TOKEN', 'repository': 'malicious.test/path/Repo',
        }, session)
    assert not called.called
    assert not session.call.called


def test_vault_refuses_a_shell_running_under_the_service_account(monkeypatch, session):
    monkeypatch.setattr(vault_context.pwd, 'getpwnam', lambda _: SimpleNamespace(pw_uid=vault_context.os.geteuid()))
    assert not vault_context.available(session)


def test_vault_denial_does_not_surface_upstream_details(monkeypatch, session):
    _mock_http(monkeypatch, lambda _: httpx.Response(403, json={'detail': VALUE}))
    with pytest.raises(ModelError, match='owner or admin') as error:
        vault_context.read_value(session, 'GITHUB_TOKEN')
    assert VALUE not in str(error.value)
