"""The company Key Vault on the company's own server: storage, API, agent tools, push."""
import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from subjective_devagents_fastapi import company_key_vault as vault
from subjective_devagents_fastapi import vault_context
from subjective_devagents_fastapi.language_models import ApiAgent, ModelRequest
from subjective_devagents_fastapi.language_models.contracts import ModelError
from test_api_agent import ScriptedProxy, completion, tool_call
from test_publication_scope import OwnershipJournal, repo, run, session_for  # noqa: F401 (fixture)

COMPANY = 'company-test'
KEY = 'ab' * 32
TOKEN = 'github_pat_fixture_only_0123456789'


@pytest.fixture(autouse=True)
def file_locks_on(monkeypatch):
    """These tests cover the Coordination write leases: the chat has Options -> File locks on."""
    from subjective_devagents_fastapi.channel_coordination import ChannelSession
    monkeypatch.setattr(ChannelSession, 'locks_enabled', lambda self: True)


@pytest.fixture(autouse=True)
def local_vault(monkeypatch, tmp_path):
    monkeypatch.setenv('COORDINATION_COMPANY_ID', COMPANY)
    monkeypatch.setenv('SUBJECTIVE_KEY_VAULT_DB', str(tmp_path / 'vault' / 'key_vault.sqlite3'))
    monkeypatch.setattr(vault, '_KEY', bytes.fromhex(KEY))
    monkeypatch.setattr(vault, '_ACCESS_CACHE', {})
    owners = {'owner-user'}
    monkeypatch.setattr(vault, 'may_use_vault', lambda user: user in owners)
    return owners


def _create(name='GITHUB_TOKEN', value=TOKEN, **extra):
    return vault.create_secret('owner-user', vault.SecretCreate(company_id=COMPANY, name=name, value=value, **extra))


def test_values_are_encrypted_at_rest_and_versioned(tmp_path):
    secret = _create()
    assert secret['current_version'] == 1 and 'value' not in secret
    raw = (tmp_path / 'vault' / 'key_vault.sqlite3').read_bytes()
    assert TOKEN.encode() not in raw
    assert oct(os.stat(tmp_path / 'vault' / 'key_vault.sqlite3').st_mode & 0o777) == '0o600'
    vault.update_secret('owner-user', secret['secret_id'], vault.SecretUpdate(value=TOKEN + 'v2'))
    assert vault.read_value(secret['secret_id'])['value'] == TOKEN + 'v2'
    assert vault.read_value(secret['secret_id'], 1)['value'] == TOKEN
    assert [v['version'] for v in vault.get_secret(secret['secret_id'])['versions']] == [2, 1]
    # A ciphertext moved to another secret or version does not decrypt.
    with sqlite3.connect(tmp_path / 'vault' / 'key_vault.sqlite3') as db:
        db.execute('UPDATE key_vault_secret_version SET encrypted_value = '
                   '(SELECT encrypted_value FROM key_vault_secret_version WHERE version = 1) WHERE version = 2')
    with pytest.raises(vault.VaultError, match='could not be read'):
        vault.read_value(secret['secret_id'])


def test_soft_delete_recover_purge_and_live_name_rules():
    secret = _create()
    with pytest.raises(vault.VaultError) as duplicate:
        _create()
    assert duplicate.value.error == 'duplicate_secret_name'
    with pytest.raises(vault.VaultError) as not_deleted:
        vault.purge_secret(secret['secret_id'])
    assert not_deleted.value.error == 'secret_not_deleted'
    vault.set_deleted('owner-user', secret['secret_id'], True)
    assert vault.runtime_names() == []
    replacement = _create()
    with pytest.raises(vault.VaultError) as clash:
        vault.set_deleted('owner-user', secret['secret_id'], False)
    assert clash.value.error == 'duplicate_secret_name'
    vault.purge_secret(secret['secret_id'])
    assert [s['secret_id'] for s in vault.list_secrets(include_deleted=True)] == [replacement['secret_id']]


def test_runtime_sees_only_enabled_live_credentials():
    _create('GITHUB_TOKEN')
    _create('LATER', 'x', not_before='2999-01-01T00:00:00Z')
    _create('OLD', 'x', expires_at='2000-01-01T00:00:00Z')
    _create('OFF', 'x', enabled=False)
    assert vault.runtime_names() == ['GITHUB_TOKEN']
    assert vault.runtime_value('GITHUB_TOKEN') == TOKEN
    assert vault.runtime_value('OFF') is None


def _api(user):
    app = FastAPI()

    @app.middleware('http')
    async def signed_in(request: Request, call_next):
        request.state.devagents_claims = {'sub': user} if user else {}
        return await call_next(request)

    app.include_router(vault.router)
    return TestClient(app)


def test_api_matches_the_dashboard_page_for_an_owner():
    client = _api('owner-user')
    opened = client.post('/api/company-key-vault', json={'company_id': COMPANY}).json()
    assert opened['company_id'] == COMPANY and opened['secret_count'] == 0
    created = client.post('/api/company-key-vault/secrets', json={
        'company_id': COMPANY, 'name': 'GITHUB_TOKEN', 'value': TOKEN, 'tags': {'team': 'web'}}).json()
    assert created['tags'] == {'team': 'web'} and 'value' not in created
    listed = client.get('/api/company-key-vault/secrets', params={'company_id': COMPANY}).json()
    assert [s['name'] for s in listed['secrets']] == ['GITHUB_TOKEN']
    path = f"/api/company-key-vault/secrets/{created['secret_id']}"
    shown = client.get(path + '/value')
    assert shown.json()['value'] == TOKEN and shown.headers['cache-control'] == 'no-store'
    assert client.patch(path, json={'enabled': False}).json()['enabled'] is False
    assert client.delete(path).json() == {'ok': True}
    assert client.post(path + '/recover').json()['deleted_at'] is None
    assert client.patch(path, json={}).status_code == 422
    assert client.delete(path + '/purge').status_code == 404


def test_api_refuses_non_owners_other_companies_and_an_unconfigured_server(monkeypatch):
    member = _api('plain-member')
    response = member.get('/api/company-key-vault/secrets', params={'company_id': COMPANY})
    assert response.status_code == 403 and response.json()['detail']['error'] == 'not_company_member'
    assert _api('').post('/api/company-key-vault', json={'company_id': COMPANY}).status_code == 401
    other = _api('owner-user').get('/api/company-key-vault/secrets', params={'company_id': 'company-other'})
    assert other.status_code == 404
    monkeypatch.setattr(vault, '_KEY', b'')
    unset = _api('owner-user').post('/api/company-key-vault', json={'company_id': COMPANY})
    assert unset.status_code == 503 and unset.json()['detail']['error'] == 'encryption_unavailable'


def test_access_is_asked_of_worktwins_with_the_service_token_and_cached(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setenv('COORDINATION_COMPANY_ID', COMPANY)
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN', 'service-token-fixture')
    monkeypatch.setattr(vault, '_ACCESS_CACHE', {})
    monkeypatch.setattr(vault, 'workflow_api', lambda: 'https://dashboard.test/api/worktwins')
    seen = []

    def handler(request):
        seen.append(request)
        assert request.url.path == f'/api/worktwins/companies/{COMPANY}/key-vault-access'
        assert request.headers['x-workflow-service-token'] == 'service-token-fixture'
        return httpx.Response(200, json={'allowed': json.loads(request.content)['user'] == 'owner-user'})

    original = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs))
    assert vault.may_use_vault('owner-user') and vault.may_use_vault('owner-user')
    assert not vault.may_use_vault('plain-member')
    assert len(seen) == 2


@pytest.fixture
def dispatch():
    return SimpleNamespace(
        binding={'channel_id': 'c', 'dispatch_id': 'd'},
        delegation={'owner_id': 'owner-user'}, start_acknowledged=True, editor_request=None,
        closed=False, blocked=False, terminal=None, runtime_profile={'network_access': True},
        call=Mock(),
    )


def test_agent_tools_use_the_local_vault_for_the_dispatch_owner(monkeypatch, dispatch):
    _create()

    def github(request):
        assert str(request.url) == 'https://api.github.com/repos/Example/Repo'
        assert request.headers['authorization'] == 'Bearer ' + TOKEN
        return httpx.Response(200, json={})

    original = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: original(transport=httpx.MockTransport(github), **kwargs))
    assert json.loads(vault_context.run_tool('ListCompanyCredentials', {}, dispatch)) == {'names': ['GITHUB_TOKEN']}
    checked = vault_context.run_tool('CheckGitHubRepositoryAccess',
                                     {'credential': 'GITHUB_TOKEN', 'repository': 'Example/Repo'}, dispatch)
    assert json.loads(checked) == {'repository': 'Example/Repo', 'read_access': True}
    dispatch.call.assert_called_with('touch')
    # Any agent of the company may use it, whoever started the task (user decision 2026-12-11).
    dispatch.delegation = {'owner_id': 'plain-member'}
    assert json.loads(vault_context.run_tool('ListCompanyCredentials', {}, dispatch)) == {'names': ['GITHUB_TOKEN']}
    dispatch.terminal = 'completed'
    with pytest.raises(ModelError, match='active company assignment'):
        vault_context.run_tool('ListCompanyCredentials', {}, dispatch)
    dispatch.terminal = None
    dispatch.start_acknowledged = False
    with pytest.raises(ModelError, match='active company assignment'):
        vault_context.read_value(dispatch, 'GITHUB_TOKEN')


def test_push_environment_sends_the_token_to_github_only(dispatch, tmp_path):
    _create()
    env = vault_context.push_environment(dispatch, 'GITHUB_TOKEN')
    work = tmp_path / 'w'
    run(tmp_path, 'git', 'init', '-q', str(work))
    run(work, 'git', 'remote', 'add', 'origin', 'git@github.com:Example/Repo.git')
    clean = {k: v for k, v in os.environ.items() if not k.startswith('GIT_CONFIG')}
    probe = lambda *args: subprocess.run(['git', *args], cwd=work, env={**clean, **env}, capture_output=True,
                                         text=True).stdout.strip()
    assert probe('remote', 'get-url', '--push', 'origin') == 'https://github.com/Example/Repo.git'
    assert probe('config', '--get-urlmatch', 'http.extraheader', 'https://github.com/Example/Repo.git').startswith(
        'Authorization: Basic ')
    assert probe('config', '--get-urlmatch', 'http.extraheader', 'https://evil.example/Repo.git') == ''
    assert vault_context.push_command({'credential': 'GITHUB_TOKEN', 'repository': 'site'}, '/w') == \
        'git -C /w/site push origin HEAD:refs/heads/main'
    with pytest.raises(ModelError, match='branch'):
        vault_context.push_command({'credential': 'GITHUB_TOKEN', 'repository': 'site', 'branch': '-f'}, '/w')
    _create('NOT_GITHUB', 'plain-password')
    with pytest.raises(ModelError, match='GitHub access token'):
        vault_context.push_environment(dispatch, 'NOT_GITHUB')
    dispatch.runtime_profile = {'network_access': False}
    with pytest.raises(ModelError, match='cannot connect'):
        vault_context.push_environment(dispatch, 'GITHUB_TOKEN')


def test_clone_environment_uses_github_token_for_any_live_assignment(dispatch):
    assert vault_context.clone_environment(dispatch) is None          # vault has no GITHUB_TOKEN
    _create('GITHUB_TOKEN_DASHBOARD')
    assert vault_context.clone_environment(dispatch) is None          # only that exact name is used
    _create()
    env = vault_context.clone_environment(dispatch)
    assert env['GIT_CONFIG_KEY_2'] == 'http.https://github.com/.extraHeader'
    assert env == vault_context.push_environment(dispatch, 'GITHUB_TOKEN')
    dispatch.delegation = {'owner_id': 'plain-member'}
    assert vault_context.clone_environment(dispatch) == env           # any member's task
    dispatch.editor_request = ('doc', 'rev')
    assert vault_context.clone_environment(dispatch) is None          # an editor request has no shell
    dispatch.editor_request = None
    dispatch.binding = None
    assert vault_context.clone_environment(dispatch) is None          # no assignment at all


def test_agent_push_runs_through_the_push_guards_with_the_vault_config(repo, monkeypatch):  # noqa: F811
    """The tool is the literal push, checked like any push; only its Git config is added."""
    _create()
    bare = run(repo, 'git', 'remote', 'get-url', 'origin')
    run(repo, 'git', 'remote', 'set-url', 'origin', 'git@github.com:Example/Repo.git')   # unreachable by itself
    real = vault_context.push_environment

    def to_local_remote(coordination, credential):
        env = real(coordination, credential)          # the vault read, owner check included
        return {**env, 'GIT_CONFIG_KEY_0': f'url.{bare}.insteadOf', 'GIT_CONFIG_VALUE_0': 'git@github.com:Example/Repo.git'}

    monkeypatch.setattr(vault_context, 'push_environment', to_local_remote)
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    session.delegation = {'owner_id': 'owner-user'}
    session.lease_id = None
    command = 'git commit -qam "Deliver this task"'
    (repo / 'a.txt').write_text('a\nchange\n')
    session.check_publication(command)
    run(repo, 'git', 'commit', '-qam', 'Deliver this task')
    session.after_bash(command)
    sha = run(repo, 'git', 'rev-parse', 'HEAD')
    monkeypatch.setenv('K', 'test-key')
    with ScriptedProxy([
        completion(tool_calls=[tool_call('push', 'PushWithCompanyCredential', credential='GITHUB_TOKEN',
                                         repository=str(repo))]),
        completion(content='Pushed.'),
    ]) as proxy:
        request = ModelRequest('turn', replace(session.identity, api_base_url=proxy.url), 'Push the commit.',
                               timeout=10, coordination=session)
        ApiAgent().run(request, lambda *_: None, lambda: False)
    assert run(repo, 'git', 'ls-remote', bare, 'refs/heads/main').split()[0] == sha
    assert session.publication_results == [('origin/main', sha)]
    assert any(call['op'] == 'acquire' and call.get('automatic') for call in journal.calls)


def test_agent_push_fetches_with_the_credential_and_asks_for_a_rebase_when_main_moved(repo, monkeypatch, tmp_path):  # noqa: F811
    """TAGGY-3573: the remote's main had commits this server never fetched (no SSH key), so the
    push guard refused with 'Fetch the remote before pushing'. The tool now fetches with the token."""
    _create()
    bare = run(repo, 'git', 'remote', 'get-url', 'origin')
    other = tmp_path / 'other'
    run(tmp_path, 'git', 'clone', '-q', bare, str(other))
    run(other, 'git', 'config', 'user.email', 'o@example.com')
    run(other, 'git', 'config', 'user.name', 'o')
    (other / 'b.txt').write_text('someone else\n')
    run(other, 'git', 'add', 'b.txt')
    run(other, 'git', 'commit', '-qm', 'Someone else')
    run(other, 'git', 'push', '-q', 'origin', 'HEAD:main')
    moved = run(other, 'git', 'rev-parse', 'HEAD')
    run(repo, 'git', 'remote', 'set-url', 'origin', 'git@github.com:Example/Repo.git')
    real = vault_context.push_environment

    def to_local_remote(coordination, credential):
        env = real(coordination, credential)
        return {**env, 'GIT_CONFIG_KEY_0': f'url.{bare}.insteadOf', 'GIT_CONFIG_VALUE_0': 'git@github.com:Example/Repo.git'}

    monkeypatch.setattr(vault_context, 'push_environment', to_local_remote)
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    session.delegation = {'owner_id': 'owner-user'}
    session.lease_id = None
    command = 'git commit -qam "Deliver this task"'
    (repo / 'a.txt').write_text('a\nchange\n')
    session.check_publication(command)
    run(repo, 'git', 'commit', '-qam', 'Deliver this task')
    session.after_bash(command)
    monkeypatch.setenv('K', 'test-key')

    push = tool_call('push', 'PushWithCompanyCredential', credential='GITHUB_TOKEN', repository=str(repo))

    def turn(*calls_then_answer):
        *calls, answer = calls_then_answer
        with ScriptedProxy([completion(tool_calls=[call]) for call in calls] + [completion(content=answer)]) as proxy:
            request = ModelRequest('turn', replace(session.identity, api_base_url=proxy.url), 'Push the commit.',
                                   timeout=10, coordination=session)
            return ApiAgent().run(request, lambda *_: None, lambda: False), proxy

    outcome, _ = turn(push, 'Needs a rebase.')
    assert outcome.error_code == 'PUSH_NOT_FAST_FORWARD' and 'git rebase origin/main' in outcome.text
    assert run(repo, 'git', 'rev-parse', 'origin/main') == moved          # fetched with the token
    assert run(repo, 'git', 'ls-remote', bare, 'refs/heads/main').split()[0] == moved
    assert 'extraheader' not in run(repo, 'git', 'config', '--list').lower()
    # The agent rebases as told. A direct-execution session attributes the rebased commit to
    # the task (_attribute_direct_commits, covered elsewhere); this legacy session is told so.
    session.publication_problem = None
    run(repo, 'git', 'rebase', '-q', 'origin/main')
    journal.owners[(str(repo), run(repo, 'git', 'rev-parse', 'HEAD'))] = journal.state['task_revision']
    outcome, _ = turn(push, 'Pushed.')
    sha = run(repo, 'git', 'rev-parse', 'HEAD')
    assert run(repo, 'git', 'rev-parse', 'HEAD~1') == moved, outcome
    assert run(repo, 'git', 'ls-remote', bare, 'refs/heads/main').split()[0] == sha, outcome
    assert ('origin/main', sha) in session.publication_results


@pytest.mark.skipif(sys.platform != 'linux' or os.geteuid() == 0, reason='tests same-UID Linux agent shells')
def test_vault_key_is_unavailable_to_a_same_uid_shell():
    result = subprocess.run(
        [sys.executable, '-c', """
import os, subprocess, sys
from subjective_devagents_fastapi import company_key_vault
company_key_vault.seal_key()
assert company_key_vault._KEY
probe = subprocess.run([sys.executable, '-c', '''
import os, sys
assert 'SUBJECTIVE_KEY_VAULT_KEY' not in os.environ
try:
    with open('/proc/' + sys.argv[1] + '/environ', 'rb'):
        pass
except PermissionError:
    sys.exit(0)
sys.exit(1)
''', str(os.getpid())])
sys.exit(probe.returncode)
"""],
        env={**os.environ, 'SUBJECTIVE_KEY_VAULT_KEY': KEY},
        check=False, timeout=10,
    )
    assert result.returncode == 0


# --- any credential, for any agent of the company on this server ------------------------

API_KEY = 'sk-fixture-only-deepseek-0123456789'


def test_a_command_gets_exactly_the_credentials_it_names(dispatch):
    _create()
    _create('DEEPSEEK_API_KEY', API_KEY)
    _create('LOG_LEVEL', 'info')
    _create('PATH', '/evil')
    assert vault_context.command_environment(dispatch, 'ls -la') == {}
    assert vault_context.command_environment(dispatch, 'curl -H "Authorization: Bearer $DEEPSEEK_API_KEY" x') == {
        'DEEPSEEK_API_KEY': API_KEY}
    both = vault_context.command_environment(dispatch, 'echo ${LOG_LEVEL} && TOKEN=$GITHUB_TOKEN gh repo list')
    assert both == {'LOG_LEVEL': 'info', 'GITHUB_TOKEN': TOKEN}
    assert vault_context.command_environment(dispatch, 'echo $PATH $UNKNOWN_NAME') == {}
    with pytest.raises(ModelError, match='not over SSH'):
        vault_context.command_environment(dispatch, 'echo $DEEPSEEK_API_KEY', remote=True)
    dispatch.delegation = {'owner_id': 'plain-member'}
    assert vault_context.command_environment(dispatch, 'echo $DEEPSEEK_API_KEY') == {'DEEPSEEK_API_KEY': API_KEY}
    dispatch.closed = True
    with pytest.raises(ModelError, match='active company assignment'):
        vault_context.command_environment(dispatch, 'echo $DEEPSEEK_API_KEY')


def test_handed_out_values_are_masked_but_settings_are_not(dispatch):
    vault_context.remember(dispatch, {'DEEPSEEK_API_KEY': API_KEY, 'LOG_LEVEL': 'info',
                                      'NEXT_PUBLIC_BASE_URL': 'https://example.com/app'})
    text = f'key={API_KEY} level=info base=https://example.com/app'
    assert vault_context.mask(text, dispatch) == 'key=[vault:DEEPSEEK_API_KEY] level=info base=https://example.com/app'
    assert vault_context.mask({'diff': ['+' + API_KEY], 'n': 1}, dispatch) == {'diff': ['+[vault:DEEPSEEK_API_KEY]'], 'n': 1}
    assert vault_context.mask(text, SimpleNamespace()) == text


def test_asking_the_person_for_a_token_points_at_the_vault_once(dispatch):
    assert vault_context.credential_question_hint(dispatch, 'Which browser should I target?') is None
    hint = vault_context.credential_question_hint(dispatch, 'Please give me the Cloudflare API token')
    assert hint.startswith('Error: CREDENTIAL_IN_VAULT')
    assert vault_context.credential_question_hint(dispatch, 'I still need the API key') is None


def test_an_agent_uses_a_credential_in_bash_without_ever_seeing_it(repo, monkeypatch):  # noqa: F811
    _create('DEEPSEEK_API_KEY', API_KEY)
    session = session_for(repo, OwnershipJournal())
    session.delegation = {'owner_id': 'owner-user'}
    monkeypatch.setenv('K', 'test-key')
    events = []
    command = 'printf %s "$DEEPSEEK_API_KEY" | wc -c; echo "key is $DEEPSEEK_API_KEY"'
    with ScriptedProxy([
        completion(tool_calls=[tool_call('use', 'Bash', command=command)]),
        completion(content='Done.'),
    ]) as proxy:
        request = ModelRequest('turn', replace(session.identity, api_base_url=proxy.url), 'Call the API.',
                               timeout=10, coordination=session)
        ApiAgent().run(request, lambda kind, data: events.append((kind, data)), lambda: False)
    sent = json.dumps(proxy.requests[-1][2])
    tool_output = next(m['content'] for m in proxy.requests[-1][2]['messages'] if m.get('role') == 'tool')
    assert str(len(API_KEY)) in tool_output and 'key is [vault:DEEPSEEK_API_KEY]' in tool_output
    assert API_KEY not in sent and API_KEY not in json.dumps(events)
    assert any(kind == 'activity' and 'Company Key Vault: DEEPSEEK_API_KEY' in data.get('text', '')
               for kind, data in events)
