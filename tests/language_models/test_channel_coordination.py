"""The actual API tool loop must fence writes, not merely mention leases in prompts."""
from dataclasses import replace
import json
import time
import pytest
from pathlib import Path
from subjective_devagents_fastapi.channel_coordination import ChannelSession
from subjective_devagents_fastapi.language_models import ApiAgent, Identity, ModelRequest
from subjective_devagents_fastapi.language_models.contracts import ModelError
from test_api_agent import ScriptedProxy, completion, tool_call


@pytest.fixture(autouse=True)
def file_locks_on(monkeypatch):
    """These tests cover the Coordination write leases: the chat has Options -> File locks on."""
    from subjective_devagents_fastapi.channel_coordination import ChannelSession
    monkeypatch.setattr(ChannelSession, 'locks_enabled', lambda self: True)


class Journal:
    def __init__(self):
        self.calls=[];self.revoked=False
        self.state={'enabled':True,'workflow_id':'workflow','workflow_version':'published','task_family':'TASK','task_revision':'1','revision':1,
                    **{key:{} for key in ('facts','leases','decisions','capabilities','reviews','gates','worktrees','discoveries')}}
    def __call__(self, body):
        self.calls.append(body)
        if body['op']=='check' and (self.revoked or body.get('lease_id')!='held'):
            raise ModelError('LEASE_RECOVERY_REQUIRED','Lease revoked')
        if body['op']=='heartbeat' and self.revoked:
            raise ModelError('LEASE_RECOVERY_REQUIRED','Lease revoked')
        if body['op']=='acquire': return {'lease':{'id':'held'},'state':self.state}
        if body['op']=='decision':
            item={'id':body['id'],'question':body['question'],'status':'PENDING'}
            created=item['id'] not in self.state['decisions'];self.state['decisions'][item['id']]=item
            return {'decision':item,'created':created,'state':self.state}
        return {'state':self.state}


@pytest.fixture
def bound(tmp_path):
    root=tmp_path/'workspace';root.mkdir()
    identity=Identity('runtime','codex',model='test',strategy='api_agent',workspace=str(root),home=str(tmp_path),sandbox='workspace-write',api_base_url='http://unused',api_key_env='TEST_KEY')
    journal=Journal()
    session=ChannelSession({'channel_id':'channel','dispatch_id':'dispatch','instance_id':'ai_coder:run','workflow_id':'workflow'},'ai_coder','Bearer test-only',client=journal)
    session.start(identity,'published','coder_agent')
    return session,journal,identity


def test_real_file_write_requires_lease_and_forwards_canonical_context(bound,monkeypatch):
    session,journal,identity=bound;monkeypatch.setenv('TEST_KEY','fixture')
    target=identity.workspace+'/note.txt'
    with ScriptedProxy([
        completion(tool_calls=[tool_call('1','Write',file_path=target,content='forbidden')]),
        completion(tool_calls=[tool_call('2','Coordination',operation='acquire',data={'repository':identity.workspace,'paths':['note.txt']})]),
        completion(tool_calls=[tool_call('3','Write',file_path=target,content='allowed')]),
        completion(content='done'),
    ]) as proxy:
        request=ModelRequest('turn',replace(identity,api_base_url=proxy.url),'work',timeout=5,coordination=session)
        result=ApiAgent().run(request,lambda *_:None,lambda:False)
    assert result.status=='completed'
    assert open(target).read()=='allowed'
    tool_msgs=[m for _method,_url,body in proxy.requests for m in body['messages'] if m['role']=='tool']
    assert tool_msgs and not any('WRITE_LEASE_REQUIRED' in str(m.get('content')) for m in tool_msgs)
    assert any(c['op']=='acquire' and c.get('automatic') for c in journal.calls)
    assert any('agent_instance_id' in str(m['content']) and 'ai_coder:run' in str(m['content']) for m in proxy.requests[0][2]['messages'])
    assert any(c['op']=='capability' and c['status']=='proven' and c['capability']=='fs_write' for c in journal.calls)
    assert 'Bearer test-only' not in repr(session)


def test_guard_bash_is_global_and_paths_canonicalized(bound):
    session,journal,identity=bound
    session.tool('acquire',{'repository':identity.workspace,'paths':['.']})
    session.guard('Bash',{'command':'rm note'})
    assert journal.calls[-1]['path']==identity.workspace
    session.guard('Write',{'file_path':'sub/../file'})
    assert journal.calls[-1]['path']==identity.workspace+'/file'
    with pytest.raises(ModelError):session.tool('acquire',{'repository':'/unrelated','paths':['.']})


def test_shell_effect_prefixes_package_scripts_and_env(bound):
    from pathlib import Path
    from subjective_devagents_fastapi.channel_coordination import shell_effect
    session, journal, identity = bound
    before = len(journal.calls)
    read_only = (
        'cd sub && pwd',
        'cd sub && npm ls',
        'cd "my dir" && node --version',
        'node --version',
        'npm ls',
        'npx vitest run',
        'npx --yes vitest run',
        'env',
        'printenv',
        'printenv PATH',
        'FOO=bar ls',
        'FOO=1 env',
        'cd sub && npx vitest run',
    )
    for command in read_only:
        assert shell_effect(command) == 'READ_ONLY', command
        session.guard('Bash', {'command': command})
    assert len(journal.calls) == before
    write = (
        'npm run build',
        'cd sub && npm run build',
        'npm --prefix sub run build',
        'env rm -rf x',
        'env -u PATH rm -rf x',
        'env FOO=1 rm -rf x',
        'FOO=bar rm -rf x',
        'FOO=bar env rm x',
        'sudo env rm x',
    )
    for command in write:
        assert shell_effect(command) == 'WRITE', command
        with pytest.raises(ModelError, match='write lease') as error:
            session.guard('Bash', {'command': command})
        assert error.value.code == 'WRITE_LEASE_REQUIRED'
    root = str(Path(identity.workspace).resolve())
    sub = Path(root) / 'pkg'
    sub.mkdir()
    session.tool('acquire', {'repository': identity.workspace, 'paths': ['pkg']})
    covered = [str(sub)]

    def scoped(body):
        result = journal(body)
        if body['op'] == 'check':
            target = body['path']
            if not any(scope == target or target.startswith(scope.rstrip('/') + '/') for scope in covered):
                raise ModelError('LEASE_SCOPE_MISMATCH', 'Tool target is outside lease')
        return result

    session._client = scoped
    for command, expected in (
        ('cd pkg && npm run build', sub),
        ('npm --prefix pkg run build', sub),
        ('npm --prefix=pkg run build', sub),
        ('--prefix pkg npm run build', sub),
        ('cd pkg && cd nested && rm out', sub / 'nested'),
    ):
        session.guard('Bash', {'command': command})
        assert journal.calls[-1]['path'] == str(expected), command
    with pytest.raises(ModelError, match='outside lease'):
        session.guard('Bash', {'command': 'npm run build'})
    with pytest.raises(ModelError, match='literal path'):
        session.guard('Bash', {'command': 'cd $HOME && rm secret'})
    with pytest.raises(ModelError, match='literal path'):
        session.guard('Bash', {'command': 'cd pkg | rm secret'})
    covered[:] = [root]
    session.guard('Bash', {'command': 'npm run build'})
    assert journal.calls[-1]['path'] == root


def test_read_only_shell_does_not_require_a_write_lease(bound):
    from subjective_devagents_fastapi.channel_coordination import shell_effect
    session, journal, _identity = bound
    before = len(journal.calls)
    for command in ('pwd', 'ls', 'git status', 'cat README', 'npm test'):
        assert shell_effect(command) == 'READ_ONLY'
        session.guard('Bash', {'command': command})
    assert len(journal.calls) == before
    for command in ('rm file', 'git checkout main', "sed -i 's/a/b/' file"):
        assert shell_effect(command) == 'WRITE'
        with pytest.raises(ModelError, match='write lease') as error:
            session.guard('Bash', {'command': command})
        assert error.value.code == 'WRITE_LEASE_REQUIRED'


def test_quoted_separators_stay_one_command_and_redirects_write():
    from subjective_devagents_fastapi.channel_coordination import shell_effect
    assert shell_effect("sed -n '640,670p;1555,1610p;1820,1860p' src/ui/app.js") == 'READ_ONLY'
    assert shell_effect("grep -n 'a\\|b' x.js") == 'READ_ONLY'
    assert shell_effect("cat a.js | grep 'x|y'") == 'READ_ONLY'
    assert shell_effect('echo hi > out.txt') == 'WRITE'
    assert shell_effect('find / -name x 2>/dev/null') == 'READ_ONLY'
    assert shell_effect("sed -i 's/a/b/' file") == 'WRITE'


def test_auto_acquire_covers_the_first_write_and_reuses_the_lease(bound):
    session, journal, identity = bound
    session.auto_acquire = True
    session.guard('Write', {'file_path': 'note.txt'})
    acquires = [c for c in journal.calls if c['op'] == 'acquire']
    assert len(acquires) == 1 and acquires[0].get('automatic') is True
    assert journal.calls[-1]['op'] == 'check'
    assert journal.calls[-1]['path'] == identity.workspace + '/note.txt'
    session.guard('Edit', {'file_path': 'note.txt'})
    assert len([c for c in journal.calls if c['op'] == 'acquire']) == 1


def test_auto_acquire_reports_a_conflict_and_does_not_widen_a_narrow_lease(bound):
    session, journal, identity = bound
    session.auto_acquire = True

    def conflict(body):
        if body['op'] == 'acquire':
            return {'code': 'LEASE_CONFLICT', 'lease': {'id': 'other', 'agent_id': 'ai_other'}}
        return journal(body)

    session._client = conflict
    with pytest.raises(ModelError) as error:
        session.guard('Write', {'file_path': 'note.txt'})
    assert error.value.code == 'LEASE_CONFLICT'
    assert not (Path(identity.workspace) / 'note.txt').exists()
    # A lease we already hold that misses the target stays a scope mismatch.
    session._client = journal
    session.auto_acquire = True
    session.tool('acquire', {'repository': identity.workspace, 'paths': ['pkg']})
    sub = Path(identity.workspace) / 'pkg'
    sub.mkdir()
    covered = [str(sub.resolve())]

    def scoped(body):
        result = journal(body)
        if body['op'] == 'check':
            target = body['path']
            if not any(scope == target or target.startswith(scope.rstrip('/') + '/') for scope in covered):
                raise ModelError('LEASE_SCOPE_MISMATCH', 'Tool target is outside lease')
        return result

    session._client = scoped
    with pytest.raises(ModelError, match='outside lease') as mismatch:
        session.guard('Bash', {'command': 'npm run build'})
    assert mismatch.value.code == 'LEASE_SCOPE_MISMATCH'
    assert not any(c.get('automatic') for c in journal.calls)


def test_status_chatter_is_not_a_decision(bound):
    from subjective_devagents_fastapi.channel_coordination import concrete_user_decision
    session, journal, _identity = bound
    for phrase in ('what is the status of this?', 'retry', 'continue', 'you there?'):
        assert session.ask({'question': phrase}) == phrase
        assert concrete_user_decision('NEEDS INPUT: ' + phrase) is False
    assert journal.state['decisions'] == {}
    assert concrete_user_decision('NEEDS INPUT: decision_id=cloudflare_scoped_token_creation May an agent create a scoped token?') is True


def test_revocation_or_network_loss_stops_execution(bound):
    session,journal,identity=bound;session.tool('acquire',{'repository':identity.workspace,'paths':['.']})
    journal.revoked=True;session.last_check=0
    assert session.revoked()
    with pytest.raises(ModelError):session.guard('Write',{'file_path':'file'})


def test_agent_cannot_change_actor_or_self_approve_security(bound):
    session,journal,_=bound
    with pytest.raises(ModelError):session.tool('resolve_decision',{'actor_id':'owner','answer':'APPROVE'})
    with pytest.raises(ModelError):session.tool('capability',{'status':'proven','target':'account','capability':'cloud_write','source':'I said so'})
    session.tool('fact',{'actor_id':'owner','instance_id':'other','id':'main','kind':'local_sha','value':'a'*40,'repository':'repo','source':'git'})
    assert journal.calls[-1]['actor_id']=='ai_coder' and journal.calls[-1]['instance_id']=='ai_coder:run'


def test_ask_user_stable_id_and_explicit_security_identity(bound):
    session,journal,_=bound
    with pytest.raises(ModelError):session.ask({'question':'Use global credential?','category':'SECURITY_AUTHORIZATION'})
    first=session.ask({'decision_id':'grant','category':'SECURITY_AUTHORIZATION','scope':'disposable','question':'May I use global credential?'})
    second=session.ask({'decision_id':'grant','category':'SECURITY_AUTHORIZATION','scope':'disposable','question':'May I use global credential?'})
    assert first==second=='[COORDINATION] Pending decision: grant'
    assert len(journal.state['decisions'])==1
    session.finish('completed');assert journal.calls[-1]['status']=='blocked'


def test_workflow_binding_mismatch_refuses_turn(bound):
    session,journal,identity=bound
    journal.state['workflow_id']='other'
    with pytest.raises(ModelError,match='identity changed'):session.start(identity,'published')


def test_published_snapshot_identity_is_synchronized_and_diagnostic_retained(tmp_path):
    from subjective_devagents_fastapi.agent_workflow import materialize
    export={'version':{'version':'20261109120000'},'files':[{'path':'WORKFLOW_VERSION','content':'old-version'},{'path':'AGENTS.md','content':'contract'}]}
    folder=materialize(export,'company',tmp_path)
    assert (folder/'WORKFLOW_VERSION').read_text().strip()=='20261109120000'
    manifest=json.loads((folder/'runtime_identity.json').read_text())
    assert manifest['legacy_file_version']=='old-version' and manifest['source']=='published_workflow_database'
    assert materialize(export,'company',tmp_path)==folder


def test_conflicting_model_workflow_header_is_corrected_with_diagnostic(bound):
    session,journal,_=bound
    reply=session.canonical_reply('[WF:UNKNOWN][agent:coder_agent]\nDone.')
    assert reply=='[WF:published][agent:coder_agent]\nDone.'
    assert any(c['op']=='gate' and c['kind']=='WORKFLOW_VERSION_DIAGNOSTIC' and c['metadata']['observed'].startswith('[WF:UNKNOWN]') for c in journal.calls)


def test_shared_state_survives_long_history_compaction(bound, monkeypatch):
    from subjective_devagents_fastapi.language_models.contracts import Message
    session,_,identity=bound;monkeypatch.setenv('TEST_KEY','fixture')
    history=tuple(Message(role, 'old history '*20000) for role in ['user','assistant']*3)
    with ScriptedProxy([completion(content='Done.')]) as proxy:
        request=ModelRequest('turn',replace(identity,api_base_url=proxy.url),'latest assignment',history=history,timeout=5,coordination=session)
        assert ApiAgent().run(request,lambda *_:None,lambda:False).status=='completed'
    messages=proxy.requests[0][2]['messages']
    assert 'CHANNEL RUNTIME CONTEXT' in messages[0]['content']
    assert 'ai_coder:run' in messages[0]['content']
    assert 'latest assignment' in messages[-1]['content']
    assert len(messages)<len(history)+2


def test_revocation_stops_actual_shell_before_later_write(bound,monkeypatch):
    import threading
    from pathlib import Path
    session,journal,identity=bound;monkeypatch.setenv('TEST_KEY','fixture')
    session.tool('acquire',{'repository':'/','paths':['.']})
    later=Path(identity.workspace)/'must-not-be-written'
    timer=threading.Timer(.3,lambda:setattr(journal,'revoked',True))
    with ScriptedProxy([completion(tool_calls=[tool_call('1','Bash',command=f'sleep 5; touch {later}')])]) as proxy:
        request=ModelRequest('turn',replace(identity,api_base_url=proxy.url),'work',timeout=6,coordination=session)
        timer.start()
        try:result=ApiAgent().run(request,lambda *_:None,lambda:False)
        finally:timer.cancel()
    assert result.status=='failed' and result.error_code=='coordination_lease_lost:LEASE_RECOVERY_REQUIRED'
    assert not later.exists()


def test_releasing_own_lease_does_not_stop_the_turn(bound):
    session,journal,identity=bound;session.tool('acquire',{'repository':identity.workspace,'paths':['.']})
    session.tool('release',{})
    journal.revoked=True;session.last_check=0
    assert session.lease_id is None
    assert not session.revoked()
    with pytest.raises(ModelError):session.guard('Write',{'file_path':'file'})


def test_brief_journal_outage_is_not_a_revocation(bound, monkeypatch):
    session,journal,identity=bound;session.tool('acquire',{'repository':identity.workspace,'paths':['.']})
    def unavailable(body):
        raise ModelError('coordination_unavailable','down')
    session._client=unavailable;session.last_check=0
    assert not session.revoked()
    from subjective_devagents_fastapi.channel_coordination import UNREACHABLE_GRACE
    # A Chat API redeploy takes ~2 minutes; the grace must outlast it.
    assert UNREACHABLE_GRACE >= 180
    clock=time.monotonic()+UNREACHABLE_GRACE-1
    monkeypatch.setattr(time,'monotonic',lambda:clock)
    session.last_check=0
    assert not session.revoked()
    clock=time.monotonic()+UNREACHABLE_GRACE+1
    session.last_check=0
    assert session.revoked() and session.revocation=='coordination_unavailable'


def test_lease_lost_turn_reports_failure_not_operator_stop(bound, monkeypatch):
    session,journal,identity=bound;session.tool('acquire',{'repository':identity.workspace,'paths':['.']})
    async def lost(self, request, emit, cancelled, progress=None):
        session.revocation='LEASE_RECOVERY_REQUIRED'
        from subjective_devagents_fastapi.language_models import ModelResult
        return ModelResult('cancelled', error_code='cancelled_during_request')
    monkeypatch.setattr(ApiAgent,'_run',lost)
    request=ModelRequest('turn',identity,'go',(),None,5,(),session)
    result=ApiAgent().run(request,lambda *a:None,lambda:False)
    assert result.status=='failed' and result.error_code=='coordination_lease_lost:LEASE_RECOVERY_REQUIRED'
    assert ApiAgent().run(request,lambda *a:None,lambda:True).status=='cancelled'


def test_read_only_verifier_can_execute_test_shell_but_cannot_write(bound, monkeypatch):
    session, journal, identity = bound
    session.identity = replace(identity, sandbox='read-only')
    monkeypatch.setenv('TEST_KEY', 'fixture')
    with ScriptedProxy([
        completion(tool_calls=[tool_call('1', 'Bash', command='pwd')]),
        completion(content='PASS: observed workspace'),
    ]) as proxy:
        result = ApiAgent().run(ModelRequest('verify', replace(session.identity, api_base_url=proxy.url),
            'verify', timeout=5, coordination=session), lambda *_: None, lambda: False)
    assert result.status == 'completed'
    session.guard('Bash', {'command': 'npx vitest run'})
    for command in ('rm file', 'npm run build', 'echo overwrite > file', 'ls $(touch file)'):
        with pytest.raises(ModelError):
            session.guard('Bash', {'command': command})


def test_read_only_pytest_stage_runs_real_test(bound, monkeypatch):
    import sys
    from pathlib import Path
    session, journal, identity = bound
    session.identity = replace(identity, sandbox='read-only')
    monkeypatch.setenv('TEST_KEY', 'fixture')
    probe = Path(identity.workspace) / 'test_probe.py'
    probe.write_text('def test_probe():\n    assert 2 + 2 == 4\n')
    with ScriptedProxy([
        completion(tool_calls=[tool_call('pytest', 'Bash', command=f'{sys.executable} -m pytest -q {probe}')]),
        completion(content='PASS: pytest executed'),
    ]) as proxy:
        result = ApiAgent().run(ModelRequest('verify-pytest', replace(session.identity, api_base_url=proxy.url),
            'verify', timeout=10, coordination=session), lambda *_: None, lambda: False)
    assert result.status == 'completed'
    outputs = [message['content'] for message in proxy.requests[1][2]['messages'] if message['role'] == 'tool']
    assert any('1 passed' in output for output in outputs)


def test_activity_keeps_running_through_brief_issuer_outage_but_not_revocation(bound, monkeypatch):
    session, journal, identity = bound
    now = [100.0]
    monkeypatch.setattr('subjective_devagents_fastapi.channel_coordination.time.monotonic', lambda: now[0])
    session._last_touch = 0
    def unavailable(*_args, **_kwargs): raise ModelError('coordination_unavailable', 'temporary issuer outage')
    monkeypatch.setattr(session, 'call', unavailable)
    session.activity('Read')
    assert session._unreachable_since == 100
    from subjective_devagents_fastapi.channel_coordination import UNREACHABLE_GRACE
    now[0] += UNREACHABLE_GRACE + 1
    with pytest.raises(ModelError, match='temporary issuer outage'): session.activity('Read')
    def revoked(*_args, **_kwargs): raise ModelError('invalid_service_identity', 'revoked')
    monkeypatch.setattr(session, 'call', revoked)
    with pytest.raises(ModelError, match='revoked'): session.activity('Read')


def test_activity_outage_never_permits_unverified_write(bound, monkeypatch):
    session, journal, identity = bound
    session.tool('acquire', {'repository': identity.workspace, 'paths': ['.']})
    def unavailable(*_args, **_kwargs): raise ModelError('coordination_unavailable', 'temporary issuer outage')
    monkeypatch.setattr(session, 'call', unavailable)
    session.activity('Write')
    with pytest.raises(ModelError, match='temporary issuer outage'):
        session.guard('Write', {'file_path': 'blocked.txt'})


def test_transient_capability_report_is_retried_without_inventing_proof(bound, monkeypatch):
    session, journal, identity = bound
    original = session.call
    def unavailable(*_args, **_kwargs): raise ModelError('coordination_unavailable', 'temporary issuer outage')
    monkeypatch.setattr(session, 'call', unavailable)
    session.observed('Read', True)
    assert ('fs_read', True) not in session.tool_capabilities
    monkeypatch.setattr(session, 'call', original)
    session.observed('Read', True)
    assert ('fs_read', True) in session.tool_capabilities
    assert journal.calls[-1]['op'] == 'capability'


def test_activity_forwards_sanitized_command_and_phase(bound):
    session, journal, _ = bound
    session.activity('Bash', phase='tool', detail='npm test -- --run', call_id='call-1')
    assert journal.calls[-1]['tool_detail'] == 'npm test -- --run'
    assert journal.calls[-1]['progress_phase'] == 'tool'
    session.activity('Bash', phase='tool', detail='cat /subjective/.env', call_id='call-2')
    assert journal.calls[-1]['tool_detail'] == '[details hidden: sensitive data]'
    session.activity(phase='model')
    assert journal.calls[-1]['progress_phase'] == 'model'
    assert 'tool_detail' not in journal.calls[-1]


def test_usage_receipts_retry_and_survive_in_durable_completion_payload(bound):
    session,journal,_=bound
    from subjective_devagents_fastapi.language_models.contracts import ModelError
    original=session._client
    unavailable=[True]
    def flaky(body):
        if unavailable[0]: raise ModelError('coordination_unavailable','fixture outage')
        return original(body)
    session._client=flaky
    usage={'id':'request1','model':'test-model','status':'completed','input_tokens':10,'output_tokens':5,'total_tokens':15}
    session.activity(usage=usage)
    assert session._usage_pending and session.completion_payload('completed')['data']['usage_receipts']==[usage]
    unavailable[0]=False
    session.last_check=0
    session.revoked()
    assert journal.calls[-1]['model_usage']==usage and not session._usage_pending


def test_inference_only_timeout_releases_executor_but_uncertain_tool_timeout_does_not(bound):
    session,_,_=bound
    assert session.completion_payload('timed_out','model_request_timed_out')['data']['executor_stopped'] is True
    assert session.completion_payload('timed_out','timed_out')['data']['executor_stopped'] is False


def test_company_clone_is_leasable_beside_the_workspace(bound, tmp_path, monkeypatch):
    """/<company>/<company> is where the workflow writes the company's model and code."""
    session, journal, identity = bound
    fs = tmp_path / 'fs'
    clone = fs / 'cardnexia' / 'cardnexia'
    (clone / 'architecture').mkdir(parents=True)
    (fs / 'othercorp' / 'othercorp').mkdir(parents=True)
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_ARCHITECTURE_ROOT', str(fs))
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_COMPANY_NAME', 'CardNexia')
    session.tool('acquire', {'repository': str(clone), 'paths': ['architecture/cardnexia.xmi']})
    assert journal.calls[-1]['repository'] == str(clone.resolve())
    session.guard('Write', {'file_path': str(clone / 'architecture' / 'cardnexia.xmi')})
    assert journal.calls[-1]['path'] == str((clone / 'architecture' / 'cardnexia.xmi').resolve())
    # Another company's clone, or the folder above the clone, stays out of reach.
    for outside in (fs / 'othercorp' / 'othercorp', fs / 'cardnexia', tmp_path / 'unrelated'):
        with pytest.raises(ModelError) as error:
            session.tool('acquire', {'repository': str(outside), 'paths': ['.']})
        assert error.value.code == 'lease_outside_workspace'
    with pytest.raises(ModelError) as error:
        session.tool('acquire', {'repository': str(clone), 'paths': ['../../othercorp']})
    assert error.value.code == 'lease_outside_repository'


def test_without_a_company_only_the_workspace_is_leasable(bound, tmp_path, monkeypatch):
    from subjective_devagents_fastapi import auth
    session, journal, identity = bound
    monkeypatch.delenv('SUBJECTIVE_DEVAGENTS_COMPANY_NAME', raising=False)
    monkeypatch.setattr(auth, 'COMPANY_NAME_FILE', tmp_path / 'no-company-file')
    from subjective_devagents_fastapi.channel_coordination import lease_roots
    assert lease_roots(identity) == [Path(identity.workspace).resolve()]


def test_agent_prompt_names_the_company_folder(tmp_path, monkeypatch):
    from subjective_devagents_fastapi.language_models.strategies import agent_system_prompt
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_ARCHITECTURE_ROOT', str(tmp_path / 'fs'))
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_COMPANY_NAME', 'CardNexia')
    identity = Identity('runtime', 'codex', workspace=str(tmp_path), sandbox='workspace-write')
    # A clone that does not exist on this server is never named (agents went looking for it).
    assert 'Company folder' not in agent_system_prompt(identity)
    (tmp_path / 'fs' / 'cardnexia' / 'cardnexia').mkdir(parents=True)
    assert f"Company folder: {tmp_path / 'fs' / 'cardnexia' / 'cardnexia'}" in agent_system_prompt(identity)
    assert 'Company folder' not in agent_system_prompt(Identity('runtime', 'codex', workspace=str(tmp_path)))


def test_revocation_is_polled_less_often_while_the_model_thinks(bound, monkeypatch):
    # TAGGY-3575: a 2 s poll during model waits was 360 of one turn's 644 journal calls.
    session, journal, identity = bound
    calls = []
    real = session.call
    monkeypatch.setattr(session, 'call', lambda op, **data: calls.append(op) or real(op, **data))
    clock = [1000.0]
    monkeypatch.setattr('subjective_devagents_fastapi.channel_coordination.time.monotonic', lambda: clock[0])
    session.last_check = clock[0]
    session._phase = 'model'
    clock[0] += 5
    assert not session.revoked() and calls == []
    clock[0] += 6
    assert not session.revoked() and len(calls) == 1
    session._phase = 'tool'
    clock[0] += 2.5
    assert not session.revoked() and len(calls) == 2


def test_background_pings_never_make_the_agent_wait(bound, monkeypatch):
    # 2026-12-12: each ping was a ~2 s round trip on the agent's thread, half of every turn.
    # TAGGY-3602: distinct tool/model call_ids must all reach the journal (queued + flushed),
    # while the agent still never waits on those round trips.
    import threading
    monkeypatch.setattr('subjective_devagents_fastapi.channel_coordination.ACTIVITY_MIN_GAP', 0.0)
    session, journal, _ = bound
    original = session.call
    release, sent = threading.Event(), []
    def slow(op, **data):
        if op == 'touch':
            release.wait(5)
            sent.append(data)
            return {}
        return original(op, **data)
    monkeypatch.setattr(session, 'call', slow)
    session.start_activity_sender()
    began = time.monotonic()
    for index in range(20):
        session.activity('Bash', phase='tool', detail=f'step {index}', call_id=f'c{index}')
    assert time.monotonic() - began < 0.5
    release.set()
    # stop flushes the queue; agent never waited for the 20 round trips.
    session.stop_activity_sender()
    tool_ids = [call.get('tool_call_id') for call in sent if call.get('tool_call_id')]
    assert tool_ids[-1] == 'c19'
    assert tool_ids == [f'c{index}' for index in range(20)]


def test_background_pings_preserve_distinct_activities_and_coalesce_same_call(bound, monkeypatch):
    """TAGGY-3602: distinct tools/models are kept; updates to the same call_id coalesce."""
    import threading
    monkeypatch.setattr('subjective_devagents_fastapi.channel_coordination.ACTIVITY_MIN_GAP', 0.0)
    session, journal, _ = bound
    original = session.call
    release, sent = threading.Event(), []
    def slow(op, **data):
        if op == 'touch':
            release.wait(5)
            sent.append(data)
            return {}
        return original(op, **data)
    monkeypatch.setattr(session, 'call', slow)
    session.start_activity_sender()
    session.activity('Bash', phase='tool', detail='first', call_id='same')
    session.activity('Bash', phase='tool', detail='updated', call_id='same')
    session.activity('Read', phase='tool', detail='other', call_id='other')
    session.activity(usage={
        'id': 'm1', 'model': 'grok', 'status': 'completed',
        'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2,
    })
    session.activity(usage={
        'id': 'm1', 'model': 'grok', 'status': 'completed',
        'input_tokens': 3, 'output_tokens': 4, 'total_tokens': 7,
    })
    release.set()
    session.stop_activity_sender()
    tool_ids = [call.get('tool_call_id') for call in sent if call.get('tool_call_id')]
    assert tool_ids == ['same', 'other']
    same = next(call for call in sent if call.get('tool_call_id') == 'same')
    assert str(same.get('tool_detail') or '').startswith('updated')
    usages = [call.get('model_usage') for call in sent if call.get('model_usage')]
    assert len(usages) == 1 and usages[0]['total_tokens'] == 7


def test_a_revocation_seen_in_the_background_stops_the_turn(bound, monkeypatch):
    session, journal, _ = bound
    def revoked(*_args, **_kwargs): raise ModelError('invalid_service_identity', 'revoked')
    monkeypatch.setattr(session, 'call', revoked)
    session.start_activity_sender()
    session.activity('Read')
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and session._sender_error is None:
        time.sleep(0.01)
    with pytest.raises(ModelError, match='revoked'):
        session.activity('Read')
    session.stop_activity_sender()


def test_background_pings_carry_usage_and_stop_before_finish(bound):
    session, journal, _ = bound
    session.start_activity_sender()
    usage = {'id': 'r1', 'model': 'm', 'status': 'completed', 'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2}
    session.activity(usage=usage)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and session._usage_pending:
        time.sleep(0.01)
    session.stop_activity_sender()
    assert not session._usage_pending
    assert any(call.get('model_usage') == usage for call in journal.calls if call['op'] == 'touch')
    calls = len(journal.calls)
    session.activity('Read')          # after the sender stopped: synchronous again
    assert journal.calls[calls:] and journal.calls[-1]['op'] == 'touch'


def test_the_lease_heartbeat_runs_in_the_background_and_revocation_reaches_the_agent(bound, monkeypatch):
    session, journal, identity = bound
    session.tool('acquire', {'repository': identity.workspace, 'paths': ['.']})
    original = session.call
    heartbeats = []
    def call(op, **data):
        if op == 'heartbeat':
            heartbeats.append(data)
            if len(heartbeats) >= 2:
                raise ModelError('LEASE_REVOKED', 'lease taken away')
            return {}
        return original(op, **data)
    monkeypatch.setattr(session, 'call', call)
    monkeypatch.setattr(session, '_poll_interval', lambda: 0.05)
    session.last_check = 0
    session.start_activity_sender()
    began = time.monotonic()
    assert session.revoked() is False and time.monotonic() - began < 0.05   # never waits on the journal
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not session.revoked():
        time.sleep(0.01)
    session.stop_activity_sender()
    assert session.revoked() is True and session.revocation == 'LEASE_REVOKED' and len(heartbeats) >= 2


def test_write_waits_for_the_journal_only_within_the_grace(bound, monkeypatch):
    import subjective_devagents_fastapi.channel_coordination as cc
    session, journal, identity = bound
    monkeypatch.setattr(cc, 'OUTAGE_RETRY', 0.01)
    # A Chat API restart can keep the journal away for more than 4 minutes (2026-12-12).
    assert cc.UNREACHABLE_GRACE >= 600
    session._unreachable_since = None
    assert session.wait_out_outage(lambda: False)
    assert not session.wait_out_outage(lambda: True)
    session._unreachable_since = time.monotonic() - cc.UNREACHABLE_GRACE - 1
    assert not session.wait_out_outage(lambda: False)


def test_a_heartbeat_racing_the_agents_own_release_is_not_a_lost_lease(bound, monkeypatch):
    """2026-12-13: the Coder committed and released its lease; the heartbeat already on its way
    came back LEASE_RECOVERY_REQUIRED and the finished turn failed as coordination_lease_lost."""
    session, journal, identity = bound
    session.tool('acquire', {'repository': identity.workspace, 'paths': ['.']})
    lease = session.lease_id
    original = session.call

    def call(op, **data):
        if op == 'heartbeat':
            session.tool('release', {'lease_id': lease})   # lands first
            raise ModelError('LEASE_RECOVERY_REQUIRED', 'Lease expired/revoked; reconcile before continuing')
        return original(op, **data)
    monkeypatch.setattr(session, 'call', call)
    session.last_check = 0
    assert session._poll_revocation() is False
    assert session.revocation is None and session.lease_id is None


def test_a_dead_lease_the_agent_did_not_release_still_stops_the_turn(bound, monkeypatch):
    session, journal, identity = bound
    session.tool('acquire', {'repository': identity.workspace, 'paths': ['.']})

    def call(op, **data):
        raise ModelError('LEASE_RECOVERY_REQUIRED', 'Lease expired/revoked; reconcile before continuing')
    monkeypatch.setattr(session, 'call', call)
    session.last_check = 0
    assert session._poll_revocation() is True and session.revocation == 'LEASE_RECOVERY_REQUIRED'
