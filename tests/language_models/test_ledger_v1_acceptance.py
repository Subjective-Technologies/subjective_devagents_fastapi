"""ledger_v1 end to end: Chat API journal and queue, DevAgents worker, fences, tools, scripted model."""
import asyncio
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'subjective_api_chat' / 'src'))
pytest.importorskip('subjective_chat_api', reason='Companion Chat API checkout is needed')

from subjective_chat_api import scheduler_transport
from subjective_chat_api.coordination import ChannelCoordination
from subjective_chat_api.db import Database
from subjective_chat_api.errors import ApiError
from subjective_chat_api.execution_queue import ExecutionQueue, authorize_execution
from subjective_chat_api.repository import ChatRepository
from subjective_chat_api.service_auth import approved_job
from subjective_devagents_fastapi import agent_workflow, collaboration
from subjective_devagents_fastapi.channel_coordination import ChannelSession
from subjective_devagents_fastapi.language_models import Identity, LanguageModel
from subjective_devagents_fastapi.language_models.contracts import ModelError
from subjective_devagents_fastapi.language_models.registry import IdentityRegistry
from subjective_devagents_fastapi.language_models.store import TurnStore
from subjective_devagents_fastapi.language_models.strategies import ApiAgent
from subjective_devagents_fastapi.schedulers.api import PlanRequest, plan
from test_collaboration_recovery import git

CHECK = 'grep -qx after value.txt'
PLAN = {'action': 'plan', 'goal': 'value.txt contains after', 'steps': ['write value.txt'], 'size': 'small',
        'criteria': [{'id': 'value', 'text': 'value.txt is exactly after', 'check': CHECK}]}


def last_tool(messages):
    return next(m for m in reversed(messages) if m['role'] == 'tool')['content']


def last_user(messages):
    return str(next(m for m in reversed(messages) if m['role'] == 'user')['content'])


# Each step: (expectation on the messages so far, then the model's reply).
SCRIPTS = {
    'fix': [
        (None, ('Write', {'file_path': 'value.txt', 'content': 'after\n'})),
        (lambda m: 'LEDGER_PLAN_REQUIRED' in last_tool(m), ('Ledger', PLAN)),
        (lambda m: 'Ledger recorded' in last_tool(m), ('Write', {'file_path': 'value.txt', 'content': 'oops\n'})),
        (lambda m: 'Wrote' in last_tool(m), 'Done: value set.'),
        (lambda m: '0 of 1 pass' in last_user(m), ('Write', {'file_path': 'value.txt', 'content': 'after\n'})),
        (lambda m: 'Wrote' in last_tool(m), 'Fixed: value is after.'),
    ],
    'stalled': [
        (None, ('Ledger', PLAN)),
        (None, ('Write', {'file_path': 'value.txt', 'content': 'oops\n'})),
        (None, 'Done.'),
        (lambda m: '0 of 1 pass' in last_user(m), 'Done.'),
        (lambda m: '0 of 1 pass' in last_user(m), 'Done.'),
        (lambda m: 'action=replan' in last_user(m),
         ('Ledger', {**PLAN, 'action': 'replan', 'reason': 'try again'})),
        (lambda m: 'Ledger recorded' in last_tool(m), 'Done.'),
        (None, 'Done.'),
        (None, 'Done.'),
        # The blocked step is relaunched with a fresh turn instead of stopping the task.
        (lambda m: 'previous attempt ended without finishing (LEDGER_STALLED)' in last_user(m), ('Ledger', PLAN)),
        (lambda m: 'Ledger recorded' in last_tool(m), ('Write', {'file_path': 'value.txt', 'content': 'after\n'})),
        (lambda m: 'Wrote' in last_tool(m), 'Fixed: value is after.'),
    ],
    'question': [
        (None, ('Read', {'file_path': 'value.txt'})),
        (lambda m: 'before' in last_tool(m), 'value.txt says before.'),
    ],
}


@pytest.mark.parametrize('scenario', sorted(SCRIPTS))
def test_ledger_v1_plans_builds_and_runtime_verifies(tmp_path, monkeypatch, scenario):
    env = {
        'COORDINATION_RUNTIME_URL': 'https://fixture.invalid',
        'COORDINATION_COMPANY_ID': 'company_test',
        'COLLABORATION_DEFAULT_SCHEDULER': 'legacy_multi_agent',
        'COLLABORATION_DISABLED_SCHEDULERS': '',
        'SUBJECTIVE_DEVAGENTS_TASK_WORKTREES': '1',
        'FIXTURE_KEY': 'fixture',
        'COLLABORATION_CAPABILITY_KEY': 'fixture-capability-key-at-least-32-characters',
        'SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN': 'fixture-workflow-token',
        'COLLABORATION_DIRECT_AGENT_GRANTS': json.dumps({'ai_coder':
            ['fs_read', 'fs_write', 'shell_exec', 'test_exec', 'git_read', 'git_write', 'network_access']}),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    base = tmp_path / 'repo'
    base.mkdir()
    git(base, 'init', '-q')
    (base / 'value.txt').write_text('before\n')
    git(base, 'add', 'value.txt')
    git(base, '-c', 'user.email=fixture@example.invalid', '-c', 'user.name=fixture', 'commit', '-qm', 'base')

    db = Database(str(tmp_path / 'chat.sqlite'))
    repo = ChatRepository(db)
    journal = ChannelCoordination(db)
    channel = repo.create_conversation('group', 'owner')['id']
    repo.add_member(channel, 'owner', role='owner')
    repo.add_member(channel, 'ai_coder')
    journal.mutate(channel, 'owner', {'op': 'enable', 'enabled': True}, manager=True, human=True)
    journal.mutate(channel, 'owner', {'op': 'set_scheduler', 'scheduler_preference': 'ledger_v1',
                                       'scheduler_parameters': {'publish': 'off'}},
                   manager=True, human=True)

    export = {'version': {'version': '20261114000000'}, 'files': [
        {'path': 'AGENTS.md', 'content': '## Security\nKeep credentials private.'},
    ]}
    monkeypatch.setattr(agent_workflow, 'fetch_export_as_service', lambda *_args, **_kwargs: export)
    monkeypatch.setattr(scheduler_transport, '_request', lambda _route, body, *, authorization, **_options:
                        json.loads(json.dumps(plan(PlanRequest(**body)))))

    def callback(session, operation, **data):
        try:
            payload = {**data, 'op': operation, '_runtime': True, 'dispatch_id': session.binding['dispatch_id'],
                       'instance_id': session.binding['instance_id']}
            if session.lease_id:
                payload.setdefault('lease_id', session.lease_id)
            result = journal.mutate(session.binding['channel_id'], session.actor, json.loads(json.dumps(payload)))
        except ApiError as error:
            raise ModelError(error.code, error.message) from None
        if 'state' in result:  # an activity ping is answered without the state
            session._state = result['state']
        return result

    monkeypatch.setattr(ChannelSession, 'call', callback)
    identity = Identity('fixture', 'claude', model='fixture-model', strategy='api_agent', workspace=str(base),
                        home=str(tmp_path), sandbox='workspace-write', allowed_tools=('Read', 'Write', 'Bash', 'AskUser'),
                        api_base_url='https://fixture.invalid', api_key_env='FIXTURE_KEY')
    agent = ApiAgent()
    script = list(SCRIPTS[scenario])
    calls = []

    async def model_response(identity, token, messages, tools, timeout, cancelled):
        assert 'Ledger' in tools and 'Task ledger (Plan, Build, Verify)' in messages[0]['content']
        assert 'Keep credentials private.' in messages[0]['content']
        expect, reply = script.pop(0)
        if expect:
            assert expect(messages), messages[-3:]
        calls.append(reply)
        if isinstance(reply, str):
            return {'content': reply}, 'stop', {}
        name, arguments = reply
        return {'tool_calls': [{'id': f'call-{len(calls)}', 'type': 'function',
                                'function': {'name': name, 'arguments': json.dumps(arguments)}}]}, 'tool_calls', {}

    monkeypatch.setattr(agent, '_call', model_response)
    store = TurnStore(str(tmp_path / 'runtime.sqlite'))
    model = LanguageModel(store, IdentityRegistry([identity]), {'api_agent:claude': agent})
    service = SimpleNamespace(backend=SimpleNamespace(model=model, identity=lambda *_args, **_kwargs: identity),
                              _default_workspace=lambda _provider: str(base), app_home=str(tmp_path / 'app'))

    class Hub:
        async def broadcast_room(self, *args):
            pass

    app = SimpleNamespace(state=SimpleNamespace(database=db, repo=repo, hub=Hub()))
    monkeypatch.setattr(collaboration, 'fetch_assignment', lambda hint:
                        approved_job(app, hint['binding']['channel_id'], hint['binding']['dispatch_id'], ready=True))
    queue = ExecutionQueue(app, deliver=lambda payload, _unused: collaboration.execute(service, {'binding': {
        key: payload['binding'][key] for key in ('channel_id', 'dispatch_id')}}))

    def authorized(agent_id):
        directory = {'ok': True, 'user': {'user_id': agent_id, 'display_name': 'Claude'},
                     'profile': {'workflow_company_id': 'company_test', 'role_file': None,
                                 'default_provider_id': 'claude', 'default_model_id': 'fixture-model'}}

        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def read(self):
                return json.dumps(self.body).encode()

        def opener(request, **_kwargs):
            reply = Reply()
            reply.body = export if request.full_url.endswith('/workflow/export') else directory
            return reply
        return authorize_execution({'agents': {agent_id: {}}, 'prompt': 'placeholder'},
                                   'Bearer fixture', opener=opener, compatibility_manager=False)['agents'][agent_id]

    try:
        assignment = ('Claude, please set value.txt to exactly after plus a newline.'
                      if scenario != 'question' else 'Claude, what does value.txt say?')
        request = {'op': 'start_execution', 'submission_id': 'fixture-message', 'assignment': assignment,
                   'addressed_agents': [], 'execution': {'prompt': assignment, 'agents': {'ai_coder': authorized('ai_coder')}}}
        chosen = scheduler_transport.plan(journal._load(channel), request, authorization='Bearer fixture')
        assert chosen['pin'] == {'id': 'ledger_v1', 'version': '1.0.0'}
        assert chosen['agents']['ai_coder']['mode'] == 'write'
        journal.mutate(channel, 'owner', {**request, '_scheduler_plan': chosen}, human=True)
        asyncio.run(queue.tick())
        attempts = 2 if scenario == 'stalled' else 1
        for step in range(400):
            state = journal.snapshot(channel)
            if len(state['dispatches']) >= attempts and all(
                    item['status'] in {'COMPLETED', 'FAILED', 'BLOCKED'} for item in state['dispatches'].values()):
                break
            if step % 8 == 7:
                asyncio.run(queue.tick())  # starts a relaunched attempt
            time.sleep(0.025)
        asyncio.run(queue.tick())
        items = sorted(state['dispatches'].values(), key=lambda entry: entry.get('created') or '')
        if scenario == 'stalled':
            first = items[0]
            assert first['status'] == 'BLOCKED', first
            stalled = json.loads(db.query_one('SELECT result FROM coordination_jobs WHERE dispatch_id=?',
                                              (first['id'],))['result'])['text']
            assert 'BLOCKED: no progress after re-planning.' in stalled and '[FAIL] value' in stalled
            assert 'Re-planned: try again' in stalled
        item = items[-1]
        assert not script, f'unused script steps: {script}'
        assert item['scheduler'] == {'id': 'ledger_v1', 'version': '1.0.0'}
        job = db.query_one('SELECT result FROM coordination_jobs WHERE dispatch_id=?', (item['id'],))
        text = json.loads(job['result'])['text']
        workspace = Path(state['task']['workspace_identity']['path'])
        if scenario == 'fix':
            assert item['status'] == 'COMPLETED', item
            assert state['task']['scheduler_outcome'] == 'completed'
            assert (workspace / 'value.txt').read_text() == 'after\n'
            assert f'[pass] value: value.txt is exactly after (`{CHECK}`)' in text
        elif scenario == 'stalled':
            assert len(items) == 2 and item['status'] == 'COMPLETED', [entry['status'] for entry in items]
            assert state['task']['scheduler_outcome'] == 'completed'
            assert (workspace / 'value.txt').read_text() == 'after\n'
        else:
            assert item['status'] == 'COMPLETED', item
            assert 'value.txt says before.' in text and 'Ledger (Plan' not in text
        assert (base / 'value.txt').read_text() == 'before\n'
    finally:
        model.close()
        db.close()
