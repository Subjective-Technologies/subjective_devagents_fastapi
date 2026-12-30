"""One chat, the real Chat API journal and queue, the real DevAgents worker, fences and tools.

Only the model is scripted. `reply(messages, turn, call)` returns the model's text, or a
(tool, arguments) pair. A turn's 30-minute limit is shortened to `turn_seconds`, so a test
can run several "30-minute" executions in seconds.
"""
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

ENV = {
    'COORDINATION_RUNTIME_URL': 'https://fixture.invalid', 'COORDINATION_COMPANY_ID': 'company_test',
    'COLLABORATION_DEFAULT_SCHEDULER': 'ledger_v1', 'COLLABORATION_DISABLED_SCHEDULERS': '',
    'COLLABORATION_RETIRED_SCHEDULERS': '', 'SUBJECTIVE_DEVAGENTS_TASK_WORKTREES': '1', 'FIXTURE_KEY': 'fixture',
    'COLLABORATION_CAPABILITY_KEY': 'fixture-capability-key-at-least-32-characters',
    'SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN': 'fixture-workflow-token',
    'COLLABORATION_DIRECT_AGENT_GRANTS': json.dumps({'ai_coder':
        ['fs_read', 'fs_write', 'shell_exec', 'test_exec', 'git_read', 'git_write', 'network_access']}),
}
EXPORT = {'version': {'version': '20261114000000'},
          'files': [{'path': 'AGENTS.md', 'content': '## Security\nKeep credentials private.'}]}
IDLE = ('COMPLETED', 'FAILED', 'BLOCKED', 'CANCELLED')


class Chat:
    """One channel with its own pinned strategy."""

    def __init__(self, world, scheduler, reply, parameters=None):
        self.world, self.scheduler, self.reply = world, scheduler, reply
        self.turns, self.calls, self.sent = [], 0, 0
        repo, journal = world.repo, world.journal
        self.id = repo.create_conversation('group', 'owner')['id']
        repo.add_member(self.id, 'owner', role='owner')
        repo.add_member(self.id, 'ai_coder')
        journal.mutate(self.id, 'owner', {'op': 'enable', 'enabled': True}, manager=True, human=True)
        journal.mutate(self.id, 'owner', {'op': 'set_scheduler', 'scheduler_preference': scheduler,
                                          'scheduler_parameters': parameters or {}}, manager=True, human=True)

    @property
    def state(self):
        return self.world.journal.snapshot(self.id)

    @property
    def task(self):
        return self.state['task']

    @property
    def dispatches(self):
        return sorted(self.state['dispatches'].values(), key=lambda item: item['created_at'])

    def text(self, index=-1):
        row = self.world.db.query_one('SELECT result FROM coordination_jobs WHERE dispatch_id=?',
                                      (self.dispatches[index]['id'],))
        return json.loads(row['result'])['text'] if row and row['result'] else ''

    def say(self, message):
        """The person writes in the chat: planned by DevAgents, queued by the Chat API."""
        self.sent += 1
        journal = self.world.journal
        request = {'op': 'start_execution', 'submission_id': f'message-{self.sent}', 'assignment': message,
                   'addressed_agents': [], 'execution': {'prompt': message, 'agents': {'ai_coder': self.world.agent}}}
        chosen = scheduler_transport.plan(journal._load(self.id), request, authorization='Bearer fixture')
        return journal.mutate(self.id, 'owner', {**request, '_scheduler_plan': chosen}, human=True)

    def settle(self, limit=30.0, max_dispatches=50):
        """Run queued work until nothing is active, or the dispatch count passes the bound."""
        self.world.settle([self], limit, max_dispatches)
        return self


class World:
    def __init__(self, tmp_path, monkeypatch, turn_seconds=30.0, files=None):
        for key, value in ENV.items():
            monkeypatch.setenv(key, value)
        self.base = base = tmp_path / 'repo'
        base.mkdir()
        git(base, 'init', '-q', '-b', 'main')
        for name, content in (files or {'value.txt': 'before\n'}).items():
            (base / name).write_text(content)
        git(base, 'add', '-A')
        git(base, '-c', 'user.email=fixture@example.invalid', '-c', 'user.name=fixture', 'commit', '-qm', 'base')
        git(base, 'config', 'user.email', 'fixture@example.invalid')
        git(base, 'config', 'user.name', 'fixture')
        self.db = Database(str(tmp_path / 'chat.sqlite'))
        self.repo = ChatRepository(self.db)
        self.journal = journal = ChannelCoordination(self.db)
        self.chats = {}
        monkeypatch.setattr(agent_workflow, 'fetch_export_as_service', lambda *_a, **_k: EXPORT)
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
            if 'state' in result:
                session._state = result['state']
            return result

        monkeypatch.setattr(ChannelSession, 'call', callback)
        identity = Identity('fixture', 'claude', model='fixture-model', strategy='api_agent', workspace=str(base),
                            home=str(tmp_path), sandbox='workspace-write',
                            allowed_tools=('Read', 'Write', 'Edit', 'Bash', 'AskUser'),
                            api_base_url='https://fixture.invalid', api_key_env='FIXTURE_KEY')
        agent, world = ApiAgent(), self
        run = agent._run

        async def run_turn(request, emit, cancelled, progress=None):
            chat = world.chats[request.coordination.binding['channel_id']]
            chat.turns.append(0)
            world.running[request.identity.workspace] = chat
            return await run(request, emit, cancelled, progress)

        async def model_response(identity, token, messages, tools, timeout, cancelled):
            chat = world.running[identity.workspace]
            if not tools:   # the independent reviewer
                return {'content': 'APPROVE'}, 'stop', {}
            chat.calls += 1
            chat.turns[-1] += 1
            reply = chat.reply(messages, len(chat.turns), chat.turns[-1])
            if asyncio.iscoroutine(reply):
                reply = await reply
            if isinstance(reply, str):
                return {'content': reply}, 'stop', {}
            name, arguments = reply
            return {'tool_calls': [{'id': f'call-{chat.id[-6:]}-{chat.calls}', 'type': 'function',
                                    'function': {'name': name, 'arguments': json.dumps(arguments)}}]}, 'tool_calls', {}

        self.running = {}
        monkeypatch.setattr(agent, '_run', run_turn)
        monkeypatch.setattr(agent, '_call', model_response)
        self.model = LanguageModel(TurnStore(str(tmp_path / 'runtime.sqlite')), IdentityRegistry([identity]),
                                   {'api_agent:claude': agent})
        submit = self.model.submit
        self.turn_seconds = turn_seconds
        monkeypatch.setattr(self.model, 'submit', lambda *args, timeout=None, **kwargs:
                            submit(*args, timeout=world.turn_seconds, **kwargs))
        service = SimpleNamespace(backend=SimpleNamespace(model=self.model, identity=lambda *_a, **_k: identity),
                                  _default_workspace=lambda _provider: str(base), app_home=str(tmp_path / 'app'))

        class Hub:
            async def broadcast_room(self, *args):
                pass

        app = SimpleNamespace(state=SimpleNamespace(database=self.db, repo=self.repo, hub=Hub()))
        monkeypatch.setattr(collaboration, 'fetch_assignment', lambda hint: approved_job(
            app, hint['binding']['channel_id'], hint['binding']['dispatch_id'], ready=True))
        self.queue = ExecutionQueue(app, deliver=lambda payload, _unused: collaboration.execute(service, {'binding': {
            key: payload['binding'][key] for key in ('channel_id', 'dispatch_id')}}))
        self.agent = self._authorized('ai_coder')

    @staticmethod
    def _authorized(agent_id):
        directory = {'ok': True, 'user': {'user_id': agent_id, 'display_name': 'Claude'},
                     'profile': {'workflow_company_id': 'company_test', 'role_file': None,
                                 'default_provider_id': 'claude', 'default_model_id': 'fixture-model'}}

        class Reply:
            def __init__(self, body):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def read(self):
                return json.dumps(self.body).encode()

        return authorize_execution(
            {'agents': {agent_id: {}}, 'prompt': 'placeholder'}, 'Bearer fixture', compatibility_manager=False,
            opener=lambda request, **_k: Reply(EXPORT if request.full_url.endswith('/workflow/export') else directory),
        )['agents'][agent_id]

    def chat(self, scheduler, reply, **parameters):
        chat = Chat(self, scheduler, reply, parameters)
        self.chats[chat.id] = chat
        return chat

    def settle(self, chats, limit=30.0, max_dispatches=50):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            asyncio.run(self.queue.tick())
            states = [chat.dispatches for chat in chats]
            if all(items and all(item['status'] in IDLE for item in items) for items in states):
                return
            if any(len(items) > max_dispatches for items in states):
                return
            time.sleep(0.02)
        raise AssertionError('work still active: ' + str([[item['status'] for item in chat.dispatches] for chat in chats]))

    def close(self):
        self.model.close()
        self.db.close()


def workspace(chat):
    return Path(chat.task['workspace_identity']['path'])


def last(messages, role='user'):
    found = next((m for m in reversed(messages) if m['role'] == role), None)
    return str((found or {}).get('content') or '')
