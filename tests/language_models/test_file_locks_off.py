"""Options -> File locks off (the default): agents write without a Coordination write lease."""
from dataclasses import replace

import pytest

from subjective_devagents_fastapi.channel_coordination import ChannelSession
from subjective_devagents_fastapi.language_models import ApiAgent, Identity, ModelRequest
from subjective_devagents_fastapi.language_models.contracts import ModelError
from test_api_agent import ScriptedProxy, completion, tool_call


class Journal:
    """A journal whose chat never turned File locks on (no write_locks in its state)."""

    def __init__(self, write_locks=None):
        self.calls = []
        self.state = {'enabled': True, 'workflow_id': 'workflow', 'workflow_version': 'published', 'task_family': 'TASK',
                      'task_revision': '1', 'revision': 1,
                      **{key: {} for key in ('facts', 'leases', 'decisions', 'capabilities', 'reviews', 'gates',
                                             'worktrees', 'discoveries')}}
        if write_locks is not None:
            self.state['write_locks'] = write_locks

    def __call__(self, body):
        self.calls.append(body)
        if body['op'] in {'check', 'heartbeat'}:
            raise ModelError('LEASE_RECOVERY_REQUIRED', 'Lease expired/revoked; reconcile before continuing')
        if body['op'] == 'acquire':
            return {'lease': {'id': 'held'}, 'state': self.state}
        return {'state': self.state}


def session_with(tmp_path, journal):
    root = tmp_path / 'workspace'
    root.mkdir()
    identity = Identity('runtime', 'codex', model='test', strategy='api_agent', workspace=str(root), home=str(tmp_path),
                        sandbox='workspace-write', api_base_url='http://unused', api_key_env='TEST_KEY')
    session = ChannelSession({'channel_id': 'channel', 'dispatch_id': 'dispatch', 'instance_id': 'ai_coder:run',
                              'workflow_id': 'workflow'}, 'ai_coder', 'Bearer test-only', client=journal)
    session.start(identity, 'published', 'coder_agent')
    return session, identity


def test_a_chat_without_file_locks_writes_with_no_lease(tmp_path, monkeypatch):
    journal = Journal()
    session, identity = session_with(tmp_path, journal)
    assert not session.locks_enabled()
    monkeypatch.setenv('TEST_KEY', 'fixture')
    target = identity.workspace + '/note.txt'
    with ScriptedProxy([
        completion(tool_calls=[tool_call('1', 'Write', file_path=target, content='written')]),
        completion(tool_calls=[tool_call('2', 'Bash', command='echo more >> note.txt')]),
        completion(content='done'),
    ]) as proxy:
        request = ModelRequest('turn', replace(identity, api_base_url=proxy.url), 'work', timeout=5,
                               coordination=session)
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == 'completed'
    assert open(target).read() == 'writtenmore\n'
    assert not any(call['op'] in {'acquire', 'check', 'heartbeat'} for call in journal.calls)


def test_a_dead_lease_does_not_stop_a_turn_when_file_locks_are_off(tmp_path):
    journal = Journal()
    session, _identity = session_with(tmp_path, journal)
    session.lease_id = 'voluntary'       # the agent took one through the Coordination tool
    session.last_check = 0
    assert session._poll_revocation() is False and session.revocation is None and session.lease_id is None


def test_a_chat_with_file_locks_on_still_needs_a_lease(tmp_path):
    session, identity = session_with(tmp_path, Journal(write_locks=True))
    assert session.locks_enabled()
    with pytest.raises(ModelError) as refused:
        session.guard('Write', {'file_path': identity.workspace + '/note.txt'})
    assert refused.value.code == 'WRITE_LEASE_REQUIRED'


def test_cd_to_a_variable_set_to_a_literal_path_in_the_same_command(tmp_path):
    """2026-12-13: `W=/path && cd "$W"` was refused as a non-literal working directory."""
    from subjective_devagents_fastapi.channel_coordination import bash_workdir
    target = tmp_path / 'repo'
    target.mkdir()
    assert bash_workdir(f'W={target} && cd "$W" && git status', tmp_path) == str(target)
    assert bash_workdir(f'export W={target}; cd ${{W}}/. && ls', tmp_path) == str(target)
    for command in ('cd $HOME && ls', 'W=$(pwd) && cd $W && ls', f'W={target} cd $W'):
        with pytest.raises(ModelError):
            bash_workdir(command, tmp_path)


def test_a_retried_start_carries_the_same_attempt_id(tmp_path, monkeypatch):
    """2026-12-13: a start whose reply timed out was retried and refused as DISPATCH_SUPPRESSED."""
    from subjective_devagents_fastapi import channel_coordination
    monkeypatch.setattr(channel_coordination, 'CALL_BACKOFF', (0,))

    class LostReply(Journal):
        def __call__(self, body):
            self.calls.append(body)
            if body['op'] == 'start' and sum(call['op'] == 'start' for call in self.calls) == 1:
                raise ModelError('coordination_unavailable', 'transport_ReadTimeout')
            return {'state': self.state}

    journal = LostReply()
    session_with(tmp_path, journal)
    starts = [call for call in journal.calls if call['op'] == 'start']
    assert len(starts) == 2 and starts[0]['start_attempt'] and starts[0]['start_attempt'] == starts[1]['start_attempt']
