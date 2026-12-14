"""Publication tests use only disposable Git remotes."""
from dataclasses import replace
import subprocess

import pytest

from subjective_devagents_fastapi.channel_coordination import ChannelSession
from subjective_devagents_fastapi.language_models import ApiAgent, Identity, ModelRequest
from subjective_devagents_fastapi.language_models.contracts import ModelError
from subjective_devagents_fastapi import publication_scope as scope
from test_channel_coordination import Journal
from test_api_agent import ScriptedProxy, completion, tool_call


@pytest.fixture(autouse=True)
def file_locks_on(monkeypatch):
    """These tests cover the Coordination write leases: the chat has Options -> File locks on."""
    from subjective_devagents_fastapi.channel_coordination import ChannelSession
    monkeypatch.setattr(ChannelSession, 'locks_enabled', lambda self: True)


class OwnershipJournal(Journal):
    def __init__(self):
        super().__init__()
        self.owners = {}
        self.approvals = set()

    def __call__(self, body):
        if body['op'] == 'commit':
            self.calls.append(body)
            self.owners.setdefault((body['repository'], body['sha']), self.state['task_revision'])
            return {'state': self.state}
        if body['op'] == 'publication_scope':
            self.calls.append(body)
            publication = body['publication']
            foreign = [{'sha': sha, 'owner': 'no recorded provenance'} for sha in publication['commits']
                       if self.owners.get((publication['repository'], sha)) != self.state['task_revision']]
            authorized = not foreign or tuple(publication['commits']) in self.approvals
            return {'authorized': authorized, 'foreign': foreign, 'state': self.state}
        return super().__call__(body)


def run(cwd, *args):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    remote = tmp_path / 'remote.git'
    run(tmp_path, 'git', 'init', '-q', '--bare', '-b', 'main', str(remote))
    work = tmp_path / 'workspace'
    run(tmp_path, 'git', 'clone', '-q', str(remote), str(work))
    for key, value in (('user.email', 'agent@example.invalid'), ('user.name', 'Agent'), ('commit.gpgsign', 'false')):
        run(work, 'git', 'config', key, value)
    (work / 'a.txt').write_text('a\n')
    run(work, 'git', 'add', '.')
    run(work, 'git', 'commit', '-qm', 'A: base')
    run(work, 'git', 'push', '-q', 'origin', 'main')
    return work


def session_for(work, journal, turn='d'):
    identity = Identity('runtime', 'codex', model='t', strategy='api_agent', workspace=str(work), home=str(work.parent),
                        sandbox='workspace-write', api_base_url='http://unused', api_key_env='K')
    session = ChannelSession({'channel_id': 'c', 'dispatch_id': turn, 'instance_id': f'ai_git:{turn}', 'workflow_id': 'workflow'},
                             'ai_git', 'Bearer test-only', client=journal)
    session.start(identity, 'published', 'git_agent')
    session.lease_id = 'held'
    return session


def commit_as_task(session, work, name):
    command = f'git commit -qam "{name}"'
    (work / 'a.txt').write_text((work / 'a.txt').read_text() + name + '\n')
    session.check_publication(command)          # guard() runs this before the command
    run(work, 'git', 'commit', '-qam', name)
    session.after_bash(command)                 # and this after it succeeded
    return run(work, 'git', 'rev-parse', 'HEAD')


def test_unrelated_ancestry_stops_the_push(repo):
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    task_commit = commit_as_task(session, repo, 'B: task X fix')
    assert journal.owners[(str(repo), task_commit)] == '1'
    (repo / 'other.txt').write_text('c\n')
    run(repo, 'git', 'add', 'other.txt')
    run(repo, 'git', 'commit', '-qm', 'C: TAGGY-3515 unrelated menu change')   # not made by this task
    unrelated = run(repo, 'git', 'rev-parse', 'HEAD')
    with pytest.raises(ModelError) as error:
        session.guard('Bash', {'command': 'git push origin main'})
    assert error.value.code == 'PUBLICATION_SCOPE_CONFLICT'
    assert unrelated in str(error.value) and task_commit not in str(error.value)
    recorded = next(c for c in journal.calls if c['op'] == 'publication_scope')
    assert recorded['publication']['commits'] == [task_commit, unrelated]
    assert run(repo, 'git', 'ls-remote', 'origin', 'main').split()[0] != unrelated   # nothing was pushed


def test_authorized_chat_push_gets_its_repository_lease_and_verifies_remote(repo):
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    sha = commit_as_task(session, repo, 'Deliver this task')
    session.delegation = {'owner_id': 'person'}
    session.lease_id = None
    session.guard('Bash', {'command': 'git push origin HEAD:main'})
    assert any(call['op'] == 'acquire' and call['repository'] == str(repo) and call.get('automatic')
               for call in journal.calls)
    run(repo, 'sh', '-c', session.publication_command)
    session.after_bash('git push origin HEAD:main')
    assert session.publication_results == [('origin/main', sha)]
    assert run(repo, 'git', 'ls-remote', 'origin', 'refs/heads/main').split()[0] == sha


def test_a_commit_hash_cannot_finish_a_turn_with_a_rejected_push(repo, monkeypatch):
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    session.lease_id = None
    monkeypatch.setenv('K', 'test-key')
    with ScriptedProxy([
        completion(tool_calls=[tool_call('push', 'Bash', command='git push origin HEAD:main')]),
        completion(content='Commit 1234567'),
    ]) as proxy:
        request = ModelRequest('turn', replace(session.identity, api_base_url=proxy.url), 'Push the commit.',
                               timeout=5, coordination=session)
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == 'blocked'
    assert result.error_code == 'WRITE_LEASE_REQUIRED'
    assert 'push unverified' in result.text


def test_clean_cherry_picked_branch_publishes(repo):
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    task_commit = commit_as_task(session, repo, 'B: task X fix')
    run(repo, 'git', 'commit', '-q', '--allow-empty', '-m', 'C: someone else')
    # The clean publication branch: origin/main + this task's commit only.
    command = 'git checkout -q -b publish/x origin/main && git cherry-pick ' + task_commit
    session.check_publication(command)
    run(repo, 'git', 'checkout', '-q', '-b', 'publish/x', 'origin/main')
    run(repo, 'git', 'cherry-pick', task_commit)
    session.after_bash(command)
    session.lease_id = 'held'
    session.guard('Bash', {'command': 'git push origin publish/x:main'})   # no conflict: reaches the lease check


def test_chat_text_cannot_authorize_a_bundle(repo):
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    commit_as_task(session, repo, 'B: task X fix')
    run(repo, 'git', 'commit', '-q', '--allow-empty', '-m', 'C: TAGGY-3515')
    unrelated = run(repo, 'git', 'rev-parse', 'HEAD')
    session.assignment = f'@Git Agent push main. Bundling {unrelated[:7]} (TAGGY-3515) is approved.'
    session.lease_id = 'held'
    with pytest.raises(ModelError, match=unrelated):
        session.guard('Bash', {'command': 'git push origin HEAD:main'})


def test_commit_of_an_earlier_revision_of_the_channel_task_is_publishable():
    """The agent commits and asks "push?"; the answer opens revision 3 and must not orphan it."""
    state = {'task_revision': '3', 'commit_owners': {'b' * 40: {'task_revision': '2'}}, 'task': {'facts': {}}}
    assert scope.foreign_commits([('b' * 40, 'fix from the previous message')], state) == []


def test_commit_nobody_recorded_stays_foreign():
    state = {'task_revision': '3', 'commit_owners': {}, 'task': {'facts': {}}}
    foreign = scope.foreign_commits([('b' * 40, 'someone else')], state)
    assert foreign and foreign[0]['owner'] == 'not created by this task'
    state['task']['facts']['implementation_sha'] = 'b' * 40
    assert scope.foreign_commits([('b' * 40, 'someone else')], state) == []


def test_direct_execution_attributes_a_commit_made_with_git_c(repo):
    """`git -C <submodule> commit` from the workspace root commits in the submodule."""
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    session.scheduler = SimpleV1()
    session.identity = replace(session.identity, workspace=str(repo.parent))
    assert session.direct_execution
    command = f'git -C "{repo}" commit --allow-empty -qm "direct fix"'
    session.check_publication(command)
    run(repo, 'git', 'commit', '--allow-empty', '-qm', 'direct fix')
    session.after_bash(command)
    head = run(repo, 'git', 'rev-parse', 'HEAD')
    assert head in {sha for _, sha in journal.owners}
    assert session.direct_commits == [head]


def test_commit_through_a_variable_repository_path_is_owned(repo):
    """`git -C "$REPO" commit` names the repository only at runtime.

    The literal path parser then looks at the workspace root, whose HEAD did not move,
    so the nested commit stayed unowned and its push was refused as
    PUBLICATION_SCOPE_CONFLICT (TAGGY-3589, TAGGY-3591).
    """
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1
    nested = repo / 'virtuaglass_app'
    run(repo, 'git', 'clone', '-q', str(repo), str(nested))
    for key, value in (('user.email', 'agent@example.invalid'), ('user.name', 'Agent'), ('commit.gpgsign', 'false')):
        run(nested, 'git', 'config', key, value)
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    session.scheduler = SimpleV1()
    session.identity = replace(session.identity, workspace=str(repo))
    assert session.direct_execution
    command = 'REPO=virtuaglass_app && git -C "$REPO" commit --allow-empty -qm "nested fix"'
    session.check_publication(command)
    run(repo, 'sh', '-c', command)
    session.after_bash(command)
    head = run(nested, 'git', 'rev-parse', 'HEAD')
    assert head in {sha for _, sha in journal.owners}
    assert head in session.direct_commits
    journal.state['commit_owners'] = {
        sha: {'task_revision': '1'} for _, sha in journal.owners
    }
    assert scope.foreign_commits([(head, 'nested fix')], journal.state) == []


def test_commit_made_with_git_dir_can_be_published(repo):
    """`git --git-dir` creates a commit the path parser does not attribute.

    The push must still accept a commit this repository created.
    """
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1

    class OwnerJournal(OwnershipJournal):
        def __call__(self, body):
            if body['op'] == 'commit':
                self.calls.append(body)
                self.owners.setdefault((body['repository'], body['sha']), self.state['task_revision'])
                self.state.setdefault('commit_owners', {})[body['sha']] = {'task_revision': self.state['task_revision']}
                return {'state': self.state}
            if body['op'] == 'publication_scope':
                self.calls.append(body)
                return {'state': self.state}
            return super().__call__(body)

    nested = repo / 'virtuaglass_app'
    run(repo, 'git', 'clone', '-q', str(repo), str(nested))
    for key, value in (('user.email', 'agent@example.invalid'), ('user.name', 'Agent'), ('commit.gpgsign', 'false')):
        run(nested, 'git', 'config', key, value)
    (nested / 'a.txt').write_text('nested\n')
    run(nested, 'git', 'add', 'a.txt')
    journal = OwnerJournal()
    session = session_for(repo, journal)
    session.scheduler = SimpleV1()
    session.identity = replace(session.identity, workspace=str(repo))
    session.runtime_profile = {'network_access': True}
    command = 'git --git-dir=virtuaglass_app/.git --work-tree=virtuaglass_app commit -qm "nested fix"'
    session.check_publication(command)
    run(repo, 'sh', '-c', command)
    session.after_bash(command)
    head = run(nested, 'git', 'rev-parse', 'HEAD')
    journal.state.setdefault('commit_owners', {})
    session.check_publication('git -C virtuaglass_app push origin HEAD:refs/heads/main', runner=scope.git)
    assert head in journal.state['commit_owners'] or head in session.direct_commits


def test_commit_created_before_this_turn_can_be_published_from_the_task_repository(repo):
    """A later turn must publish a commit this repository created, even if ownership was not recorded."""
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1

    class OwnerJournal(OwnershipJournal):
        def __call__(self, body):
            if body['op'] == 'commit':
                self.calls.append(body)
                self.state.setdefault('commit_owners', {})[body['sha']] = {'task_revision': self.state['task_revision']}
                return {'state': self.state}
            if body['op'] == 'publication_scope':
                self.calls.append(body)
                return {'state': self.state}
            return super().__call__(body)

    (repo / 'a.txt').write_text('later\n')
    run(repo, 'git', 'commit', '-qam', 'task commit')
    head = run(repo, 'git', 'rev-parse', 'HEAD')
    journal = OwnerJournal()
    session = session_for(repo, journal)
    session.scheduler = SimpleV1()
    session.identity = replace(session.identity, workspace=str(repo))
    session.runtime_profile = {'network_access': True}
    session.check_publication('git push origin HEAD:refs/heads/main', runner=scope.git)
    assert head in journal.state.get('commit_owners', {})


def test_unchanged_repository_commits_stay_foreign_after_a_variable_path_commit(repo):
    """A commit nobody made in this command is still foreign."""
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1
    nested = repo / 'virtuaglass_app'
    run(repo, 'git', 'clone', '-q', str(repo), str(nested))
    for key, value in (('user.email', 'agent@example.invalid'), ('user.name', 'Agent'), ('commit.gpgsign', 'false')):
        run(nested, 'git', 'config', key, value)
    run(repo, 'git', 'commit', '--allow-empty', '-qm', 'someone else')
    foreign = run(repo, 'git', 'rev-parse', 'HEAD')
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    session.scheduler = SimpleV1()
    session.identity = replace(session.identity, workspace=str(repo))
    command = 'REPO=virtuaglass_app && git -C "$REPO" commit --allow-empty -qm "nested fix"'
    session.check_publication(command)
    run(repo, 'sh', '-c', command)
    session.after_bash(command)
    assert foreign not in {sha for _, sha in journal.owners}


def test_push_all_is_refused(repo):
    with pytest.raises(ModelError) as error:
        scope.push_targets('git push --all origin', str(repo))
    assert error.value.code == 'PUBLICATION_SCOPE_CONFLICT'


def test_pulled_commits_are_not_attributed_to_the_task(repo):
    """A fast-forward must not claim already existing commits, even when they are recent."""
    journal = OwnershipJournal()
    session = session_for(repo, journal)
    run(repo, 'git', 'checkout', '-q', '-b', 'other')
    run(repo, 'git', 'commit', '-q', '--allow-empty', '-m', 'C: someone else')
    foreign = run(repo, 'git', 'rev-parse', 'HEAD')
    run(repo, 'git', 'checkout', '-q', 'main')
    command = 'git merge -q --ff-only other'
    session.check_publication(command)
    run(repo, 'git', 'merge', '-q', '--ff-only', 'other')
    session.after_bash(command)
    assert (str(repo), foreign) not in journal.owners
    with pytest.raises(ModelError):
        session.guard('Bash', {'command': 'git push origin main'})


def test_successor_publishes_commits_made_with_git_c(repo):
    journal = OwnershipJournal()
    for turn in ('first turn', 'second turn'):
        session = session_for(repo, journal, turn=turn)
        session.identity = replace(session.identity, workspace=str(repo.parent))
        command = f'git -C "{repo}" commit --allow-empty -qm "{turn}"'
        session.check_publication(command)
        run(repo, 'git', 'commit', '--allow-empty', '-qm', turn)
        session.after_bash(command)
    successor = session_for(repo, journal, turn='third')
    successor.lease_id = 'held'
    successor.guard('Bash', {'command': 'git push origin main'})
    run(repo, 'sh', '-c', successor.publication_command)
    successor.after_bash('git push origin main')
    expected = run(repo, 'git', 'rev-parse', 'HEAD')
    assert successor.publication_results == [('origin/main', expected)]
    successor.guard('Bash', {'command': 'git status --short'})
    assert successor.publication_command is None
    assert run(repo, 'git', 'ls-remote', 'origin', 'refs/heads/main').split()[0] == expected
    successor.guard('Bash', {'command': 'git push origin main'})
    assert successor.publication_command == 'true'
    assert len([call for call in journal.calls if call['op'] == 'publication_scope']) == 1


def test_fixture_git_and_durable_journal_across_turns(repo, tmp_path, monkeypatch):
    """Run with the Chat API source on PYTHONPATH to exercise both services."""
    coordination = pytest.importorskip('subjective_chat_api.coordination')
    from subjective_chat_api.db import Database
    from subjective_chat_api.repository import ChatRepository

    monkeypatch.setenv('COLLABORATION_EXECUTION_MODE', 'legacy_multi_agent')
    database = Database(str(tmp_path / 'chat.db'))
    channel = ChatRepository(database).create_conversation('group', 'owner')['id']
    journal = coordination.ChannelCoordination(database)
    journal.mutate(channel, 'owner', {'op': 'enable', 'enabled': True}, manager=True, human=True)

    def agent(assignment):
        dispatch = journal.mutate(channel, 'owner', {
            'op': 'dispatch', 'agent_id': 'ai_claude', 'assignment': assignment,
        }, human=True, manager=True)
        binding = journal.binding(dispatch['state'], dispatch['dispatch'])
        session = ChannelSession(binding, 'ai_claude', '', client=lambda body: journal.mutate(
            channel, 'ai_claude', {**body, '_runtime': True}))
        identity = Identity('runtime', 'claude', model='claude', strategy='api_agent', workspace=str(tmp_path),
                            home=str(tmp_path), sandbox='workspace-write', api_base_url='http://unused', api_key_env='K')
        session.start(identity, 'published', 'coder_agent')
        session.auto_acquire = True
        return session

    def bash(session, command):
        session.guard('Bash', {'command': command})
        result = run(tmp_path, 'sh', '-c', session.publication_command or command)
        session.after_bash(command)
        return result

    website_remote = tmp_path / 'website.git'
    website = tmp_path / 'Website with spaces'
    assert scope.PUSH.search(f'git -C "{website}" -c push.followTags=true push origin main')
    run(tmp_path, 'git', 'clone', '-q', '--bare', str(repo), str(website_remote))
    run(tmp_path, 'git', 'clone', '-q', str(website_remote), str(website))

    def commit_command(directory, subject):
        return (f'git -C "{directory}" -c user.name=Fixture -c user.email=fixture@example.invalid '
                f'commit --allow-empty -qm "{subject}"')

    for directory in (repo, website):
        run(directory, 'git', 'config', 'user.name', 'Fixture')
        run(directory, 'git', 'config', 'user.email', 'fixture@example.invalid')

    first = agent('TAGGY-3554 country access')
    bash(first, f'git -C "{repo}" commit --allow-empty -qm country')
    country = run(repo, 'git', 'rev-parse', 'HEAD')
    first.finish('completed')

    database.close()
    database = Database(str(tmp_path / 'chat.db'))
    journal = coordination.ChannelCoordination(database)
    second = agent('Select newest version')
    bash(second, f'git -C "{repo}" commit --allow-empty -qm version')
    second.tool('acquire', {'repository': str(website), 'paths': ['.'], 'mode': 'write'})
    bash(second, commit_command(website, 'website'))
    second.finish('completed')

    third = agent('Publish both repositories')
    for directory in (repo, website):
        third.tool('acquire', {'repository': str(directory), 'paths': ['.'], 'mode': 'write'})
        command = f'git -C "{directory}" push origin main'
        bash(third, command)
        assert run(directory, 'git', 'ls-remote', 'origin', 'refs/heads/main').split()[0] == run(directory, 'git', 'rev-parse', 'HEAD')
    assert [sha for _, sha in third.publication_results]
    assert journal.db.query_one('SELECT dispatch_id FROM coordination_commit_provenance WHERE sha=?',
                                (country,))['dispatch_id'] == first.binding['dispatch_id']
    third.finish('completed')

    for subject in ('unrecorded country', 'unrecorded version'):
        run(repo, 'sh', '-c', commit_command(repo, subject))
    publisher = agent('Publish specific unrecorded commits')
    command = f'git -C "{repo}" push origin main'
    with pytest.raises(ModelError, match='PENDING'):
        bash(publisher, command)
    decision_id = publisher.pending_user_decision
    assert decision_id
    publisher.finish('blocked', 'PUBLICATION_SCOPE_CONFLICT')
    journal.mutate(channel, 'owner', {'op': 'resolve_decision', 'id': decision_id,
                                   'status': 'RESOLVED', 'answer': 'APPROVE'}, manager=True, human=True)
    resumed = agent('Continue approved publication')
    bash(resumed, command)
    assert len(resumed.publication_results) == 1
    bash(resumed, command)
    assert len(resumed.publication_results) == 1
    resumed.finish('completed')
    database.close()


def test_observed_commit_is_replayed_after_callback_outage(repo, tmp_path, monkeypatch):
    from subjective_devagents_fastapi import channel_coordination
    from subjective_devagents_fastapi.language_models.store import TurnStore

    monkeypatch.setattr(channel_coordination, 'CALL_BACKOFF', ())
    journal = OwnershipJournal()
    store = TurnStore(tmp_path / 'turns.db')

    def attach(session):
        session.binding.update(task_id='TAGGY-3554', task_revision='1')
        session.delegation = {'runtime': 'fixture'}
        session.completion_store = store

    turn = session_for(repo, journal, turn='first')
    attach(turn)

    def unavailable(body):
        if body['op'] == 'commit':
            raise ModelError('coordination_unavailable', 'Fixture outage')
        return journal(body)

    turn._client = unavailable
    command = 'git commit --allow-empty -qm country'
    turn.guard('Bash', {'command': command})
    run(repo, 'sh', '-c', command)
    with pytest.raises(ModelError, match='Fixture outage'):
        turn.after_bash(command)
    assert not journal.owners

    successor = session_for(repo, journal, turn='second')
    attach(successor)
    successor.guard('Bash', {'command': 'git push origin main'})
    expected = run(repo, 'git', 'rev-parse', 'HEAD')
    assert journal.owners[(str(repo), expected)] == '1'
    observation = next(call for call in journal.calls if call['op'] == 'commit')
    assert observation['dispatch_id'] == 'second' and observation['observed_dispatch_id'] == 'first'
    with store.connection() as database:
        assert not database.execute('SELECT 1 FROM coordination_commit_outbox').fetchall()


def test_company_credential_push_passes_the_strict_direct_execution_check(repo):
    """TAGGY-3576: PushWithCompanyCredential ran `push origin HEAD:main`, which the strict check
    refuses ('git push origin HEAD:refs/heads/branch'), so the tool could never push in direct execution."""
    from subjective_devagents_fastapi import vault_context
    command = vault_context.push_command({'credential': 'GITHUB_TOKEN', 'repository': str(repo)}, '/')
    [(folder, remote, source, destination)] = scope.push_targets(command, str(repo), strict=True)
    assert (folder.resolve(), remote, source, destination) == (repo.resolve(), 'origin', 'HEAD', 'main')
    assert scope.legacy_push(command, str(repo))[1:] == ('origin', 'HEAD', 'main')


@pytest.mark.parametrize('command', [
    'cd /w && git -c http.https://github.com/.extraheader="AUTHORIZATION: basic $(echo -n x:$T | base64 -w0)" '
    'push origin HEAD:main',
    'git -c http.extraheader=AUTHORIZATION:$(printf x | base64) push origin HEAD:main',
    'git --git-dir=/w/.git push origin main',
    'GIT_ASKPASS=/x git push origin HEAD:main',
    'echo $(git push origin main)',
    'git push origin HEAD:refs/heads/main',
])
def test_every_spelling_of_git_push_is_a_publication(command):
    """An inline -c value with spaces hid the push from the check: it ran unverified (TAGGY-3576)."""
    assert scope.publishes(command)


@pytest.mark.parametrize('command', [
    'git commit -qm "fix the push button"', 'git log --grep push', 'npm run push', 'git status && git diff',
    'git -c user.name=a commit -m x',
])
def test_commands_that_only_mention_push_are_not_publications(command):
    assert not scope.publishes(command)


def test_hidden_push_is_refused_in_direct_execution(repo):
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1
    session = session_for(repo, OwnershipJournal())
    session.scheduler = SimpleV1()
    session.runtime_profile = {'network_access': True}
    command = f'cd {repo} && git -c http.https://github.com/.extraheader="AUTHORIZATION: basic x y" push origin HEAD:main'
    with pytest.raises(ModelError) as error:
        session.check_publication(command, runner=scope.git)
    assert error.value.code == 'PUBLICATION_SCOPE_UNVERIFIED'


def test_a_push_the_turn_verified_clears_an_earlier_refusal(repo, monkeypatch):
    """The agent pushed after the runtime refused a push; the turn's own pushed check found every
    commit on origin/main. The earlier refusal must not turn the verified result into 'blocked'."""
    from types import SimpleNamespace
    from subjective_devagents_fastapi.schedulers.models import ExecutionPolicy

    class Verified:
        push_verified = False

        def tools(self):
            return {}

        def system(self):
            return ''

        def handles(self, name):
            return False

        def before_tool(self, name, arguments):
            return None

        async def finish(self, text, run, ask, emit, model=''):
            self.push_verified = True
            return 'accept', text

    hooks = Verified()
    session = session_for(repo, OwnershipJournal())
    session.lease_id = None
    session.scheduler = SimpleNamespace(execution_policy=ExecutionPolicy(turn_hooks=lambda *_: hooks))
    monkeypatch.setenv('K', 'test-key')
    script = [completion(tool_calls=[tool_call('push', 'Bash', command='git push origin HEAD:main')]),
              completion(content='Pushed.')]
    with ScriptedProxy(script) as proxy:
        request = ModelRequest('turn', replace(session.identity, api_base_url=proxy.url), 'Push the commit.',
                               timeout=5, coordination=session)
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == 'completed', result.text
    assert session.publication_problem is None

    hooks.finish = lambda *args, **kwargs: _accept_unverified(args[0])
    hooks.push_verified = False
    with ScriptedProxy(script) as proxy:
        request = ModelRequest('turn', replace(session.identity, api_base_url=proxy.url), 'Push the commit.',
                               timeout=5, coordination=session)
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == 'blocked' and 'push unverified' in result.text


async def _accept_unverified(text):
    return 'accept', text
