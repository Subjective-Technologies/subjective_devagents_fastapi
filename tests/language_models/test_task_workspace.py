"""TAGGY-3532: each task works in its own folder, so tasks never share a checkout."""
import subprocess
from pathlib import Path

import pytest

from subjective_devagents_fastapi import task_workspace
from subjective_devagents_fastapi.workspace_fence import fence_key


def git(cwd, *args):
    return subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def init(path):
    path.mkdir(parents=True, exist_ok=True)
    git(path, 'init', '-q', '-b', 'main')
    git(path, 'config', 'user.email', 't@example.com')
    git(path, 'config', 'user.name', 't')


@pytest.fixture
def base(tmp_path):
    root = tmp_path / 'subjective'
    init(root)
    (root / 'README.md').write_text('parent\n')
    nested = root / 'services' / 'svc'
    init(nested)
    (nested / 'app.py').write_text('print(1)\n')
    (nested / '.gitignore').write_text('node_modules/\n')
    git(nested, 'add', '.')
    git(nested, 'commit', '-qm', 'svc')
    (nested / 'node_modules' / 'react').mkdir(parents=True)
    (root / '.gitignore').write_text('.worktrees/\nservices/svc/\n')
    git(root, 'add', '.')
    git(root, 'commit', '-qm', 'parent')
    return root


def test_slug_is_readable_and_unique_per_task():
    one = task_workspace.slug({'channel_id': 'a', 'task_id': '1', 'task_revision': '1'}, '[taggy-task:9]\nTAGGY-3532 x')
    two = task_workspace.slug({'channel_id': 'b', 'task_id': '1', 'task_revision': '1'}, 'TAGGY-3532 x')
    assert one.startswith('taggy-3532-') and two.startswith('taggy-3532-') and one != two
    assert task_workspace.slug({'channel_id': 'a'}).startswith('task-')


def test_follow_up_revision_reuses_the_task_folder():
    """A person's follow-up opens revision N+1 of the same task: same folder, so the work stays."""
    first = task_workspace.slug({'channel_id': 'a', 'task_id': 'channel', 'task_revision': '1'}, 'TAGGY-3575 x')
    follow = task_workspace.slug({'channel_id': 'a', 'task_id': 'channel', 'task_revision': '2'}, 'TAGGY-3575 y')
    other = task_workspace.slug({'channel_id': 'a', 'task_id': 'other', 'task_revision': '1'}, 'TAGGY-3575 x')
    assert first == follow != other


def test_folder_and_nested_worktree_are_created_lazily(base):
    folder = task_workspace.create(base, 'taggy-1-abc')
    assert folder == base / '.worktrees' / 'taggy-1-abc'
    assert (folder / 'README.md').read_text() == 'parent\n'
    assert git(folder, 'branch', '--show-current') == 'task/taggy-1-abc'
    assert not (folder / 'services' / 'svc' / 'app.py').exists()
    assert task_workspace.create(base, 'taggy-1-abc') == folder  # idempotent

    created = task_workspace.materialize(folder, 'services/svc/app.py')
    tree = folder / 'services' / 'svc'
    assert created == [str(tree)]
    assert (tree / 'app.py').read_text() == 'print(1)\n'
    assert git(tree, 'branch', '--show-current') == 'task/taggy-1-abc'
    assert (tree / 'node_modules').is_symlink()
    assert task_workspace.materialize(folder, str(tree / 'app.py')) == []

    # Edits in the task folder never touch the shared checkout.
    (tree / 'app.py').write_text('print(2)\n')
    assert (base / 'services' / 'svc' / 'app.py').read_text() == 'print(1)\n'
    assert git(base / 'services' / 'svc', 'status', '--porcelain') == ''


def test_materialize_ignores_paths_outside_a_task_folder(base):
    assert task_workspace.materialize(base, 'services/svc/app.py') == []
    folder = task_workspace.create(base, 'taggy-2-abc')
    assert task_workspace.materialize(folder, '/etc/passwd') == []


def test_tool_targets(base):
    folder = str(task_workspace.create(base, 'taggy-3-abc'))
    assert task_workspace.tool_targets(folder, 'Read', {'file_path': 'services/svc/app.py'}) == \
        [f'{folder}/services/svc/app.py']
    targets = task_workspace.tool_targets(folder, 'Bash', {'command': f'cd {folder}/services/svc && ls'})
    assert f'{folder}/services/svc' in targets
    assert task_workspace.tool_targets(folder, 'Read', {'file_path': '/etc/passwd'}) == []


def test_fence_is_per_task_folder(base):
    one = task_workspace.create(base, 'taggy-4-a')
    two = task_workspace.create(base, 'taggy-4-b')
    assert fence_key(str(base)) == 'local-mutations'
    assert fence_key(str(one)) != fence_key(str(two))
    assert fence_key(str(one)).startswith('local-mutations-')


def test_retire_refuses_unmerged_work_then_removes(base):
    folder = task_workspace.create(base, 'taggy-5-abc')
    task_workspace.materialize(folder, 'services/svc/app.py')
    tree = folder / 'services' / 'svc'
    (tree / 'app.py').write_text('print(3)\n')
    result = task_workspace.retire(folder)
    assert not result['removed'] and any('uncommitted' in p for p in result['problems'])
    assert (tree / 'app.py').exists()
    git(tree, 'checkout', '--', 'app.py')
    result = task_workspace.retire(folder, force=True)
    assert result['removed'] and not folder.exists()
    assert (base / 'services' / 'svc' / 'node_modules').is_dir()
    assert (base / 'services' / 'svc' / 'app.py').read_text() == 'print(1)\n'


def with_remote(repo, tmp_path, name):
    remote = tmp_path / f'{name}.git'
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'main', str(remote)], check=True)
    git(repo, 'remote', 'add', 'origin', str(remote))
    git(repo, 'push', '-q', '-u', 'origin', 'main')
    git(repo, 'remote', 'set-head', 'origin', 'main')
    return remote


def other_clone(remote, tmp_path):
    other = tmp_path / 'other'
    subprocess.run(['git', 'clone', '-q', str(remote), str(other)], check=True)
    git(other, 'config', 'user.email', 'o@example.com')
    git(other, 'config', 'user.name', 'o')
    return other


def test_publish_pushes_task_commits_straight_to_main_then_retire_cleans_up(base, tmp_path):
    svc = base / 'services' / 'svc'
    remote = with_remote(svc, tmp_path, 'svc')
    with_remote(base, tmp_path, 'parent')
    folder = task_workspace.create(base, 'taggy-6-abc')
    task_workspace.materialize(folder, 'services/svc/app.py')
    tree = folder / 'services' / 'svc'
    (tree / 'app.py').write_text('print(6)\n')
    git(tree, 'commit', '-qam', 'TAGGY-6 change')
    # Someone else pushed meanwhile: the task branch is rebased on top, never forced.
    other = other_clone(remote, tmp_path)
    (other / 'other.txt').write_text('x\n')
    git(other, 'add', '.')
    git(other, 'commit', '-qm', 'other')
    git(other, 'push', '-q', 'origin', 'main')

    result = task_workspace.publish(folder)
    assert result['problems'] == []
    assert [item['repository'] for item in result['pushed']] == [str(tree)]
    assert git(remote, 'rev-parse', 'main') == result['pushed'][0]['sha']
    assert git(remote, 'show', 'main:app.py') == 'print(6)' and git(remote, 'show', 'main:other.txt') == 'x'

    assert task_workspace.retire(folder) == {'removed': True, 'problems': []}
    assert 'task/taggy-6-abc' not in git(svc, 'branch', '--list')


def test_publish_reports_conflicts_and_uncommitted_work_without_pushing(base, tmp_path):
    svc = base / 'services' / 'svc'
    remote = with_remote(svc, tmp_path, 'svc')
    folder = task_workspace.create(base, 'taggy-7-abc')
    task_workspace.materialize(folder, 'services/svc/app.py')
    tree = folder / 'services' / 'svc'
    (tree / 'app.py').write_text('print(7)\n')
    git(tree, 'commit', '-qam', 'TAGGY-7 change')
    other = other_clone(remote, tmp_path)
    (other / 'app.py').write_text('print(99)\n')
    git(other, 'commit', '-qam', 'same line')
    git(other, 'push', '-q', 'origin', 'main')
    before = git(remote, 'rev-parse', 'main')
    (folder / 'README.md').write_text('dirty\n')

    result = task_workspace.publish(folder)
    assert result['pushed'] == []
    assert any('conflicts' in p and p.startswith(str(tree) + ':') for p in result['problems'])
    assert any('uncommitted' in p and p.startswith(str(folder) + ':') for p in result['problems'])
    assert git(remote, 'rev-parse', 'main') == before
    assert git(tree, 'status', '--porcelain') == '' and (tree / 'app.py').read_text() == 'print(7)\n'
    assert not task_workspace.retire(folder)['removed']


def test_new_task_branch_starts_from_published_main(base, tmp_path):
    svc = base / 'services' / 'svc'
    with_remote(svc, tmp_path, 'svc')
    (svc / 'local.txt').write_text('unpushed\n')
    git(svc, 'add', '.')
    git(svc, 'commit', '-qm', 'another task, unpushed')
    folder = task_workspace.create(base, 'taggy-8-abc')
    task_workspace.materialize(folder, 'services/svc')
    assert not (folder / 'services' / 'svc' / 'local.txt').exists()


def test_follow_up_continues_in_the_folder_an_earlier_revision_left(base):
    """Folders made before the per-task name are keyed per revision; a follow-up finds the latest."""
    binding = {'channel_id': 'c', 'task_id': 'channel', 'task_revision': '4'}
    assert task_workspace.folder_name(base, binding, 'TAGGY-3575 x') == task_workspace.slug(binding, 'TAGGY-3575 x')
    older = task_workspace.create(base, task_workspace._legacy_slug(binding, 'TAGGY-3575 x', '2'))
    latest = task_workspace.create(base, task_workspace._legacy_slug(binding, 'TAGGY-3575 x', '3'))
    assert task_workspace.folder_name(base, binding, 'TAGGY-3575 x') == latest.name != older.name
    current = task_workspace.create(base, task_workspace.slug(binding, 'TAGGY-3575 x'))
    assert task_workspace.folder_name(base, binding, 'TAGGY-3575 x') == current.name


def _published_elsewhere(remote, svc, tmp_path, name):
    other = other_clone(remote, tmp_path)
    (other / name).write_text('later\n')
    git(other, 'add', '.')
    git(other, 'commit', '-qm', 'later work on main')
    git(other, 'push', '-q', 'origin', 'main')
    git(svc, 'fetch', '-q', 'origin')


def test_reused_folder_with_unfinished_work_is_left_alone(base, tmp_path):
    svc = base / 'services' / 'svc'
    remote = with_remote(svc, tmp_path, 'svc')
    folder = task_workspace.create(base, 'taggy-9-abc')
    task_workspace.materialize(folder, 'services/svc/app.py')
    tree = folder / 'services' / 'svc'
    (tree / 'new_page.py').write_text('round one, not committed\n')
    (tree / 'app.py').write_text('print(9)\n')
    _published_elsewhere(remote, svc, tmp_path, 'later.txt')
    head = git(tree, 'rev-parse', 'HEAD')

    assert task_workspace.create(base, 'taggy-9-abc') == folder
    assert git(tree, 'rev-parse', 'HEAD') == head
    assert (tree / 'new_page.py').read_text() == 'round one, not committed\n'
    assert (tree / 'app.py').read_text() == 'print(9)\n' and not (tree / 'later.txt').exists()

    # Committed but unpublished work is kept too.
    git(tree, 'add', '.')
    git(tree, 'commit', '-qm', 'TAGGY-9 round one')
    head = git(tree, 'rev-parse', 'HEAD')
    assert task_workspace.catch_up(folder) == []
    assert git(tree, 'rev-parse', 'HEAD') == head


def test_reused_folder_whose_work_is_published_catches_up_with_main(base, tmp_path):
    svc = base / 'services' / 'svc'
    remote = with_remote(svc, tmp_path, 'svc')
    with_remote(base, tmp_path, 'parent')
    folder = task_workspace.create(base, 'taggy-10-abc')
    task_workspace.materialize(folder, 'services/svc/app.py')
    tree = folder / 'services' / 'svc'
    (tree / 'app.py').write_text('print(10)\n')
    git(tree, 'commit', '-qam', 'TAGGY-10 round one')
    assert task_workspace.publish(folder)['problems'] == []
    _published_elsewhere(remote, svc, tmp_path, 'later.txt')

    assert task_workspace.create(base, 'taggy-10-abc') == folder
    assert git(tree, 'rev-parse', 'HEAD') == git(svc, 'rev-parse', 'origin/main')
    assert (tree / 'later.txt').read_text() == 'later\n' and (tree / 'app.py').read_text() == 'print(10)\n'
    assert git(tree, 'branch', '--show-current') == 'task/taggy-10-abc'


def _uninitialized_submodule(tmp_path):
    """A parent whose submodule (SSH URL on github.com) was never checked out in the shared checkout."""
    remote = tmp_path / 'site.git'
    source = tmp_path / 'site-src'
    init(source)
    (source / 'index.html').write_text('site\n')
    git(source, 'add', '.')
    git(source, 'commit', '-qm', 'site')
    subprocess.run(['git', 'clone', '-q', '--bare', str(source), str(remote)], check=True)
    root = tmp_path / 'subjective'
    init(root)
    (root / '.gitignore').write_text('.worktrees/\n')
    url = 'git@github.com:Example/Site.git'
    # The path is a submodule of the parent; the shared checkout never cloned it.
    sha = git(source, 'rev-parse', 'HEAD')
    (root / '.gitmodules').write_text(f'[submodule "websites/site"]\n\tpath = websites/site\n\turl = {url}\n')
    git(root, 'update-index', '--add', '--cacheinfo', f'160000,{sha},websites/site')
    git(root, 'add', '.gitignore', '.gitmodules')
    git(root, 'commit', '-qm', 'parent')
    assert not (root / 'websites' / 'site').exists()
    # What the vault token configuration does for github.com, pointed at the local remote.
    env = {'GIT_CONFIG_COUNT': '2',
           'GIT_CONFIG_KEY_0': f'url.{remote}.insteadOf', 'GIT_CONFIG_VALUE_0': url,
           'GIT_CONFIG_KEY_1': 'protocol.file.allow', 'GIT_CONFIG_VALUE_1': 'always'}
    return root, sha, env


def test_materialize_checks_out_a_submodule_the_shared_checkout_never_cloned(tmp_path):
    root, sha, env = _uninitialized_submodule(tmp_path)
    folder = task_workspace.create(root, 'taggy-3573-abc')
    asked = []

    def git_env():
        asked.append(1)
        return env

    assert task_workspace.materialize(folder, 'README.md', git_env) == []
    assert asked == []   # no clone needed, no credential read
    created = task_workspace.materialize(folder, 'websites/site/index.html', git_env)
    tree = folder / 'websites' / 'site'
    assert created == [str(tree)] and asked == [1]
    assert (tree / 'index.html').read_text() == 'site\n'
    assert git(tree, 'branch', '--show-current') == 'task/taggy-3573-abc'
    # The shared checkout now has it at the pinned commit; no token lands in any Git config.
    assert git(root / 'websites' / 'site', 'rev-parse', 'HEAD') == sha
    assert git(root / 'websites' / 'site', 'remote', 'get-url', 'origin') == 'git@github.com:Example/Site.git'
    assert 'extraheader' not in git(root, 'config', '--list', '--show-origin').lower()
    # A second task reuses the checkout and never asks again.
    other = task_workspace.create(root, 'taggy-3573-def')
    assert task_workspace.materialize(other, 'websites/site', git_env) == [str(other / 'websites' / 'site')]
    assert asked == [1]


def test_materialize_names_the_missing_token_when_a_submodule_cannot_be_cloned(tmp_path):
    root, _, _ = _uninitialized_submodule(tmp_path)
    folder = task_workspace.create(root, 'taggy-3573-ghi')
    with pytest.raises(task_workspace.ModelError) as error:
        task_workspace.materialize(folder, 'websites/site/index.html',
                                   lambda: None)
    assert error.value.code == 'task_workspace_failed' and 'GITHUB_TOKEN' in str(error.value)
    # An empty folder that is not a submodule is just a folder.
    (root / 'empty').mkdir()
    assert task_workspace.materialize(folder, 'empty/x', lambda: pytest.fail('no clone')) == []


def test_agents_work_in_the_company_workspace_when_the_server_has_one(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from subjective_devagents_fastapi import llm_service
    service = SimpleNamespace(root='/bundle')
    default = lambda provider: llm_service.LlmService._default_workspace(service, provider)
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_ARCHITECTURE_ROOT', str(tmp_path))
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_COMPANY_NAME', 'Subjective Technologies')
    monkeypatch.setenv('SUBJECTIVE_DEVAGENTS_LLM_WORKSPACE', '/subjective')
    assert default('claude') == '/subjective'          # no company workspace yet
    clone = tmp_path / 'subjective_technologies' / 'subjective_technologies' / 'subjective'
    clone.mkdir(parents=True)
    (clone.parent / 'workspace').symlink_to('subjective/')
    assert default('claude') == str(clone.parent / 'workspace')
    assert default('ssh') == '/bundle'
    monkeypatch.delenv('SUBJECTIVE_DEVAGENTS_COMPANY_NAME')
    from subjective_devagents_fastapi import auth
    monkeypatch.setattr(auth, 'COMPANY_NAME_FILE', tmp_path / 'missing')
    assert default('claude') == '/subjective'


def test_task_folders_stay_out_of_the_base_status(base):
    task_workspace.create(base, 'taggy-4-abc')
    (base / '.gitignore').write_text('services/svc/\n')   # the company repo does not ignore them
    assert git(base, 'status', '--porcelain', '--', '.worktrees') == ''


def test_an_empty_shared_dependency_folder_is_not_linked(base):
    """2026-12-13: the base checkout's node_modules held only .vite-temp; every task folder
    linked to it and the Coder spent minutes finding out and reinstalling."""
    shared = base / 'services' / 'svc' / 'node_modules'
    (shared / 'react').rmdir()
    (shared / '.vite-temp').mkdir()
    folder = task_workspace.create(base, 'taggy-2-abc')
    task_workspace.materialize(folder, 'services/svc/app.py')
    assert not (folder / 'services' / 'svc' / 'node_modules').exists()
