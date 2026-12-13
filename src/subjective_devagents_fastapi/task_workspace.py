"""One folder per task, so concurrent tasks never share a checkout (TAGGY-3532).

The shared workspace (``/subjective``) is a parent repository holding dozens of nested
repositories. A task folder is a git worktree of the parent repository (small: only its
own files) under ``<base>/.worktrees/<slug>``. A nested repository appears inside it, as
that repository's own worktree on branch ``task/<slug>``, the first time a tool of the
task touches a path inside it. Only repositories the task uses are copied.

Effects:
- A task's changed-file list is computed inside its own folder, so another task's edits
  cannot appear in it.
- The mutation fence is keyed by workspace, so tasks in different folders stop waiting
  on each other (WORKSPACE_BUSY).

Disable with SUBJECTIVE_DEVAGENTS_TASK_WORKTREES=0 (dispatches then share the base again).
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

from .language_models.contracts import ModelError

FOLDER = '.worktrees'
# Gitignored dependency folders reused from the base checkout instead of reinstalled.
# Node resolves modules relative to the importing file, so code still comes from the task
# folder. Python virtualenvs are NOT shared: an editable install would import base code.
SHARED_DEPENDENCIES = ('node_modules',)
_TAGGY = re.compile(r'\bTAGGY-(\d{1,7})\b')


def _installed(source: Path) -> bool:
    """The base checkout's dependency folder holds packages, not just tool caches (.vite-temp).

    A link to an empty folder sent every task's tests to "module not found" and the Coder spent
    minutes reinstalling (2026-12-13); without the link the agent installs into its own folder."""
    try:
        return source.is_dir() and any(not entry.name.startswith('.') for entry in source.iterdir())
    except OSError:
        return False


def enabled() -> bool:
    return os.environ.get('SUBJECTIVE_DEVAGENTS_TASK_WORKTREES', '1').strip().lower() not in {'0', 'false', 'off', 'no'}


def slug(binding: dict, assignment: str = '') -> str:
    """Readable and unique per channel task: taggy-3532-1a2b3c or task-1a2b3c4d.

    The task revision is left out on purpose. A person's follow-up after a round ends opens
    revision N+1 of the same task; it must find the files round N left (uncommitted work
    included) instead of a fresh checkout of main. create() brings a clean, fully published
    folder up to the main line, so a later revision never starts from stale code."""
    material = '\x1f'.join(str(binding.get(k) or '') for k in ('channel_id', 'task_id'))
    digest = hashlib.sha256(material.encode()).hexdigest()
    found = _TAGGY.search(assignment or '')
    return f'taggy-{found.group(1)}-{digest[:6]}' if found else f'task-{digest[:8]}'


def _legacy_slug(binding: dict, assignment: str, revision: str) -> str:
    """The name a folder had before 00ce204, when it was keyed per task revision."""
    material = '\x1f'.join(str(v or '') for v in (binding.get('channel_id'), binding.get('task_id'), revision))
    digest = hashlib.sha256(material.encode()).hexdigest()
    found = _TAGGY.search(assignment or '')
    return f'taggy-{found.group(1)}-{digest[:6]}' if found else f'task-{digest[:8]}'


def folder_name(base: str | Path, binding: dict, assignment: str = '') -> str:
    """The task's folder name: slug(), or the folder an earlier revision of the same task left.

    Folders made before the per-task name hold work (uncommitted included) under a
    per-revision name. A follow-up continues in the latest of them instead of starting over."""
    name = slug(binding, assignment)
    root = Path(base) / FOLDER
    if (root / name / '.git').exists():
        return name
    revision = str(binding.get('task_revision') or '')
    if revision.isdigit():
        for previous in range(int(revision), 0, -1):
            legacy = _legacy_slug(binding, assignment, str(previous))
            if (root / legacy / '.git').exists():
                return legacy
    return name


def branch_for(folder: Path) -> str:
    return 'task/' + Path(folder).name


def _git(cwd, *args, timeout=120, env=None):
    result = subprocess.run(['git', '-c', 'core.fsmonitor=false', '-C', str(cwd), *args], capture_output=True,
                            text=True, timeout=timeout,
                            env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/tmp'),
                                 'GIT_TERMINAL_PROMPT': '0',
                                 **{k: os.environ[k] for k in ('SSH_AUTH_SOCK', 'GIT_SSH_COMMAND') if os.environ.get(k)},
                                 **(env or {})})
    return result.returncode, result.stdout.strip(), result.stderr.strip()


@contextmanager
def _repo_lock(repository: Path):
    """Serialize `git worktree add` against one repository across concurrent tasks."""
    code, common, _ = _git(repository, 'rev-parse', '--path-format=absolute', '--git-common-dir', timeout=10)
    lock = Path(common if code == 0 and common else repository) / 'devagents-task-worktree.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _add_worktree(repository: Path, location: Path, branch: str):
    if location.exists() and any(location.iterdir()):
        raise ModelError('task_workspace_failed', f'{location} exists and is not empty; cannot place a worktree there')
    code, _, _ = _git(repository, 'rev-parse', '--verify', '--quiet', f'refs/heads/{branch}', timeout=10)
    # A new task branch starts from the published main line, so local commits other tasks left
    # unpushed in the shared checkout never ride along when this branch is pushed to main.
    start = 'HEAD'
    if code != 0:
        found, upstream, _ = _git(repository, 'rev-parse', '--abbrev-ref', '--symbolic-full-name', 'origin/HEAD', timeout=10)
        if found == 0 and upstream.startswith('origin/'):
            start = upstream
    args = ('worktree', 'add', str(location), branch) if code == 0 else \
        ('worktree', 'add', '--no-track', '-b', branch, str(location), start)
    with _repo_lock(repository):
        code, _, error = _git(repository, *args, timeout=600)
    if code:
        raise ModelError('task_workspace_failed', f'git worktree add failed in {repository}: {error[-300:]}')


def create(base: str | Path, name: str) -> Path:
    """The task folder (created once): a worktree of the base's own repository."""
    base = Path(base).resolve()
    folder = base / FOLDER / name
    if (folder / '.git').exists():
        catch_up(folder)
        return folder
    (base / FOLDER).mkdir(exist_ok=True)
    _exclude(base, f'/{FOLDER}/')
    _add_worktree(base, folder, branch_for(folder))
    return folder


def _exclude(repository: Path, pattern: str) -> None:
    """Keep task folders out of the base's `git status` without touching its .gitignore."""
    code, exclude, _ = _git(repository, 'rev-parse', '--path-format=absolute', '--git-path', 'info/exclude', timeout=10)
    if code or not exclude:
        return
    exclude = Path(exclude)
    lines = exclude.read_text().splitlines() if exclude.exists() else []
    if pattern not in lines:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text('\n'.join(lines + [pattern]) + '\n')


def task_root(workspace: str | Path) -> tuple[Path, Path] | None:
    """(base, folder) when `workspace` is a task folder, otherwise None."""
    folder = Path(workspace).resolve()
    if folder.parent.name != FOLDER:
        return None
    return folder.parent.parent, folder


def _recorded_kind(owner: Path, path: Path) -> str:
    """What the commit checked out in `owner` records at `path`: 'commit' (a submodule), 'tree', or ''."""
    code, entry, _ = _git(owner, 'ls-tree', 'HEAD', '--', str(path.relative_to(owner)), timeout=10)
    fields = entry.split(None, 2) if code == 0 else []
    return fields[1] if len(fields) >= 2 and fields[1] in {'commit', 'tree'} else ''


def _init_submodule(owner: Path, path: Path, git_env) -> None:
    """Check out a submodule the shared checkout never initialized (TAGGY-3573).

    The clone needs the company's GitHub token when the repository is private:
    `git_env()` returns the Git configuration that carries it, for this command only,
    so the token is never written into any Git config or remote URL."""
    relative = str(path.relative_to(owner))
    env = git_env() if git_env else None
    with _repo_lock(owner):
        if (path / '.git').exists():
            return
        code, _, error = _git(owner, 'submodule', 'update', '--init', '--', relative, timeout=900, env=env)
    if code:
        hint = '' if env else (' No company GitHub token was used: add GITHUB_TOKEN (read access is enough) '
                               'on the Key Vault page.')
        raise ModelError('task_workspace_failed',
                         f'Could not check out submodule {relative} in {owner}: {error[-300:]}{hint}')


def _nested_repositories(base: Path, relative: Path, git_env=None) -> list[Path]:
    """Nested repositories of the base along `relative`, outermost first.

    A submodule the base never checked out (missing or empty folder) is checked out
    first, so a task can work in it."""
    found, probe, owner = [], base, base
    for part in relative.parts:
        probe = probe / part
        if part == FOLDER and probe.parent == base:
            return []
        if not (probe / '.git').exists():
            if probe.is_dir() and any(probe.iterdir()):
                continue
            # Missing or empty: maybe a folder of the commit, maybe a submodule never checked out.
            kind = _recorded_kind(owner, probe)
            if kind != 'commit':
                if kind == 'tree' or probe.is_dir():
                    continue
                break
            _init_submodule(owner, probe, git_env)
        found.append(probe.relative_to(base))
        owner = probe
    return found


def materialize(workspace: str | Path, target: str | Path, git_env=None) -> list[str]:
    """Create, inside the task folder, the worktrees a path in it needs. Returns new ones.

    `git_env`, when given, is called only if a submodule has to be cloned first; it
    returns extra Git environment (the company GitHub token) or None."""
    roots = task_root(workspace)
    if roots is None:
        return []
    base, folder = roots
    try:
        relative = Path(os.path.normpath(Path(folder, target))).relative_to(folder)
    except ValueError:
        return []
    created = []
    for nested in _nested_repositories(base, relative, git_env):
        location = folder / nested
        if (location / '.git').exists():
            continue
        _add_worktree(base / nested, location, branch_for(folder))
        for name in SHARED_DEPENDENCIES:
            source, link = base / nested / name, location / name
            if (_installed(source) and not link.exists()
                    and _git(location, 'check-ignore', '-q', name + '/', timeout=10)[0] == 0):
                link.symlink_to(source)
                # `node_modules/` (trailing slash) does not match a symlink; exclude the link
                # itself so it never shows as an untracked change or blocks publication.
                code, exclude, _ = _git(location, 'rev-parse', '--path-format=absolute', '--git-path',
                                        'info/exclude', timeout=10)
                if code == 0 and exclude:
                    exclude = Path(exclude)
                    lines = exclude.read_text().splitlines() if exclude.exists() else []
                    if f'/{name}' not in lines:
                        exclude.parent.mkdir(parents=True, exist_ok=True)
                        exclude.write_text('\n'.join(lines + [f'/{name}']) + '\n')
        created.append(str(location))
    return created


_PATH_CHARS = r"[^\s'\"`;|&<>()$]*"


def tool_targets(workspace: str, name: str, arguments: dict) -> list[str]:
    """Paths inside the task folder a tool call names (absolute or workspace-relative)."""
    folder = str(Path(workspace).resolve())
    targets = []
    for key in ('file_path', 'path'):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            targets.append(str(Path(folder, value.strip())))
    if name == 'Bash':
        command = str(arguments.get('command') or '')
        targets += re.findall(re.escape(folder) + r'/' + _PATH_CHARS, command)
        try:
            from .channel_coordination import bash_workdir
            targets.append(str(bash_workdir(command, folder)))
        except ModelError:
            pass
    return [t for t in targets if t == folder or t.startswith(folder + '/')]


def _trees(folder: Path) -> list[Path]:
    """Every worktree in a task folder, innermost first."""
    return sorted((p.parent for p in folder.rglob('.git') if 'node_modules' not in p.parts),
                  key=lambda p: -len(p.parts))


def _mainline(tree: Path) -> str:
    code, upstream, _ = _git(tree, 'rev-parse', '--abbrev-ref', '--symbolic-full-name', 'origin/HEAD', timeout=10)
    return upstream if code == 0 and upstream.startswith('origin/') else 'origin/main'


def catch_up(folder: str | Path) -> list[str]:
    """Fast-forward each worktree of a reused task folder that holds no work of its own.

    A worktree is moved to its main line only when it has no uncommitted changes and every
    commit on its task branch is already in that main line (published). A worktree with
    unfinished work is left exactly as it is, so the next round continues it. Never resets,
    never discards. Uses the local origin refs (the shared checkout and every push keep them
    current); returns the worktrees that moved."""
    moved = []
    for tree in _trees(Path(folder)):
        code, status, _ = _git(tree, 'status', '--porcelain', '--ignore-submodules=all', timeout=60)
        if code or status:
            continue
        mainline = _mainline(tree)
        code, _, _ = _git(tree, 'rev-parse', '--verify', '--quiet', mainline, timeout=10)
        if code:
            continue
        code, ahead, _ = _git(tree, 'rev-list', '--count', f'{mainline}..HEAD', timeout=30)
        if code or ahead != '0':
            continue
        code, behind, _ = _git(tree, 'rev-list', '--count', f'HEAD..{mainline}', timeout=30)
        if code or behind in {'', '0'}:
            continue
        if _git(tree, 'merge', '--ff-only', '-q', mainline, timeout=300)[0] == 0:
            moved.append(str(tree))
    return moved


def publish(folder: str | Path) -> dict:
    """Merge-on-publish: put each worktree's task-branch commits straight onto origin's main line.

    Per worktree: fetch, rebase the task branch onto origin/main, push HEAD:main (fast-forward
    only, never forced). A conflict aborts the rebase and is reported, never resolved by choosing
    a side. Uncommitted changes are reported and left alone."""
    roots = task_root(folder)
    if roots is None:
        raise ModelError('task_workspace_failed', 'Not a task folder')
    _, folder = roots
    pushed, problems = [], []
    for tree in _trees(folder):
        code, status, _ = _git(tree, 'status', '--porcelain', '--ignore-submodules=all', timeout=60)
        if code or status:
            problems.append(f'{tree}: uncommitted changes, not published')
            continue
        code, _, error = _git(tree, 'fetch', '-q', 'origin', timeout=300)
        if code:
            problems.append(f'{tree}: fetch failed: {error[-200:]}')
            continue
        mainline = _mainline(tree)
        code, ahead, _ = _git(tree, 'rev-list', '--count', f'{mainline}..HEAD', timeout=30)
        if code or ahead in {'', '0'}:
            continue
        code, _, error = _git(tree, 'rebase', '-q', mainline, timeout=300)
        if code:
            _git(tree, 'rebase', '--abort', timeout=60)
            problems.append(f'{tree}: conflicts with {mainline}, not published: {error[-300:]}')
            continue
        code, _, error = _git(tree, 'push', '-q', 'origin', 'HEAD:' + mainline.split('/', 1)[1], timeout=300)
        if code:
            problems.append(f'{tree}: push to {mainline} failed: {error[-300:]}')
            continue
        pushed.append({'repository': str(tree), 'sha': _git(tree, 'rev-parse', 'HEAD', timeout=10)[1],
                       'target': mainline, 'commits': int(ahead)})
    return {'pushed': pushed, 'problems': problems}


def retire(folder: str | Path, *, force: bool = False) -> dict:
    """Remove a finished task folder. Refuses while any worktree has uncommitted changes
    or commits on its task branch that the repository's main line does not contain."""
    roots = task_root(folder)
    if roots is None:
        raise ModelError('task_workspace_failed', 'Not a task folder')
    base, folder = roots
    branch = branch_for(folder)
    trees = _trees(folder)
    problems = []
    for tree in trees:
        # Nested worktrees are checked on their own, so the parent ignores its gitlinks.
        code, status, _ = _git(tree, 'status', '--porcelain', '--ignore-submodules=all', timeout=60)
        if code or status:
            problems.append(f'{tree}: uncommitted changes')
            continue
        mainline = _mainline(tree)
        code, ahead, _ = _git(tree, 'rev-list', '--count', f'{mainline}..{branch}', timeout=30)
        if code or ahead not in {'', '0'}:
            problems.append(f'{tree}: {ahead or "?"} commit(s) on {branch} not in {mainline}')
    if problems and not force:
        return {'removed': False, 'problems': problems}
    for tree in trees:
        for name in SHARED_DEPENDENCIES:
            link = tree / name
            if link.is_symlink():
                link.unlink()
        # Run from the repository that owns the worktree, never from inside the tree itself.
        owner = base / tree.relative_to(folder) if tree != folder else base
        code, _, _ = _git(owner, 'worktree', 'remove', *(['--force'] if force else []), str(tree), timeout=120)
        if code == 0 and not problems:
            # Verified above: every commit on the branch is already on origin's main line.
            # A forced removal keeps the branch so unpublished commits stay recoverable.
            _git(owner, 'branch', '-D', branch, timeout=30)
    return {'removed': not folder.exists(), 'problems': problems}
