"""Git observations and publication range checks for coordinated dispatches."""
from __future__ import annotations

import hashlib
import re
import shlex
import subprocess
from pathlib import Path

from .language_models.contracts import ModelError

_GIT_OPTIONS = r"""(?:\s+(?:-[Cc]\s+(?:'[^']*'|"[^"]*"|[^\s;&|]+)|--(?:git-dir|work-tree)(?:=|\s+)(?:'[^']*'|"[^"]*"|[^\s;&|]+)))*"""
PUSH = re.compile(rf'\bgit\b({_GIT_OPTIONS})\s+push\b([^;&|\n]*)')
COMMIT_MAKERS = re.compile(rf'\bgit\b{_GIT_OPTIONS}\s+(?:commit|cherry-pick|merge|rebase|am|revert|pull)\b')
_VALUED = {'--repo', '--receive-pack', '--exec', '-o', '--push-option', '--signed'}
MAX_RANGE = 200
COMMIT_OPERATIONS = {'commit', 'cherry-pick', 'merge', 'rebase', 'am', 'revert', 'pull'}


# Global git options that take the next word as their value.
_GIT_VALUED_OPTIONS = {'-C', '-c', '--git-dir', '--work-tree', '--namespace', '--super-prefix', '--config-env',
                       '--exec-path'}


def _git_subcommands(command):
    """The subcommand of every git invocation in a shell command, after git's own options.

    PUSH only matches option values without spaces, so `git -c http.<url>.extraheader="AUTHORIZATION:
    basic ..." push` was not seen as a push: it ran unchecked and its result was never verified."""
    from .channel_coordination import _split_shell

    # A $(...) or `...` substitution may hold | or ; that would split the command it sits in:
    # read each substitution as its own command and leave a placeholder word in its place.
    text, inner = command or '', []
    substitution = re.compile(r'\$\(([^()]*)\)|`([^`]*)`')
    while True:
        replaced = substitution.sub(lambda match: inner.append(match.group(1) or match.group(2) or '') or 'SUBST',
                                    text)
        if replaced == text:
            break
        text = replaced
    found = [name for part in inner for name in _git_subcommands(part)]
    for part, _separator in _split_shell(text):
        try:
            tokens = shlex.split(part)
        except ValueError:
            if re.search(r'\bgit\b.*\bpush\b', part):
                found.append('push')    # cannot be parsed: treat a possible push as one
            continue
        for index, token in enumerate(tokens):
            if Path(token).name != 'git':
                continue
            rest = tokens[index + 1:]
            while rest and rest[0].startswith('-'):
                rest = rest[2:] if rest[0] in _GIT_VALUED_OPTIONS else rest[1:]
            if rest:
                found.append(rest[0])
    return found


def publishes(command):
    """Whether a shell command runs git push, in any spelling."""
    return bool(PUSH.search(command or '')) or 'push' in _git_subcommands(command)


def git(cwd, *args, timeout=15):
    try:
        done = subprocess.run(['git', '-C', str(cwd), *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _directory(prefix, workdir):
    folder = Path(workdir)
    try:
        tokens = shlex.split(prefix or '')
    except ValueError:
        return folder
    for index, token in enumerate(tokens):
        if token == '-C' and index + 1 < len(tokens):
            path = Path(tokens[index + 1])
            folder = path if path.is_absolute() else folder / path
    return folder


def git_segments(command, workspace):
    """Find literal Git invocations with the directory in effect for each segment."""
    from .channel_coordination import _cd_destination, _split_shell

    folder = Path(workspace)
    for part, separator in _split_shell(command):
        try:
            tokens = shlex.split(part)
        except ValueError:
            return
        if not tokens:
            continue
        if tokens[0] == 'cd':
            destination = _cd_destination(tokens)
            if not destination or separator not in {'&&', ';'}:
                return
            folder = (folder / destination).resolve()
            continue
        if Path(tokens[0]).name != 'git':
            continue
        tokens = tokens[1:]
        git_folder = folder
        while len(tokens) >= 2:
            option, value = tokens[:2]
            if option == '-C' and not any(char in value for char in '$`~*?[]'):
                git_folder = (git_folder / value).resolve()
            elif option != '-c' or value.partition('=')[0].lower() not in {'user.name', 'user.email', 'commit.gpgsign'}:
                break
            tokens = tokens[2:]
        if tokens:
            yield git_folder, tokens


def legacy_push(command, workspace):
    """A single literal ref update. Resolve the exact source before running Bash."""
    from .channel_coordination import _split_shell

    segments = [(part, separator) for part, separator in _split_shell(command) if part]
    invocations = list(git_segments(command, workspace))
    if (not segments or len(invocations) != 1 or not all(
            re.match(r'^cd\s+', part) and separator == '&&' for part, separator in segments[:-1])
            or re.search(r'[&<>`$(){}\\]|\s-c\s', segments[-1][0])):
        raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'Run git push as a separate command with one literal remote branch')
    folder, tokens = invocations[0]
    if tokens[:1] != ['push'] or len(tokens) != 3:
        raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'Use git push origin <branch> or git push origin <source>:<branch>')
    remote, refspec = tokens[1:]
    source, _, destination = refspec.partition(':')
    destination = re.sub(r'^refs/heads/', '', destination or source)
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+', remote) or remote.startswith('-')
            or any(not re.fullmatch(r'[A-Za-z0-9_./-]+', ref) or ref.startswith('-') or ref.startswith('refs/')
                   for ref in (source.removeprefix('refs/heads/'), destination))
            or refspec.endswith(':') or (destination in {'HEAD', '@'})):
        raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'Push a single branch without force, deletion, or extra refs')
    return folder, remote, source, destination


def repository(folder, query):
    root = query(folder, 'rev-parse', '--show-toplevel')
    if not root:
        return None
    common = query(folder, 'rev-parse', '--path-format=absolute', '--git-common-dir')
    # Linked worktrees of a regular clone share the main checkout's Git directory.
    if common and Path(common).name == '.git':
        return str(Path(common).resolve().parent)
    return str(Path(root).resolve())


def commit_reflog(folder, query):
    listing = query(folder, 'reflog', '-n', str(MAX_RANGE + 1), '--format=%H%x09%gs', 'HEAD')
    return listing.splitlines() if listing is not None else None


def created_commits(before, after):
    """Only new reflog entries from Git's commit-producing operations count."""
    if before is None or after is None:
        return []
    if before:
        # Require continuity with the pre-command reflog. The bounded window can slide.
        overlap = next((index for index in range(len(after)) if after[index:] == before[:len(after) - index]), None)
        if overlap is None:
            return []
        after = after[:overlap]
    created = []
    for line in reversed(after):
        sha, _, action = line.partition('\t')
        if re.match(r'^(?:commit(?: \([^)]*\))?|cherry-pick|revert|am): ', action):
            created.append(sha)
    return list(dict.fromkeys(created))


def destination_id(folder, remote, query):
    url = query(folder, 'remote', 'get-url', '--push', '--all', remote)
    return hashlib.sha256(url.encode()).hexdigest() if url and '\n' not in url else None


def push_targets(command, workdir, *, strict=False):
    """[(repo_dir, remote, src, dst)] for each ``git push`` in a shell command."""
    targets = []
    for match in PUSH.finditer(command or ''):
        folder = _directory(match.group(1), workdir)
        try:
            tokens = shlex.split(match.group(2))
        except ValueError:
            raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'git push arguments are not literal') from None
        if strict and (len(tokens) != 2 or not re.fullmatch(r'[A-Za-z0-9_.-]+', tokens[0])
                       or not re.fullmatch(r'[A-Za-z0-9_./-]+:refs/heads/[A-Za-z0-9_./-]+', tokens[1])
                       or match.group(1) and re.search(r'\s-c\s', match.group(1))):
            raise ModelError('PUBLICATION_SCOPE_UNVERIFIED',
                             'Push a single explicit source to a named remote branch: git push origin HEAD:refs/heads/branch')
        positional, skip = [], False
        for token in tokens:
            if skip:
                skip = False
                continue
            if token in _VALUED:
                skip = True
                continue
            if token.startswith('-'):
                if token in {'--all', '--mirror', '--tags'}:
                    raise ModelError('PUBLICATION_SCOPE_CONFLICT',
                                     f'git push {token} publishes refs beyond this task; push the task branch explicitly')
                continue
            positional.append(token)
        remote = positional[0] if positional else (git(folder, 'config', f'branch.{git(folder, "branch", "--show-current") or ""}.remote') or 'origin')
        refspecs = positional[1:] or ['HEAD']
        for spec in refspecs:
            spec = spec.lstrip('+')
            src, _, dst = spec.partition(':')
            if not src:
                continue    # deleting a remote ref publishes no commits
            if not dst:
                dst = (git(folder, 'branch', '--show-current') or '') if src == 'HEAD' else src
            dst = re.sub(r'^refs/heads/', '', dst)
            if dst:
                targets.append((folder, remote, src, dst))
    return targets


def unpublished(folder, remote, src, dst, *, runner=None, existing_branch=False):
    """Commits the push would publish. The direct path uses the fenced Git runner."""
    query = runner or git
    candidate = query(folder, 'rev-parse', '--verify', '-q', src + '^{commit}')
    if not candidate:
        return None
    if runner:
        # Check the actual destination in the same identity that will push.
        base = remote_head(folder, remote, dst, runner)
        if base == '' and not existing_branch:
            output = runner(folder, 'ls-remote', remote, 'HEAD') or ''
            sha, _, ref = output.partition('\t')
            base = sha if ref == 'HEAD' and re.fullmatch(r'[0-9a-f]{40,64}', sha) else None
        if not base or query(folder, 'merge-base', '--is-ancestor', base, candidate) is None:
            return None
    else:
        base = (git(folder, 'rev-parse', '--verify', '-q', f'refs/remotes/{remote}/{dst}')
                or git(folder, 'rev-parse', '--verify', '-q', f'refs/remotes/{remote}/HEAD'))
        if not base:
            return None
    flags = () if runner else ('--no-merges',)
    limit = MAX_RANGE + 1 if runner else MAX_RANGE
    listing = query(folder, 'log', *flags, '--reverse', f'--max-count={limit}', '--format=%H%x09%s',
                    f'{base}..{candidate}')
    if listing is None:
        return None
    rows = [line.split('\t', 1) for line in listing.splitlines() if line.strip()]
    if len(rows) > MAX_RANGE:
        return None
    return {'candidate': candidate, 'base': base,
            'commits': [(row[0], row[1] if len(row) > 1 else '') for row in rows]}


def remote_head(folder, remote, dst, runner):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', remote) or remote.startswith('-'):
        return None
    ref = 'refs/heads/' + dst
    fetch_urls = (runner(folder, 'remote', 'get-url', '--all', remote) or '').splitlines()
    push_urls = (runner(folder, 'remote', 'get-url', '--push', '--all', remote) or '').splitlines()
    if len(fetch_urls) != 1 or fetch_urls != push_urls or not runner(folder, 'check-ref-format', '--normalize', ref):
        return None
    response = runner(folder, 'ls-remote', '--refs', remote, ref)
    if response is None or not response:
        return response
    sha, _, observed_ref = response.partition('\t')
    return sha if observed_ref == ref and re.fullmatch(r'[0-9a-f]{40,64}', sha) else None


def foreign_commits(commits, state):
    """Compatibility check for direct execution.

    ``commit_owners`` belongs to this channel, and a channel is one task: each revision is
    the person's next message about it. A commit an agent made in an earlier revision is
    therefore this task's work. Treating it as foreign refused the most common request in
    production: the agent commits and asks "push?", the person answers "commit push
    deploy", that answer opens the next revision, and the push of the agent's own commit
    was refused with no way to approve it. A commit with no recorded owner (another
    person's, or another channel's) is still foreign.
    """
    owners = state.get('commit_owners') or {}
    facts = ((state.get('task') or {}).get('facts') or {})
    canonical = [sha for sha in [facts.get('implementation_sha'), facts.get('verified_sha'), facts.get('commit_sha')]
                 + list(facts.get('published_sha') or []) if sha]
    foreign = []
    for sha, subject in commits:
        if owners.get(sha):
            continue
        if any(sha.startswith(known) or known.startswith(sha) for known in canonical):
            continue
        foreign.append({'sha': sha, 'subject': subject[:200], 'owner': 'not created by this task'})
    return foreign


def conflict_message(foreign, remote, dst, decision=None):
    listed = '; '.join(f"{commit['sha']} ({commit['owner']})" for commit in foreign)
    message = f'Push to {remote}/{dst} would publish unauthorized commits: {listed}.'
    if decision:
        resolution = decision.get('answer', decision['status'])
        return f"{message} Publication decision {decision['id']}: {resolution}."
    return f"{message} Publish a branch containing only this task's commits."
