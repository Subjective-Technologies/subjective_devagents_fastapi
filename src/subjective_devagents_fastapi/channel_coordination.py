"""Ephemeral binding from a DevAgents turn to the authoritative chat journal.

Bearer credentials stay in memory. No model-supplied URL/actor/instance is trusted.
Coordination loss fails closed before executing another tool.
"""
from __future__ import annotations
import hashlib
import logging
import json
import os
import posixpath
import re
import shlex
import socket
import subprocess
from pathlib import Path
import threading
import tempfile
import time
import uuid
import httpx
from .language_models.contracts import ModelError

log = logging.getLogger(__name__)

_READ_COMMANDS = {
    'pwd', 'ls', 'cat', 'head', 'tail', 'wc', 'whoami', 'date', 'true', 'false', 'echo', 'printf',
    'which', 'type', 'file', 'stat', 'test', 'rg', 'grep', 'find', 'du', 'df', 'uname', 'id',
    'nl',
    # Pure stdout filters and inspectors. Each writes a file only by redirect, which
    # _writes_by_redirect already classifies as WRITE. Left UNKNOWN, they made ordinary
    # investigation ask for a write lease it did not need (2026-11-22, three Bash calls
    # refused WRITE_LEASE_REQUIRED / LEASE_SCOPE_MISMATCH inside a turn that completed).
    'awk', 'cut', 'tr', 'uniq', 'comm', 'join', 'paste', 'fold', 'column', 'tac', 'rev', 'expr',
    'diff', 'cmp', 'basename', 'dirname', 'realpath', 'readlink', 'seq', 'jq', 'xxd', 'od',
    'strings', 'tree', 'ps', 'hostname', 'base64', 'sha1sum', 'sha256sum', 'md5sum', 'cksum',
}
# curl flags that write a local file, and ones that send a body (a remote mutation).
_CURL_WRITES = {'-o', '--output', '-O', '--remote-name', '--remote-name-all', '--create-dirs',
                '--output-dir', '-D', '--dump-header', '--trace', '--trace-ascii', '-c',
                '--cookie-jar', '-J', '--remote-header-name', '--etag-save', '--xattr',
                '-T', '--upload-file', '-K', '--config'}
_CURL_SENDS = {'-d', '--data', '--data-raw', '--data-binary', '--data-urlencode', '--json',
               '-F', '--form', '--form-string'}
_ASSIGNMENT = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*=')
# env/npm flags that consume the next argv. Leaving them in the positional list
# would classify the directory (or the variable name) as the command.
_ENV_VALUED = {'-u', '--unset', '-C', '--chdir', '-S', '--split-string'}
_NPM_VALUED = {'--prefix', '--userconfig', '--cache', '--registry', '-C', '--package', '-p', '--call', '-c'}
_WRITE_COMMANDS = {
    'rm', 'mv', 'cp', 'mkdir', 'rmdir', 'touch', 'chmod', 'chown', 'tee', 'truncate', 'dd', 'install',
    'ln', 'unlink',
}
_GIT_READ = {'status', 'diff', 'log', 'show', 'rev-parse', 'branch', 'remote', 'ls-files', 'describe', 'blame', 'shortlog',
             'cat-file', 'ls-tree', 'rev-list', 'grep', 'for-each-ref', 'show-ref', 'merge-base', 'name-rev',
             'symbolic-ref', 'diff-tree', 'count-objects', 'whatchanged', 'version', 'ls-remote'}
_GIT_WRITE = {'checkout', 'switch', 'commit', 'push', 'reset', 'clean', 'rebase', 'merge', 'cherry-pick', 'am', 'apply', 'stash', 'add', 'rm', 'mv', 'restore'}
_STATUS_LINE = re.compile(
    r"^\s*(?:what(?:'s| is) the status(?: of this)?|status|continue|retry|try again|"
    r"is it done|what happened|verify this|you there)\s*[?.!]*\s*$",
    re.IGNORECASE,
)


def _split_shell(command):
    """[(segment, separator after it)] split on &&, ||, ;, | and newlines outside quotes.

    A separator inside quotes is an argument: `sed -n '1,9p;20,30p' f` and `grep 'a\\|b' f`
    are one read-only command each. Splitting them used to make them UNKNOWN, so they took
    the write path and were refused (2026-11-18, TAGGY-3521). An unterminated quote yields
    one segment that shlex then rejects, which fails closed as before.
    """
    text, parts, current, quote, index = command or '', [], [], None, 0
    while index < len(text):
        char = text[index]
        if quote:
            current.append(char)
            if char == '\\' and quote == '"' and index + 1 < len(text):
                current.append(text[index + 1])
                index += 1
            elif char == quote:
                quote = None
            index += 1
            continue
        if char == '\\' and index + 1 < len(text):
            current.extend(text[index:index + 2])
            index += 2
            continue
        if char in '\'"':
            quote = char
            current.append(char)
            index += 1
            continue
        pair = text[index:index + 2]
        separator = pair if pair in {'&&', '||'} else (char if char in ';|\n' else None)
        if separator:
            parts.append((''.join(current).strip(), ';' if separator == '\n' else separator))
            current = []
            index += len(separator)
            continue
        current.append(char)
        index += 1
    parts.append((''.join(current).strip(), None))
    return parts


def _segments(command):
    parts = [piece for piece, _ in _split_shell(command) if piece]
    return parts or ['']


_HARMLESS_REDIRECT = {'/dev/null', '/dev/stdout', '/dev/stderr', '/dev/tty'}


def _writes_by_redirect(part):
    """True when a segment redirects output into a file (`> out`, `>> log`, `2>file`)."""
    quote, index = None, 0
    while index < len(part):
        char = part[index]
        if quote:
            if char == quote:
                quote = None
            index += 1
            continue
        if char in '\'"':
            quote = char
        elif char == '\\':
            index += 1
        elif char == '>':
            index += 1
            if index < len(part) and part[index] in '>|':
                index += 1
            if index < len(part) and part[index] == '&':
                index += 1                          # >&2, 2>&1: duplicates a descriptor
                continue
            rest = part[index:].lstrip()
            target = re.match(r'[^\s;&|<>]*', rest).group(0).strip('\'"')
            if target not in _HARMLESS_REDIRECT:
                return True
            continue
        index += 1
    return False


def _positional(tokens):
    args = []
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token == '--':
            args.extend(tokens[index + 1:])
            break
        if token in _NPM_VALUED:
            index += 2
            continue
        if token.startswith('--') and '=' in token:
            index += 1
            continue
        if token.startswith('-'):
            index += 1
            continue
        args.append(token)
        index += 1
    return args


def _env_command(tokens):
    """argv after env options and NAME=VALUE. Empty when env only prints the environment."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if _ASSIGNMENT.match(token):
            index += 1
            continue
        if token == '--':
            return tokens[index + 1:]
        if token in _ENV_VALUED:
            index += 2
            continue
        if token.startswith('--') and '=' in token:
            index += 1
            continue
        if token.startswith('-'):
            index += 1
            continue
        return tokens[index:]
    return []


def _literal_directory(value):
    """A directory token the guard can resolve. Shell expansions are not literal."""
    if not value or value.startswith('-'):
        return None
    if any(ch in value for ch in '$`*?[]<>|&;(){}'):
        return None
    if value.startswith('~'):
        value = os.path.expanduser(value)
        if value.startswith('~'):
            return None
    return value


def _cd_destination(tokens):
    args = tokens[1:]
    if args[:1] == ['--']:
        args = args[1:]
    if len(args) != 1:
        return None
    return _literal_directory(args[0])


def _prefix_directory(tokens):
    """Return the --prefix directory, None when absent, or False when it is not literal."""
    for index, token in enumerate(tokens):
        if token == '--':
            return None
        if token == '--prefix' and index + 1 < len(tokens):
            return _literal_directory(tokens[index + 1]) or False
        if token.startswith('--prefix='):
            return _literal_directory(token.split('=', 1)[1]) or False
    return None


def lease_roots(identity):
    """Folders a local write lease may cover: the execution workspace, plus this
    server's company clone /<company>/<company>.

    The workflow tells agents to write the company's model and code there
    (WORKFLOW_V2_PATHS vm_root). Without it they copy the clone under the
    workspace and the real file stays untouched. The company comes from this
    server's own configuration, never from the agent.
    """
    roots = [Path(identity.workspace).resolve()]
    from . import architecture_file, auth
    company = architecture_file.company_root(auth.expected_company_name())
    # Only a clone that exists on this server: the platform server has no /<company>/<company>,
    # and naming a missing folder sent agents looking for it.
    if company is not None and company.is_dir():
        company = company.resolve()
        if company not in roots and company != Path('/'):
            roots.append(company)
    return roots


# Least time between two activity pings from the background sender.
ACTIVITY_MIN_GAP = float(os.environ.get('COORDINATION_ACTIVITY_MIN_GAP', '5'))


def _inside(path, roots):
    return any(path == root or path.is_relative_to(root) for root in roots)


_VARIABLE = re.compile(r'\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))')


def _expand(value, known):
    """``value`` with variables from ``known`` substituted, or None when it stays non-literal."""
    if not value:
        return value
    expanded = _VARIABLE.sub(lambda match: known.get(match.group(1) or match.group(2)) or match.group(0), value)
    return None if re.search(r'[$`]', expanded) else expanded


def bash_workdir(command, workspace):
    """Directory a Bash command runs in.

    A leading ``cd <dir>`` (including ``cd a && cd b``) or ``--prefix <dir>`` selects
    it. Otherwise the command runs at the workspace root. A non-literal cd or prefix
    fails closed: ``cd $HOME && rm`` must not inherit a workspace lease.
    """
    root = Path(workspace).resolve()
    current = root
    known = {}
    for part, separator in _split_shell(command):
        if not part:
            continue
        try:
            tokens = shlex.split(part, posix=True)
        except ValueError:
            raise ModelError('LEASE_SCOPE_MISMATCH', 'Shell working directory is not a literal path') from None
        if tokens[:1] == ['export'] and len(tokens) > 1 and all(_ASSIGNMENT.match(token) for token in tokens[1:]):
            tokens = tokens[1:]
        if tokens and all(_ASSIGNMENT.match(token) for token in tokens) and separator in {'&&', ';', None}:
            # `W=/subjective/x && cd "$W"`: a variable set to a literal path earlier in the
            # same command is that path (2026-12-13: such commands were refused as non-literal).
            for token in tokens:
                name, value = token.split('=', 1)
                known[name] = _expand(value, known)
            continue
        while tokens and _ASSIGNMENT.match(tokens[0]):
            del tokens[0]
        if not tokens:
            continue
        tokens = [_expand(token, known) or token for token in tokens]
        if tokens[0] == 'cd':
            # `|` and `||` do not leave the following command in that directory.
            if separator not in {'&&', ';', None}:
                raise ModelError('LEASE_SCOPE_MISMATCH', 'Shell working directory is not a literal path')
            dest = _cd_destination(tokens)
            if not dest:
                raise ModelError('LEASE_SCOPE_MISMATCH', 'Shell working directory is not a literal path')
            path = Path(dest)
            current = (path if path.is_absolute() else current / path).resolve()
            continue
        prefix = _prefix_directory(tokens)
        if prefix is False:
            raise ModelError('LEASE_SCOPE_MISMATCH', 'Shell working directory is not a literal path')
        if prefix:
            path = Path(prefix)
            current = (path if path.is_absolute() else current / path).resolve()
        return str(current)
    return str(current)


def _curl_effect(args):
    """curl reads unless it writes a local file, uploads, or sends a mutating request.

    `curl -s http://127.0.0.1:8317/v1/models` inspects a service; it is not a workspace
    mutation and must not need a write lease. Anything that could put bytes on disk or
    change remote state stays WRITE/UNKNOWN.
    """
    index = 0
    while index < len(args):
        token = args[index]
        head = token.split('=', 1)[0]
        if head in _CURL_WRITES:
            return 'WRITE'
        if head in _CURL_SENDS:
            return 'UNKNOWN'
        if re.fullmatch(r'-[A-Za-z]{2,}', token) and set(token[1:]) & set('oODTJKc'):
            return 'WRITE'          # bundled short flags, e.g. -sO
        if head in {'-X', '--request'}:
            method = (token.split('=', 1)[1] if '=' in token
                      else (args[index + 1] if index + 1 < len(args) else ''))
            if method.upper() not in {'GET', 'HEAD'}:
                return 'UNKNOWN'
            index += 1 if '=' in token else 2
            continue
        index += 1
    return 'READ_ONLY'


# xargs options that take a value as the next token (`-n 1`, `-I {}`), and find actions
# that change files or run another command.
_XARGS_VALUED = {'-n', '-I', '-L', '-P', '-d', '-s', '-E', '-e', '-a', '--arg-file', '--delimiter',
                 '--max-args', '--max-lines', '--max-procs', '--max-chars', '--eof', '--replace'}
_FIND_EXEC = {'-exec', '-execdir', '-ok', '-okdir'}
_FIND_WRITES = {'-delete', '-fprint', '-fprint0', '-fprintf', '-fls'}


def _xargs_command(tokens):
    """argv xargs runs, after its options. Empty: xargs runs echo."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == '--':
            return tokens[index + 1:]
        if token in _XARGS_VALUED:
            index += 2
            continue
        if token.startswith('-'):
            index += 1
            continue
        return tokens[index:]
    return []


def _find_effect(tokens):
    """find reads, unless it deletes, prints into a file, or -exec runs a command that writes."""
    effect = 'READ_ONLY'
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _FIND_WRITES:
            return 'WRITE'
        if token in _FIND_EXEC:
            end = index + 1
            while end < len(tokens) and tokens[end] not in {';', '+'}:
                end += 1
            inner = _segment_effect(' '.join(shlex.quote(item) for item in tokens[index + 1:end]))
            if inner == 'WRITE':
                return 'WRITE'
            if inner == 'UNKNOWN':
                effect = 'UNKNOWN'
            index = end + 1
            continue
        index += 1
    return effect


def _segment_effect(part):
    if _writes_by_redirect(part):
        return 'WRITE'
    try:
        tokens = shlex.split(part, posix=True)
    except ValueError:
        return 'UNKNOWN'
    # FOO=bar cmd runs cmd. The assignment itself writes nothing.
    while tokens and _ASSIGNMENT.match(tokens[0]):
        del tokens[0]
    if not tokens:
        return 'READ_ONLY'
    base = tokens[0].rsplit('/', 1)[-1]
    if base in {'pytest', 'py.test'} or (re.fullmatch(r'python(?:[0-9]+(?:\.[0-9]+)*)?', base) and tokens[1:3] == ['-m', 'pytest']):
        return 'READ_ONLY'
    if base in {'sudo', 'command', 'time', 'nohup'} and len(tokens) > 1:
        return _segment_effect(' '.join(shlex.quote(token) for token in tokens[1:]))
    # `env rm` must be classified as rm. Bare env/printenv only print.
    if base == 'env':
        tail = _env_command(tokens[1:])
        if not tail:
            return 'READ_ONLY'
        return _segment_effect(' '.join(shlex.quote(token) for token in tail))
    if base == 'printenv':
        return 'READ_ONLY'
    # `find ... | xargs grep -l x` searches. xargs runs its command, so classify that
    # command. Left UNKNOWN, every such search was refused LEDGER_PLAN_REQUIRED before a
    # plan existed (TAGGY-3557, 2026-12-10: the same searches retried 19 times each).
    if base == 'xargs':
        tail = _xargs_command(tokens[1:])
        if not tail:
            return 'READ_ONLY'
        return _segment_effect(' '.join(shlex.quote(token) for token in tail))
    if base == 'find':
        return _find_effect(tokens[1:])
    if base == 'cd':
        return 'READ_ONLY'
    if base == 'git':
        sub = next((token for token in tokens[1:] if not token.startswith('-')), '')
        if sub in _GIT_WRITE:
            return 'WRITE'
        if sub in _GIT_READ:
            return 'READ_ONLY'
        return 'UNKNOWN'
    if base in {'npm', 'pnpm', 'yarn'}:
        args = _positional(tokens)
        # `npm run build` writes dist/. `npm test` / `npm ls` do not.
        if args[:2] == ['run', 'build']:
            return 'WRITE'
        if args[:1] == ['test'] or args[:2] == ['run', 'test'] or args[:1] in (['ls'], ['list']):
            return 'READ_ONLY'
        if 'test' in tokens[1:3]:
            return 'READ_ONLY'
        return 'UNKNOWN'
    if base == 'npx':
        if _positional(tokens)[:2] == ['vitest', 'run']:
            return 'READ_ONLY'
        return 'UNKNOWN'
    if base == 'node' and tokens[1:] and set(tokens[1:]) <= {'--version', '-v'}:
        return 'READ_ONLY'
    if base == 'sed':
        return 'WRITE' if '-i' in tokens or any(token.startswith('--in-place') for token in tokens) else 'READ_ONLY'
    if base == 'curl':
        return _curl_effect(tokens[1:])
    if base == 'sort':
        return 'WRITE' if any(token.split('=', 1)[0] in {'-o', '--output'} for token in tokens[1:]) else 'READ_ONLY'
    if base in _WRITE_COMMANDS:
        return 'WRITE'
    if base in _READ_COMMANDS:
        return 'READ_ONLY'
    return 'UNKNOWN'


def shell_effect(command):
    """READ_ONLY, WRITE, or UNKNOWN. A read-only command does not need a write lease."""
    effects = [_segment_effect(part) for part in _segments(command)]
    if any(item == 'WRITE' for item in effects):
        return 'WRITE'
    if any(item == 'UNKNOWN' for item in effects):
        return 'UNKNOWN'
    return 'READ_ONLY'


def is_status_chatter(question):
    return bool(_STATUS_LINE.match(str(question or '').strip()))


def concrete_user_decision(text):
    """A user decision needs an explicit id and a question that is not status chatter."""
    raw = text or ''
    question = raw.split('NEEDS INPUT:', 1)[-1].strip() if 'NEEDS INPUT:' in raw else raw.strip()
    if is_status_chatter(question) or is_status_chatter(raw):
        return False
    if not re.search(r'(?i)\bdecision[_ -]?id\b\s*[:=]\s*[A-Za-z0-9_-]{3,}', raw):
        return False
    return bool(question)

def _seconds(name, default):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return float(default)
    return value if value >= 0 else float(default)


# How long a running turn tolerates an unreachable journal before it stops. A Chat API
# redeploy restarts its container; 30 seconds killed every running agent on every deploy,
# and 240 s still did: on 2026-12-12 the 18:21 UTC deploy kept the journal away for more
# than 4 minutes and two Coders failed with coordination_unavailable. The journal counts a
# worker's heartbeat silence from its own start (coordination.PROCESS_STARTED), so a worker
# that waited out the restart is still alive when the journal comes back.
UNREACHABLE_GRACE = _seconds('COORDINATION_UNREACHABLE_GRACE', 600)
# Pause between checks while a write waits for the journal to come back.
OUTAGE_RETRY = _seconds('COORDINATION_OUTAGE_RETRY', 10)
# Bounded exponential backoff for one coordination request (seconds between tries).
CALL_BACKOFF = tuple(float(x) for x in os.environ.get('COORDINATION_CALL_BACKOFF', '1,2,4,8').split(',') if x.strip())
# One coordination request's HTTP deadline. A cold journal (container start plus Litestream
# restore) can take longer than a warm one, and the retry above covers the rest.
CALL_TIMEOUT = _seconds('COORDINATION_CALL_TIMEOUT', 12)
# Liveness pings tolerate outages through UNREACHABLE_GRACE instead of blocking a tool loop.
_NO_RETRY = {'touch', 'heartbeat'}
_STATS_LOCK = threading.Lock()
REVOCATION_POLL = max(1.0, float(os.environ.get('COORDINATION_REVOCATION_POLL', '10') or 10))
# Bytes of journal state a worker sees (system prompt and snapshot tool), whatever the channel's age.
CONTEXT_STATE_LIMIT = int(os.environ.get('COORDINATION_CONTEXT_STATE_LIMIT', '8000'))
TOOL_OPERATIONS = {'task', 'recover_task_lease', 'recover', 'reissue', 'adopt_worktree', 'blocker', 'snapshot', 'acquire', 'release', 'fact', 'decision', 'discovery',
                   'capability', 'route', 'privilege', 'review', 'gate', 'worktree'}
CONTROL_TOOL = {'type': 'function', 'function': {
    'name': 'Coordination',
    'description': ('Read/update authoritative channel state. Operations: snapshot; acquire '
        '(repository absolute, paths literal relative directories/files, mode read/write); release '
        '(lease_id); fact (id,kind,repository,value,source,ttl,expected_revision when replacing); '
        'decision (id,category,question,scope,blocking_tasks); discovery (id,result,credential_sources_checked,'
        'specialists_consulted); capability (capability,status,target,source); review '
        '(id,repository,sha,artifact_fact_id,test_revision,verdict); gate (id,kind,result,metadata); '
        'worktree (path,lease_id,base_sha,branch,state,dirty,pushed). '
        'Before Write/Edit acquire a covering write lease. Read-only shell (pwd, ls, git status, git log, '
        'cat, grep, sed -n, wc, sort, awk, jq, diff, curl without -o/-O/-d, npm test, '
        'npm ls, node --version, npx vitest run) needs no write lease. A leading cd or VAR=value/env prefix '
        'does not itself write. npm run build and other mutating or unknown shell need a write lease covering '
        'the command directory (leading cd or --prefix), not the whole workspace and not the filesystem root. '
        'Release after reconciling worktrees. '
        'Never submit credentials. Security decisions require explicit IDs; agents cannot resolve them.'),
    'parameters': {'type': 'object', 'properties': {'operation': {'type': 'string'},
        'data': {'type': 'object'}}, 'required': ['operation', 'data']}}}


def unavailable(message, *, status=None, reason='unknown', code='coordination_unavailable'):
    """A coordination failure that records its HTTP status and a stable, safe reason.

    `_call_once` used to collapse a 503, a read timeout, a redirect and a non-JSON body
    into one bare `coordination_unavailable`, so the journal showed no status code and no
    reason and a recovered blip was unattributable. Nothing from the response itself is
    carried here: only the status line and a fixed vocabulary.
    """
    error = ModelError(code, message)
    error.transport = {'status': status, 'reason': reason}
    return error


def transport_status(error):
    return getattr(error, 'transport', {}).get('status')


def transport_reason(error):
    return getattr(error, 'transport', {}).get('reason') or 'unknown'


class ChannelSession:
    def __init__(self, binding, actor, authorization, *, client=None):
        if not isinstance(binding, dict):
            raise ModelError('invalid_coordination', 'A channel dispatch binding is required')
        self.binding = {k: binding.get(k) for k in ('channel_id', 'dispatch_id', 'instance_id', 'workflow_id')}
        if any(not isinstance(v, str) or not v or len(v) > 256 or '/' in v for v in self.binding.values()):
            raise ModelError('invalid_coordination', 'Invalid channel dispatch identity')
        self.actor, self._authorization, self._client = actor, authorization, client
        self.runtime = ''
        self.lease_id = None
        # Leases this instance gave back (or is giving back) itself: a heartbeat that was
        # already on its way when the release landed is answered LEASE_RECOVERY_REQUIRED, and
        # that is not the channel taking the lease away.
        self.released = set()
        # Write leases this instance holds: id -> canonical paths (logical and physical).
        self.held = {}
        self.lease_events = []
        # ApiAgent turns this on for an authorized workspace-write Coder. guard() itself
        # still refuses a mutation that has no covering lease (WRITE_LEASE_REQUIRED).
        self.auto_acquire = False
        self.last_check = 0.0
        self.revocation = None
        self._unreachable_since = None
        self.identity = None
        self.closed = False
        self.blocked = False
        # Set once this dispatch reached a terminal outcome here (SCOPING_LIMIT): from then on
        # it executes nothing. Only finish() still reports, and the journal fences it too.
        self.terminal = None
        self.privilege = None
        self._state = None
        self.tool_capabilities = set()
        self.delegation = None
        # True only for a server job: the Chat API holds its execution envelope and starts a
        # successor after a context handoff. A page-sent turn has no envelope and no successor.
        self.successor_available = False
        self.scheduler = None
        # The chat's settings for its strategy (from the execution envelope); {} when none.
        self.scheduler_parameters = {}
        self.security_policy = ''
        self.direct_checks = []
        self.direct_commits = []
        self.direct_pushes = []
        self._direct_push_targets = []
        # (name, build_url, commit_field, sha) for pushes to a branch the repository says CI deploys.
        self.direct_deploys = []
        self.publication_command = None
        self.publication_target = None
        self.publication_results = []
        self.publication_problem = None
        # What the person must confirm before the task counts as done (ledger_v1); '' when nothing.
        self.acceptance_pending = ''
        self._commit_observations = {}
        self._pending_commits = []
        self.scheduler_assignment = None
        self.pending_user_decision = None
        self.completion_store = None
        self.fence_root = None
        self.pending_start = None
        self.start_acknowledged = False
        self.heartbeat_interval = max(1.0, float(os.environ.get('COORDINATION_HEARTBEAT_INTERVAL', '15')))
        # Verify profile: a read-only runtime that may run tests, type checks and builds.
        self.verification = False
        self.runtime_profile = None
        self._last_touch = 0.0
        self._usage_pending = {}
        # True once this runtime is stopping (LanguageModel.close sets it). Shutdown is the
        # one case where an unreachable journal is not a verdict on the task: retries end,
        # a lease loss is reported as service_restarted, and finish() persists locally.
        self.stopping = lambda: False

    def __repr__(self):
        return f'ChannelSession(channel={self.binding["channel_id"]!r}, instance={self.binding["instance_id"]!r})'

    def call(self, op, **data):
        """One journal operation; transient outages are retried with bounded backoff.

        While the runtime is stopping there is no retry at all: CALL_BACKOFF (1,2,4,8) on a
        finish spent the unit's whole 30 s stop timeout and the process was SIGKILLed before
        it could record the outcome.
        """
        # Every journal call is a synchronous round trip to the Chat API; the turn's Timing
        # line reports their count and time so that overhead is visible (TAGGY-3575).
        stats = self.__dict__.setdefault('call_stats', {})
        began = time.monotonic()
        try:
            return self._call_with_retry(op, **data)
        finally:
            with _STATS_LOCK:   # the activity sender calls from its own thread
                entry = stats.setdefault(op, [0, 0.0])
                entry[0] += 1
                entry[1] += time.monotonic() - began

    def _call_with_retry(self, op, **data):
        delays = () if op in _NO_RETRY or self._is_stopping() else CALL_BACKOFF
        for attempt in range(len(delays) + 1):
            try:
                result = self._call_once(op, **data)
            except ModelError as error:
                if error.code != 'coordination_unavailable':
                    raise
                if transport_reason(error) == 'callback_url_unset':
                    # Configuration, not an outage: backing off 1+2+4+8 s cannot make an
                    # unset environment variable appear.
                    log.error('Coordination callback URL is not configured; op=%s channel=%s',
                              op, self.binding['channel_id'])
                    raise
                # Every failed attempt says what actually happened. Without the status and a
                # stable reason the journal only showed "Coordination unavailable", so a
                # recovered blip could not be told from a real outage (2026-11-22,
                # op=snapshot on conv_5995bbc1). Status and reason only: never a token, a
                # header or a response body.
                last = attempt >= len(delays)
                log.warning('Coordination unavailable; %s op=%s attempt=%d channel=%s status=%s reason=%s',
                            'giving up' if last else 'retrying', op, attempt + 1,
                            self.binding['channel_id'], transport_status(error), transport_reason(error))
                if last:
                    raise
                time.sleep(delays[attempt])
            else:
                if attempt:
                    # A retry that worked is not a failed request: say so, so the turn's own
                    # warnings cannot be read as the reason a Claude answer failed.
                    log.info('Coordination recovered op=%s attempts=%d channel=%s',
                             op, attempt + 1, self.binding['channel_id'])
                return result

    def _is_stopping(self):
        try:
            return bool(self.stopping())
        except Exception:  # noqa: BLE001 - a broken predicate must not stop coordination
            return False

    def _call_once(self, op, **data):
        body = {**data, 'op': op, 'actor_id': self.actor,
                'dispatch_id': self.binding['dispatch_id'], 'instance_id': self.binding['instance_id']}
        if 'lease_id' not in body and self.lease_id:
            body['lease_id'] = self.lease_id
        if self._client:
            result = self._client(body)
        else:
            base = os.environ.get('SUBJECTIVE_CHAT_COORDINATION_URL',
                'https://dashboard.subjectivetechnologies.com/api/chat-proxy').rstrip('/')
            route = '/chat/conversations/' + self.binding['channel_id'] + '/coordination'
            if self.delegation:
                base = os.environ.get('COORDINATION_CALLBACK_URL', '').rstrip('/')
                if not base:
                    raise unavailable('Runtime callback URL is not configured', reason='callback_url_unset')
                route = '/internal/collaboration/' + self.binding['channel_id'] + '/coordination'
            try:
                with httpx.Client(timeout=CALL_TIMEOUT, follow_redirects=False, trust_env=False) as client:
                    response = client.post(base + route, headers=self._headers(), json=body)
            except httpx.HTTPError as error:
                # The class name says timeout/connect/read without quoting a URL or a body.
                raise unavailable('Channel coordination is unavailable',
                                  reason='transport_' + type(error).__name__) from None
            if response.status_code >= 500 or response.status_code == 429:
                # Container restarting, Worker warming up, issuer overloaded: transient.
                raise unavailable('Channel coordination is temporarily unavailable',
                                  status=response.status_code, reason='http_status')
            try:
                payload = response.json()
                if not isinstance(payload, dict):
                    raise TypeError('coordination payload must be an object')
            except (ValueError, TypeError):
                # A 2xx that is not the journal's envelope (gateway error page, redirect body)
                # used to be indistinguishable from a dropped connection.
                raise unavailable('Channel coordination returned an unreadable response',
                                  status=response.status_code, reason='invalid_body') from None
            if response.status_code != 200 or not payload.get('ok'):
                error = payload.get('error')
                code = error.get('code', 'coordination_unavailable') if isinstance(error, dict) else 'coordination_unavailable'
                raise unavailable('Channel coordination rejected operation', status=response.status_code,
                                  reason='rejected', code=code)
            if 'data' not in payload:
                raise unavailable('Channel coordination returned no data', status=response.status_code,
                                  reason='missing_data')
            result = payload['data']
        self._state = result.get('state', self._state)
        if result.get('code') in {'LEASE_CONFLICT', 'WORKFLOW_VERSION_CONFLICT', 'WORKFLOW_VERSION_MISMATCH'}:
            raise ModelError(result['code'], json.dumps({k: v for k, v in result.items() if k != 'state'}))
        return result

    def _headers(self):
        if self.delegation:
            token = os.environ.get('SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN', '')
            if not token:
                raise ModelError('coordination_unavailable', 'Existing workflow service identity is unavailable')
            return {'X-Workflow-Service-Token': token}
        return {'Authorization': self._authorization}

    def authorize_service_callbacks(self, company):
        """Bind this caller-approved dispatch to the installed runtime before its login expires."""
        if not company or company != os.environ.get('COORDINATION_COMPANY_ID'):
            return
        base = os.environ.get('COORDINATION_CALLBACK_URL', '').rstrip('/')
        token = os.environ.get('SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN', '')
        if not base or not token:
            raise ModelError('coordination_unavailable', 'Existing runtime service authentication is unavailable')
        try:
            with httpx.Client(timeout=15, follow_redirects=False, trust_env=False) as client:
                response = client.post(base + '/internal/collaboration/' + self.binding['channel_id'] + '/admit',
                    headers={'Authorization': self._authorization, 'X-Workflow-Service-Token': token}, json={**self.binding, 'agent_id': self.actor})
            payload = response.json()
            if response.status_code != 200 or not payload.get('ok'):
                error = payload.get('error', {})
                raise ModelError(error.get('code', 'runtime_admission_denied') if isinstance(error, dict) else 'runtime_admission_denied',
                                 'Runtime callback admission was rejected')
            approved = payload['data']
            if (any(approved['binding'].get(key) != value for key, value in self.binding.items())
                    or approved['binding'].get('agent_id') != self.actor or not approved.get('owner_id')):
                raise ModelError('runtime_scope_mismatch', 'Runtime admission differs from requested dispatch')
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise ModelError('coordination_unavailable', 'Runtime callback admission is unavailable') from None
        self.delegation = {**self.binding, 'owner_id': approved['owner_id']}
        self._authorization = ''

    def defer_start(self, identity, version, agent_role=None):
        self.pending_start = (identity, version, agent_role)

    def worker_started(self):
        if self.pending_start:
            args, self.pending_start = self.pending_start, None
            try:
                self.start(*args)
            except ModelError as error:
                if not self.start_acknowledged and error.code in {
                    'DISPATCH_SUPPRESSED', 'EXECUTION_ACTIVE', 'INSTANCE_MISMATCH', 'INSTANCE_NOT_RUNNING',
                    'DISPATCH_NOT_RUNNING', 'STALE_ASSIGNMENT', 'workflow_identity_conflict', 'coordination_unavailable',
                }:
                    # A losing/uncertain admission owns no execution to finish. In
                    # particular it must never terminate another worker's live row.
                    self.closed = True
                    self.delegation = None
                    self._authorization = ''
                raise

    def mark_terminal(self, reason):
        """No model request, tool, heartbeat or "next step" after this. Idempotent."""
        if not self.terminal:
            self.terminal = str(reason)
            log.info('Dispatch terminal channel=%s dispatch=%s reason=%s',
                     self.binding['channel_id'], self.binding['dispatch_id'], self.terminal)

    def can_execute(self):
        return not self.closed and not self.terminal

    def activity(self, tool=None, *, phase=None, detail=None, call_id=None, usage=None):
        if not self.can_execute():
            if isinstance(usage, dict) and isinstance(usage.get('id'), str):
                self._usage_pending[usage['id']] = usage   # still billed with the finish receipt
            return
        if isinstance(usage, dict) and isinstance(usage.get('id'), str):
            self._usage_pending[usage['id']] = usage
        phase = phase or ('working' if tool else None)
        if phase:
            self._phase = phase
        sender = getattr(self, '_sender', None)
        if sender is not None:
            # What the background sender met on an earlier ping stops the turn here, as a
            # synchronous ping would have (a revoked identity, an outage past the grace).
            error, self._sender_error = self._sender_error, None
            if error is not None:
                raise error
        now = time.monotonic()
        if tool or phase or usage or now - self._last_touch >= self.heartbeat_interval:
            from .activity_preview import safe_tool_detail
            payload = {'tool': tool} if tool else {}
            if phase in {'model', 'tool', 'working'}:
                payload['progress_phase'] = phase
            if detail is not None:
                payload['tool_detail'] = safe_tool_detail(detail, command=tool == 'Bash')
            if isinstance(call_id, str):
                payload['tool_call_id'] = call_id[:128]
            self._last_touch = now
            if sender is not None:
                # Queue distinct tool/model activities (TAGGY-3602). Rate-limit in _send_loop
                # still keeps the journal from flooding; overwriting dropped most LLM steps.
                self._enqueue_activity(payload)
                self._sender_wake.set()
                return
            self._send_touch(payload)

    def _send_touch(self, payload):
        """One progress ping with the oldest unbilled usage receipt. Raises only what stops a turn."""
        now = time.monotonic()
        try:
            pending = next(iter(self._usage_pending.values()), None)
            if pending:
                payload = {**payload, 'model_usage': pending}
            self.call('touch', **payload)
            if pending and self._usage_pending.get(pending['id']) == pending:
                self._usage_pending.pop(pending['id'], None)
        except ModelError as error:
            if error.code != 'coordination_unavailable':
                raise
            self._unreachable_since = self._unreachable_since or now
            if now - self._unreachable_since >= UNREACHABLE_GRACE:
                raise
            # Observation can continue briefly; guard() still fences every write.
            return
        self._unreachable_since = None

    def start_activity_sender(self):
        """Send progress pings from a background thread, so the agent never waits for one.

        Each ping was a synchronous journal round trip on the agent's own thread: about 2 s, a
        few per model call and tool call, half of every turn (2026-12-12: 371 pings, 12 minutes
        of a 27-minute turn; turns ran into the 30-minute context handoff). Writes stay fenced
        by guard() on the agent's thread; only progress and usage receipts move here."""
        if getattr(self, '_sender', None) is not None:
            return
        self._sender_lock = threading.Lock()  # TAGGY-3602: agent enqueue vs sender dequeue
        self._sender_queue = []
        self._sender_error = None
        self._sender_stop = False
        self._sender_wake = threading.Event()
        self._sender = threading.Thread(target=self._send_loop, name='coordination-activity', daemon=True)
        self._sender.start()

    def _activity_key(self, payload):
        """Identity used to coalesce updates to the same tool call or model receipt."""
        call_id = payload.get('tool_call_id')
        if isinstance(call_id, str) and call_id:
            return ('tool', call_id)
        usage = payload.get('model_usage')
        if isinstance(usage, dict) and isinstance(usage.get('id'), str):
            return ('model', usage['id'])
        return None

    def _enqueue_activity(self, payload):
        """Append a distinct activity; replace only updates to the same tool/model identity."""
        if getattr(self, '_sender_lock', None) is None:
            self._sender_lock = threading.Lock()
        with self._sender_lock:
            queue = getattr(self, '_sender_queue', None)
            if queue is None:
                self._sender_queue = queue = []
            key = self._activity_key(payload)
            if key is not None:
                for index in range(len(queue) - 1, -1, -1):
                    if self._activity_key(queue[index]) == key:
                        queue[index] = {**queue[index], **payload}
                        return
            elif queue and self._activity_key(queue[-1]) is None:
                # Pure progress/heartbeat pings still coalesce (latest wins) so the journal
                # is not flooded by phase-only updates between distinct tool/model steps.
                queue[-1] = payload
                return
            queue.append(payload)

    def stop_activity_sender(self, timeout=5.0):
        """Stop the sender before finish(): no ping may follow the outcome. Usage receipts that
        were not sent travel with the finish receipt (completion_payload).

        After the background thread exits, flush any remaining queued tool/model steps so
        Working Details still shows the full LLM sequence for the turn."""
        sender = getattr(self, '_sender', None)
        if sender is None:
            return
        self._sender_stop = True
        self._sender_wake.set()
        sender.join(timeout)
        self._sender = None
        self._flush_activity_queue()
        if getattr(self, '_sender_lock', None) is None:
            self._sender_queue = []
        else:
            with self._sender_lock:
                self._sender_queue = []

    def _flush_activity_queue(self):
        """Send every remaining queued activity on the calling thread (no rate gap)."""
        if getattr(self, '_sender_lock', None) is None:
            self._sender_lock = threading.Lock()
        while self.can_execute():
            with self._sender_lock:
                queue = getattr(self, '_sender_queue', None) or []
                if not queue:
                    return
                payload = queue.pop(0)
            try:
                self._send_touch(payload)
            except ModelError as error:
                self._sender_error = error
                return
            except Exception:  # noqa: BLE001 - a progress ping never kills the runtime
                log.exception('Coordination activity flush failed channel=%s', self.binding['channel_id'])
                return

    def _send_loop(self):
        while not self._sender_stop:
            self._sender_wake.wait(min(1.0, self._poll_interval()))
            self._sender_wake.clear()
            while not self._sender_stop and self.can_execute():
                # Space journal writes by ACTIVITY_MIN_GAP, but drain every distinct
                # tool/model activity so Working Details shows the full LLM sequence.
                deadline = getattr(self, '_sent_at', 0.0) + ACTIVITY_MIN_GAP
                while not self._sender_stop and time.monotonic() < deadline:
                    time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
                if self._sender_stop:
                    break
                if getattr(self, '_sender_lock', None) is None:
                    self._sender_lock = threading.Lock()
                with self._sender_lock:
                    queue = getattr(self, '_sender_queue', None) or []
                    payload = queue.pop(0) if queue else None
                if payload is None:
                    break
                self._sent_at = time.monotonic()
                try:
                    self._send_touch(payload)
                    if not self.lease_id:
                        self.last_check = time.monotonic()   # that touch was the liveness poll
                except ModelError as error:
                    self._sender_error = error
                except Exception:  # noqa: BLE001 - a progress ping never kills the runtime
                    log.exception('Coordination activity ping failed channel=%s', self.binding['channel_id'])
            # The lease heartbeat that revoked() made on the agent's thread every 2 s during a
            # command: 236 of them in one turn, each waited for (2026-12-12).
            if (not self._sender_stop and self.can_execute() and self.revocation is None
                    and time.monotonic() - self.last_check >= self._poll_interval()):
                try:
                    self._poll_revocation()
                except Exception:  # noqa: BLE001 - a liveness poll never kills the runtime
                    log.exception('Coordination liveness poll failed channel=%s', self.binding['channel_id'])

    def start(self, identity, version, agent_role=None):
        self.identity = identity
        self.runtime = identity.id
        self.version, self.agent_role = version, agent_role or self.actor
        snapshot = self.call('snapshot')['state']
        if not snapshot.get('enabled'):
            raise ModelError('coordination_disabled', 'Channel coordination is disabled')
        if snapshot['workflow_id'] != self.binding['workflow_id']:
            raise ModelError('workflow_identity_conflict', 'Channel workflow identity changed')
        workspace = {}
        if self.delegation:
            directory = Path(identity.workspace).resolve()
            stat = directory.stat()
            workspace = {'workspace_identity': {'host': socket.gethostname(), 'path': str(directory),
                                                'directory_id': f'{stat.st_dev}:{stat.st_ino}'}}
        # One id for this start and its automatic retries: when the first reply is lost (a read
        # timeout), the journal answers the retry with the same start instead of refusing it.
        attempt = getattr(self, '_start_attempt', None) or uuid.uuid4().hex
        self._start_attempt = attempt
        started = self.call('start', workflow_version=version, runtime=identity.id, agent_role=agent_role or self.actor,
                            start_attempt=attempt,
                            heartbeat_interval=self.heartbeat_interval, **workspace,
                            **({'runtime_model': {'provider': identity.provider, 'model': identity.model}}
                               if self.direct_execution else {}),
                            **(getattr(self, 'workflow_meta', None) or {}),
                            **({'runtime_profile': self.runtime_profile} if self.runtime_profile else {}))
        self.start_acknowledged = True
        if started.get('dispatch'):
            # A late delivery can atomically adopt an unclaimed successor; bind all later calls to it.
            self.binding.update(dispatch_id=started['dispatch']['id'], instance_id=started['dispatch']['instance_id'])
            if self.delegation:
                self.delegation.update(dispatch_id=self.binding['dispatch_id'], instance_id=self.binding['instance_id'])
        self.activity()
        if identity.sandbox == 'workspace-write' and self.locks_enabled() and self.recoverable_leases(same_agent=True):
            recovered = json.loads(self.tool('recover_task_lease', {}))
            if recovered.get('leases'):
                self.lease_id = recovered['leases'][0]['id']
        legacy = Path(identity.workspace) / 'workflow/WORKFLOW_VERSION'
        if not identity.ssh_host and legacy.is_file():
            observed = legacy.read_text()[:80].strip()
            if observed != version:
                # A workflow folder on disk is not a source: agents run the published database
                # version. Edits there reach agents only through Import Workflow + publish.
                self.call('gate', id='legacy-workflow-version-' + self.binding['instance_id'],
                    kind='WORKFLOW_VERSION_DIAGNOSTIC', result='failed', metadata={
                        'source': str(legacy), 'observed': observed, 'authoritative': version,
                        'note': 'local folder is not published; use Team Design Import Workflow + publish'})
        return self.context()

    def compact_state(self, state, limit=CONTEXT_STATE_LIMIT):
        """The journal as one worker needs it: its task revision, live leases, open questions.

        The full journal (every dispatch, 300 events, 200 metrics, capability history, old
        reviews) used to be sent as the system prompt and as every snapshot tool result;
        it grew with the channel's age and was most of a worker's starting context.
        """
        now = time.time()
        revision = state.get('task_revision')
        instance = self.binding['instance_id']
        leases = {key: {k: lease.get(k) for k in ('id', 'agent_id', 'instance_id', 'repository', 'absolute_paths',
                                                    'mode', 'status', 'expires_at', 'task_revision')}
                  for key, lease in (state.get('leases') or {}).items()
                  if lease.get('status') in {'active', 'revoking', 'recovery_required', 'expired', 'recoverable'}}
        facts = {key: {k: fact.get(k) for k in ('kind', 'repository', 'value', 'source', 'status')}
                 for key, fact in (state.get('facts') or {}).items()
                 if fact.get('task_revision') == revision and fact.get('expires_at', now + 1) > now}
        task = state.get('task') or {}
        view = {
            'workflow_id': state.get('workflow_id'), 'workflow_version': state.get('workflow_version'),
            'agent_instance_id': instance, 'task_family': state.get('task_family'), 'task_revision': revision,
            'state_revision': state.get('revision'),
            'task': {k: task.get(k) for k in ('status', 'phase', 'facts') if task.get(k) is not None},
            'leases': dict(list(leases.items())[-12:]),
            'facts': dict(list(facts.items())[-20:]),
            'decisions': {k: v for k, v in (state.get('decisions') or {}).items()
                          if v.get('status') == 'PENDING' or (
                              v.get('publication_dispatch_id') and v.get('status') == 'RESOLVED'
                              and v.get('task_revision') == revision and v.get('expires_at', 0) > now)},
            'blockers': {k: v for k, v in (state.get('blockers') or {}).items() if v.get('status') == 'open'},
            'worktrees': {k: v for k, v in (state.get('worktrees') or {}).items()
                          if v.get('instance_id') == instance or v.get('state') in {'active', 'abandoned'}},
            'completed_gates': (state.get('completed_gates') or [])[-20:],
            'active_dispatches': [{k: d.get(k) for k in ('id', 'agent_id', 'status')}
                                  for d in (state.get('dispatches') or {}).values()
                                  if d.get('status') in {'CREATED', 'DISPATCHED', 'STARTED', 'RUNNING'}][-10:],
        }
        text = json.dumps(view, sort_keys=True, default=str)
        for key in ('facts', 'worktrees', 'leases', 'completed_gates', 'active_dispatches'):
            if len(text) <= limit:
                break
            view[key] = {} if isinstance(view[key], dict) else []
            view['omitted'] = view.get('omitted', []) + [key]
            text = json.dumps(view, sort_keys=True, default=str)
        return text[:limit]

    @property
    def previous_checkpoint(self):
        """The latest checkpoint this logical agent left for the current task revision, if any."""
        task = (self._state or {}).get('task') or {}
        checkpoint = (task.get('checkpoints') or {}).get(self.actor)
        return checkpoint if isinstance(checkpoint, dict) else None

    def task_record(self):
        """The journal's record of this task revision and of this execution, for the strategy."""
        state = self._state or {}
        return {'task': state.get('task') or {},
                'dispatch': (state.get('dispatches') or {}).get(self.binding['dispatch_id']) or {}}

    def checkpoint(self, checkpoint):
        """Persist a structured checkpoint in the journal (best effort, never blocks the work)."""
        if not self.can_execute():
            return
        try:
            self.call('checkpoint', checkpoint=checkpoint)
        except ModelError as error:
            log.warning('Checkpoint not recorded channel=%s dispatch=%s code=%s',
                        self.binding['channel_id'], self.binding['dispatch_id'], error.code)

    def context(self):
        state = self.call('snapshot')['state']
        # The state is supplied separately on every turn; never rely on transcript replay.
        return ('\nCHANNEL RUNTIME CONTEXT (authoritative journal for this task; reported facts retain provenance):\n'
                + self.compact_state(state))

    @property
    def execution_policy(self):
        if self.scheduler:
            for_assignment = getattr(self.scheduler, 'policy_for', None)
            return for_assignment(self.scheduler_assignment) if for_assignment else self.scheduler.execution_policy
        return None

    @property
    def direct_execution(self):
        return bool(self.scheduler and self.scheduler.execution_policy.direct_prompt)

    def direct_context(self):
        from .language_models.task_context import render_checkpoint

        state = self.call('snapshot')['state']
        revision = state.get('task_revision')
        parts = [self.security_policy]
        checkpoint = self.previous_checkpoint
        if checkpoint:
            # The strategy's state has its own note (hooks.system); it would fill this one.
            parts.append("Previous turn checkpoint:\n" + render_checkpoint(
                {key: value for key, value in checkpoint.items() if key != 'scheduler_state'}, 3000))
        for decision in list((state.get('decisions') or {}).values())[-20:]:
            if (decision.get('task_revision') == revision and decision.get('asked_by') == self.actor
                    and decision.get('status') == 'RESOLVED'):
                parts.append(f"User decision {decision['id']} ({decision['category']}): {decision['question']}\n"
                             f"Answer: {decision['answer']}")
        return '\n\n'.join(part for part in parts if part)

    def record_direct_check(self, command, ok):
        from .runtime_profiles import is_verification_command

        simple_test = (command.lstrip().startswith(('test ', '[ ')) and '\n' not in command
                       and len(list(_segments(command))) == 1)
        if is_verification_command(command) or simple_test:
            self.direct_checks.append(ok)

    def report_direct_blocker(self, data):
        from .language_models.contracts import ModelResult

        reason = str(data.get('reason') or '').strip() if isinstance(data, dict) else ''
        if not reason or len(reason) > 2000:
            raise ModelError('invalid_blocker', 'Give a concrete blocker under 2000 characters')
        identifier = 'blocker-' + self.binding['dispatch_id']
        self.tool('blocker', {'id': identifier, 'reason': reason})
        return ModelResult('blocked', reason)

    def direct_report(self, status, error_code=None):
        implementation = 'waiting for input' if self.pending_user_decision else {
            'completed': 'completed', 'blocked': 'blocked', 'cancelled': 'cancelled',
        }.get(status, 'failed')
        if error_code == 'service_restarted':
            implementation = 'interrupted'
        if status == 'completed' and self.acceptance_pending:
            implementation = 'finished, not verified: waiting for you to confirm that it works'
        tests = ('failed checks observed' if False in self.direct_checks else
                 'passed' if self.direct_checks else 'no test result observed')
        commits = ', '.join(sha[:12] for sha in self.direct_commits[-5:]) or 'no commit observed'
        pushes = ', '.join(f'{target} at {sha[:12]}' for target, sha in self.direct_pushes[-5:]) or 'no verified push observed'
        failure = f'\nReason: {error_code[:160]}' if error_code else ''
        deployment = 'no verified deployment recorded'
        earlier = self._earlier_task_deploys() if status == 'completed' else []
        if self.direct_deploys or earlier:
            from . import deploy_check
            try:
                lines = deploy_check.verify(self.direct_deploys + earlier, sleep=self._deploy_wait_sleep,
                                            ci=self._ci_status, reached=self._live_contains)
                # A push whose CI failed is not finished work: the turn ends failed (ci_failed) so
                # the strategy relaunches the agent with these error lines in front of it.
                self.deploy_failed = any(deploy_check.NOT_DEPLOYED in line for line in lines)
                deployment = '; '.join(lines)
            except Exception:
                log.exception('Deployment check failed dispatch=%s', self.binding.get('dispatch_id'))
        return (f"Execution record (runtime)\nExecution: {implementation}{failure}\nTests: {tests}\n"
                f"Commit: {commits}\nPush: {pushes}\nDeployment: {deployment}")

    def _deploy_wait_sleep(self, seconds):
        """Sleep through the deployment wait while the dispatch stays alive.

        The activity sender is stopped before this report, so a five-minute wait sent no
        heartbeat: the journal timed the finished dispatch out (HEARTBEAT_TIMEOUT) and started
        a successor on work that was already pushed (TAGGY-3586, 2026-12-13)."""
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, self.heartbeat_interval))
            if time.monotonic() - self._last_touch >= self.heartbeat_interval and self.can_execute():
                self._last_touch = time.monotonic()
                try:
                    self._send_touch({'progress_phase': 'working'})
                except Exception:  # noqa: BLE001 - the report is written whatever the journal says
                    log.warning('Deployment wait heartbeat failed dispatch=%s', self.binding.get('dispatch_id'))

    def _earlier_task_deploys(self, query=None):
        """Declared deployments of commits this task pushed in its earlier turns.

        A relaunched or continued agent that pushes nothing new still owns the earlier push:
        TAGGY-3579's dashboard commit failed CI, and the next turn pushed only Taggy and ended
        'completed' (2026-12-13). For each repository the task committed to, the newest task
        commit on a declared branch is checked like a push of this turn."""
        from . import deploy_check, publication_scope as scope
        if getattr(self.identity, 'ssh_host', None):
            return []
        query = query or scope.git
        try:
            state = self.call('snapshot')['state']
        except Exception:  # noqa: BLE001 - the record is written without it
            return []
        dispatches = state.get('dispatches') or {}
        task = (dispatches.get(self.binding['dispatch_id']) or {}).get('task_id')
        if not task:
            return []
        covered = {item[3] for item in self.direct_deploys}
        by_repo = {}
        for sha, owner in (state.get('commit_owners') or {}).items():
            if (dispatches.get(owner.get('dispatch_id')) or {}).get('task_id') == task and owner.get('repository'):
                by_repo.setdefault(owner['repository'], []).append(sha)
        found = []
        for repo, shas in by_repo.items():
            if covered & set(shas):
                continue                    # this turn pushed here: already checked
            try:
                manifest = json.loads(query(repo, 'show', f'HEAD:{deploy_check.MANIFEST}') or '')
                branches = {str(e.get('branch')) for e in manifest.get('deploys') or [] if isinstance(e, dict)}
            except (ValueError, AttributeError):
                continue
            for branch in sorted(branches):
                ref = 'refs/remotes/origin/' + branch
                pushed = [sha for sha in shas if query(repo, 'merge-base', '--is-ancestor', sha, ref) is not None]
                newest = [sha for sha in pushed if not any(
                    other != sha and query(repo, 'merge-base', '--is-ancestor', sha, other) is not None
                    for other in pushed)]
                if not newest:
                    continue
                sha = newest[0]
                remote = deploy_check.github_repository(query(repo, 'remote', 'get-url', 'origin'))
                if remote:
                    self.direct_deploy_repos = {**(getattr(self, 'direct_deploy_repos', None) or {}), sha: remote}
                self.direct_deploy_paths = {**(getattr(self, 'direct_deploy_paths', None) or {}), sha: repo}
                for target in deploy_check.targets(query(repo, 'show', f'{sha}:{deploy_check.MANIFEST}'), branch):
                    found.append((target['name'], target['url'], target['field'], sha))
        return found[:deploy_check.MAX_TARGETS]

    def _live_contains(self, sha, live):
        """Whether the live build's commit already contains `sha` (others pushed after it)."""
        from . import publication_scope as scope
        repo = (getattr(self, 'direct_deploy_paths', None) or {}).get(sha)
        if not repo or not re.fullmatch(r'[0-9a-f]{7,40}', live or ''):
            return False
        return scope.git(repo, 'merge-base', '--is-ancestor', sha, live) is not None

    def _ci_status(self, sha):
        """The GitHub Actions outcome of a pushed commit, read with the company's GITHUB_TOKEN."""
        from . import deploy_check, vault_context
        repository = (getattr(self, 'direct_deploy_repos', None) or {}).get(sha)
        if not repository or not vault_context.available(self):
            return None, None
        try:
            token = vault_context.read_value(self, vault_context.CLONE_CREDENTIAL)
        except ModelError:
            return None, None
        return deploy_check.ci_status(repository, sha, token)

    def recoverable_leases(self, same_agent=False):
        # Write leases only: the Chat API recovers nothing else, and a read lease holds no
        # work to preserve. Counting them made recovery inspect folders that need not be
        # repositories (a company server's /<company>/<company>), and that failure
        # (worktree_observation_failed) stopped every later run of the channel.
        state = self._state or {}
        dispatch = state.get('dispatches', {}).get(self.binding['dispatch_id'], {})
        return [lease for lease in state.get('leases', {}).values()
                if lease.get('status') in {'recoverable', 'expired'} and lease.get('mode', 'write') == 'write'
                and (not same_agent or lease.get('agent_id') == self.actor)
                and (lease.get('task_id'), lease.get('task_revision')) == (dispatch.get('task_id'), dispatch.get('task_revision'))]

    def inspect_workspace(self, repository):
        """Observe on the execution host; preserve every byte of existing work in place."""
        if self.identity.ssh_host:
            raise ModelError('remote_scope_unverified', 'Recovery needs an execution-host observer')
        location = Path(repository).resolve()
        registered = (self._state or {}).get('worktrees', {}).get(str(location))
        if not _inside(location, lease_roots(self.identity)) and not registered:
            raise ModelError('lease_outside_workspace', 'Cannot inspect an unrelated worktree')
        def git(*args):
            result = subprocess.run(['git', '-c', 'core.fsmonitor=false', '-C', str(location), *args],
                capture_output=True, text=True, timeout=10, env={'PATH': '/usr/local/bin:/usr/bin:/bin',
                'HOME': self.identity.home or self.identity.workspace, 'GIT_OPTIONAL_LOCKS': '0'})
            if result.returncode:
                reason = (result.stderr.strip().splitlines() or ['git exited ' + str(result.returncode)])[0][:200]
                raise ModelError('worktree_observation_failed',
                                 f'Cannot inspect repository {location} before lease recovery: {reason}')
            return result.stdout.strip()
        git_dir = Path(git('rev-parse', '--absolute-git-dir'))
        operations = [name for name in ('rebase-merge', 'rebase-apply', 'MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD')
                      if (git_dir / name).exists()]
        return {'repository': str(location), 'head': git('rev-parse', 'HEAD'),
                'dirty': bool(git('status', '--porcelain')), 'operation_in_progress': operations,
                'preserved': True, 'observed_at': time.time(), 'source': 'runtime_git_status'}

    def tool(self, operation, data):
        if self.terminal:
            raise ModelError('DISPATCH_TERMINAL', 'This dispatch is terminal and executes nothing more')
        if operation not in TOOL_OPERATIONS or not isinstance(data, dict):
            raise ModelError('coordination_operation_forbidden', 'Unknown or privileged coordination operation')
        data = dict(data)
        if operation == 'release':
            # Marked before the request: the background heartbeat may race it.
            self.__dict__.setdefault('released', set()).add(data.get('lease_id', self.lease_id))
        if operation == 'recover_task_lease' and self.identity.sandbox != 'workspace-write':
            raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'Read-only runtime cannot recover write leases')
        if operation == 'acquire':
            if data.get('mode', 'write') == 'write' and (self.identity.sandbox != 'workspace-write' or (self.identity.allowed_tools and not {'Bash', 'Write', 'Edit'}.intersection(self.identity.allowed_tools))):
                raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'Runtime has no mutating tools')
            # Canonicalize host-local paths, including symlinks. Remote executors cannot
            # pretend the DevAgents host's filesystem proves their remote target.
            if self.identity.ssh_host:
                raise ModelError('remote_scope_unverified', 'Remote path leases require a verified execution-host resolver')
            requested = str(Path(data.get('repository', self.identity.workspace)).resolve())
            registered = (self._state or {}).get('worktrees', {}).get(requested)
            owned_worktree = registered and registered['instance_id'] == self.binding['instance_id']
            if not owned_worktree and requested != '/' and not _inside(Path(requested), lease_roots(self.identity)):
                raise ModelError('lease_outside_workspace', 'Lease repository is outside execution workspace')
            data['repository'] = requested
            resolved = [(Path(requested) / p).resolve() for p in data.get('paths', ['.'])]
            if any(not p.is_relative_to(requested) for p in resolved):
                raise ModelError('lease_outside_repository', 'Path resolves outside repository')
            data['paths'] = [str(p.relative_to(requested)) for p in resolved]
        if operation == 'worktree':
            if self.identity.ssh_host:
                raise ModelError('remote_scope_unverified', 'Worktree observations require a local execution-host resolver')
            location = str(Path(data['path']).resolve())
            repository = str(Path(data.get('repository', self.identity.workspace)).resolve())
            def git(root, *args):
                result = subprocess.run(['git', '-c', 'core.fsmonitor=false', '-C', root, *args],
                    capture_output=True, text=True, timeout=10, env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': self.identity.home or self.identity.workspace})
                if result.returncode:
                    raise ModelError('worktree_observation_failed', 'Cannot verify local Git worktree')
                return result.stdout.strip()
            if git(location, 'rev-parse', '--path-format=absolute', '--git-common-dir') != git(repository, 'rev-parse', '--path-format=absolute', '--git-common-dir'):
                raise ModelError('worktree_repository_mismatch', 'Worktree does not belong to reported repository')
            data.update(path=location, repository=repository, actual_sha=git(location, 'rev-parse', 'HEAD'),
                        dirty=bool(git(location, 'status', '--porcelain')), dirty_provenance='runtime_git_status')
        if operation == 'capability':
            data.update(agent_id=self.actor, runtime=self.runtime)
            # Agents may declare capabilities, but only observed tool execution proves them.
            if data.get('status') == 'proven':
                raise ModelError('capability_proof_required', 'Runtime tool observations, not declarations, prove capabilities')
        if operation in {'acquire', 'recover_task_lease'}:
            self.call('snapshot')
            from .workspace_fence import mutation_fence
            recoverable = self.recoverable_leases()
            if recoverable:
                with mutation_fence(self):
                    repositories = sorted({lease.get('physical_repository', lease['repository']) for lease in recoverable})
                    observations = [self.inspect_workspace(repository) for repository in repositories]
                    data['workspace_observation'] = {'repositories': observations, 'preserved': True}
                    result = self.call(operation, **data)
            else:
                result = self.call(operation, **data)
        else:
            result = self.call(operation, **data)
        if operation == 'acquire':
            self.lease_id = result['lease']['id']
            self._hold(result['lease'])
        if operation == 'recover_task_lease':
            for lease in result.get('leases') or []:
                self._hold(lease)
        if operation == 'release':
            self.held.pop(data.get('lease_id', self.lease_id), None)
        if operation == 'release' and data.get('lease_id', self.lease_id) == self.lease_id:
            # The agent gave its own lease back. Heartbeating it afterwards fails, and that
            # failure must not read as a revocation that stops the turn.
            self.lease_id = None
        if operation == 'privilege':
            self.privilege = {k: data[k] for k in ('privilege_level', 'scope', 'decision_id') if k in data}
        if operation != 'snapshot':
            result = {k: v for k, v in result.items() if k != 'state'} | {'state_revision': self._state['revision']}
        else:
            return self.compact_state(result['state'])
        return json.dumps(result, sort_keys=True)

    def wait_out_outage(self, cancelled=None):
        """A write found the journal unreachable. True after a pause when it is worth another try.

        A guarded write used to fail the whole turn on the first coordination_unavailable, so a
        Chat API deploy killed every agent that ran a command during the restart. The write
        waits instead, within the same UNREACHABLE_GRACE the liveness pings allow; it still
        runs only after the journal has checked it."""
        now = time.monotonic()
        self._unreachable_since = self._unreachable_since or now
        left = UNREACHABLE_GRACE - (now - self._unreachable_since)
        if left <= 0 or self.terminal or self.revocation is not None or (cancelled and cancelled()):
            return False
        log.info('Coordination unreachable; write waits channel=%s for=%ds',
                 self.binding['channel_id'], int(now - self._unreachable_since))
        deadline = now + min(OUTAGE_RETRY, left)
        while time.monotonic() < deadline:
            if cancelled and cancelled():
                return False
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        return True

    def guard(self, name, arguments, *, runner=None):
        if self.terminal:
            raise ModelError('DISPATCH_TERMINAL', 'This dispatch is terminal and executes nothing more')
        if name not in {'Bash', 'Write', 'Edit'}:
            return
        if name == 'Bash':
            self.publication_command = None
            self.publication_target = None
            self._commit_observations = {}
            command = str(arguments.get('command', ''))
            profile = self.runtime_profile or {}
            if profile:
                from .runtime_profiles import verification_capability
                for segment in _segments(command):
                    capability = verification_capability(segment)
                    if capability and not profile.get(capability, True):
                        raise ModelError('BLOCKED_EXECUTION_CAPABILITY', f'This dispatch has no {capability}')
                    if not capability and not profile.get('shell_exec', True):
                        raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'This dispatch has no general shell execution')
                from .publication_scope import COMMIT_MAKERS, publishes
                if not profile.get('git_write', True) and (COMMIT_MAKERS.search(command) or publishes(command)):
                    raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'This dispatch has no git_write')
            if self.identity:
                from .deploy_methods import refuse_local_deploy
                folder = self._command_dir(command)
                if folder:
                    refuse_local_deploy(str(arguments.get('command', '')), folder)
        if self.identity.sandbox != 'workspace-write':
            command = str(arguments.get('command', ''))
            if name == 'Bash' and self.verification:
                from .runtime_profiles import is_verification_command
                if is_verification_command(command):
                    return
            # Discarding or merging stderr writes nothing; any other redirection or expansion may.
            plain = re.sub(r'\s(?:2>&1|[12]?>\s?/dev/null)(?=\s|$)', ' ', ' ' + command + ' ')
            if name != 'Bash' or shell_effect(command) != 'READ_ONLY' or re.search(r'[<>$`()\n]', plain):
                raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'Read-only runtime permits observation and test commands only'
                                 + ('' if self.verification else '; this dispatch has no verify profile'))
            return
        if name == 'Bash' and shell_effect(str(arguments.get('command', ''))) == 'READ_ONLY':
            # Reading needs no write lease. It does still need a working directory this
            # dispatch is allowed to read: bash_workdir fails closed on a non-literal cd or
            # an unparseable command, and a resolved directory outside the workspace (or a
            # lease held here) is refused rather than silently read.
            command = str(arguments.get('command', ''))
            from . import publication_scope as scope
            folders = [Path(bash_workdir(command, self.identity.workspace))]
            folders.extend(folder.resolve() for folder, _ in scope.git_segments(command, self.identity.workspace))
            roots = lease_roots(self.identity)
            roots += [Path(scope) for scopes in self.held.values() for scope in scopes]
            # Scratch output (a dev-server log, a test report) is read from the temp folder.
            roots += [Path(tempfile.gettempdir()).resolve(), Path('/tmp').resolve()]
            outside = next((folder for folder in folders if not _inside(folder, roots)), None)
            if outside is not None:
                raise ModelError('LEASE_SCOPE_MISMATCH',
                                 'Read-only shell must use a configured checkout or a held lease: ' + str(outside))
            return
        if self.privilege and self.privilege['privilege_level'] != 'scoped':
            self.call('privilege', **self.privilege)
        if self.identity.ssh_host:
            raise ModelError('remote_scope_unverified', 'Remote execution scopes are not verified')
        if not self.locks_enabled():
            # File locks are off for this chat: the write runs without a lease. Publication
            # (which commits may be pushed) is still checked.
            self.last_check = time.monotonic()
            if name == 'Bash':
                self.check_publication(command, runner=runner)
            return
        # Bash runs in a leading `cd <dir>` or `--prefix <dir>`, otherwise the workspace root.
        # A lease on that directory is enough. Do not demand a lease on the whole workspace.
        if name == 'Bash':
            from . import publication_scope as scope
            git_targets = [] if self.direct_execution else [
                str(folder) for folder, argv in scope.git_segments(command, self.identity.workspace)
                if argv[0] in scope.COMMIT_OPERATIONS | {'push'}]
            target = git_targets[0] if git_targets else bash_workdir(command, self.identity.workspace)
        else:
            target = str((Path(self.identity.workspace) / arguments.get('file_path', '')).resolve())
        auto_publish = False
        if name == 'Bash' and not self.direct_execution and self.delegation and scope.publishes(command):
            # The journal still authorizes the lease and exact commit range. Only an isolated,
            # literal push can ask for a repository lease automatically in older chat modes.
            folder, _, _, _ = scope.legacy_push(command, self.identity.workspace)
            if _inside(folder.resolve(), lease_roots(self.identity)):
                top = (runner or scope.git)(folder, 'rev-parse', '--show-toplevel')
                if top and _inside(Path(top).resolve(), lease_roots(self.identity)):
                    target = str(Path(top).resolve())
                    auto_publish = True
        try:
            checked = self._covering_check(target)
        except ModelError as error:
            # Direct tasks can acquire another scope in their private checkout. The
            # journal checks every scope and the mutation fence remains held.
            folder = self._task_folder() if self.direct_execution else None
            if error.code != 'LEASE_SCOPE_MISMATCH' or not (
                    auto_publish or folder and Path(target).is_relative_to(folder)):
                raise
            checked = None
        if checked is None and (self.auto_acquire or auto_publish):
            self._acquire_for(name, target)
            checked = self._covering_check(target)
        if checked is None:
            raise ModelError('WRITE_LEASE_REQUIRED', 'Acquire a covering Coordination write lease before executing')
        self.lease_id = checked.get('lease', {}).get('id', self.lease_id)
        state = checked['state']
        for tree in state['worktrees'].values():
            foreign = tree['instance_id'] != self.binding['instance_id']
            affected = name == 'Bash' and (tree['state'] == 'abandoned' or tree.get('dirty'))
            affected = affected or Path(target).is_relative_to(tree['path'])
            if foreign and affected:
                raise ModelError('WORKTREE_OWNED', 'Explicit worktree adoption/reconciliation required')
        self.last_check = time.monotonic()
        if name == 'Bash' and not self.direct_execution:
            for extra in dict.fromkeys(git_targets[1:]):
                if extra != target and self._covering_check(extra) is None:
                    raise ModelError('WRITE_LEASE_REQUIRED', 'Each Git repository needs a covering write lease')
            self.check_publication(command, runner=runner)

    _DEAD_LEASE = {'LEASE_RECOVERY_REQUIRED', 'LEASE_NOT_FOUND', 'LEASE_OWNER_MISMATCH'}

    def locks_enabled(self):
        """Options -> File locks, a per-chat setting the person turns on (off by default).

        Off: writes need no Coordination write lease. Every task has its own folder and one
        agent writes at a time, and in a week of turns the lease never caught two writers on
        the same files; it only failed finished turns (2026-12-13)."""
        return bool((self._state or {}).get('write_locks'))

    def _hold(self, lease):
        if isinstance(lease, dict) and lease.get('id') and lease.get('mode', 'write') == 'write':
            logical = posixpath.normpath(lease.get('repository') or '/')
            physical = posixpath.normpath(lease.get('physical_repository') or logical)
            scopes = []
            for scope in lease.get('absolute_paths') or []:
                scope = posixpath.normpath(scope)
                scopes.append(scope)
                if physical != logical and (scope == logical or scope.startswith(logical + '/')):
                    scopes.append(posixpath.normpath(posixpath.join(physical, posixpath.relpath(scope, logical))))
            self.held[lease['id']] = scopes

    def _covering_check(self, target):
        """`check` against a lease that may cover the target.

        None means this instance holds nothing to check. LEASE_SCOPE_MISMATCH is raised
        when a held lease exists and does not cover the target (do not treat that as
        "no lease" and acquire a wider one). A dead lease id is dropped and skipped.
        """
        target = posixpath.normpath(target)
        covering = [lid for lid, scopes in self.held.items()
                    if scopes and any(target == scope or target.startswith(scope.rstrip('/') + '/') for scope in scopes)]
        # No absolute_paths yet (the journal names the lease but not its folders): ask the server.
        unknown = [lid for lid, scopes in self.held.items() if not scopes and lid not in covering]
        fallback = [self.lease_id] if self.lease_id and self.lease_id not in covering and self.lease_id not in unknown else []
        scope_error = None
        for lease_id in covering + unknown + fallback:
            try:
                return self.call('check', path=target, lease_id=lease_id)
            except ModelError as error:
                if error.code == 'LEASE_SCOPE_MISMATCH':
                    scope_error = error
                    continue
                if error.code not in self._DEAD_LEASE:
                    raise
                self.held.pop(lease_id, None)
                if self.lease_id == lease_id:
                    self.lease_id = None
        if scope_error is not None:
            raise scope_error
        return None

    def _lease_scope(self, name, target):
        """(repository, [path]) of an automatic lease: the Git repository holding the target,
        narrowed to the file (Write/Edit) or the command's directory (Bash)."""
        path = Path(target)
        folder = path if name == 'Bash' else path.parent
        probe = folder
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        roots = lease_roots(self.identity)
        try:
            top = subprocess.run(['git', '-c', 'core.fsmonitor=false', '-C', str(probe), 'rev-parse', '--show-toplevel'],
                                 capture_output=True, text=True, timeout=5,
                                 env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': self.identity.home or self.identity.workspace})
            repository = Path(top.stdout.strip()).resolve() if top.returncode == 0 and top.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            repository = None
        if repository is None or not _inside(repository, roots) or not _inside(path.resolve(), [repository]):
            # Outside Git, or a repository above the allowed roots: the narrowest allowed root.
            repository = next((root for root in sorted(roots, key=lambda r: -len(str(r)))
                               if _inside(path.resolve(), [root])), None)
        if repository is None:
            raise ModelError('lease_outside_workspace', 'Tool target is outside the execution workspace')
        scope = path if name != 'Bash' else folder
        return str(repository), [os.path.relpath(str(scope.resolve()), str(repository))]

    def _lease_event(self, kind, **detail):
        entry = {'kind': kind, 'at': time.time(), 'dispatch_id': self.binding['dispatch_id'], **detail}
        self.lease_events = (self.lease_events + [entry])[-50:]
        log.info('coordination.%s channel=%s dispatch=%s %s', kind, self.binding['channel_id'],
                 self.binding['dispatch_id'], ' '.join(f'{k}={v}' for k, v in detail.items()))

    def _acquire_for(self, name, target):
        if self.identity.sandbox != 'workspace-write':
            raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'Read-only runtime cannot acquire write leases')
        repository, paths = self._lease_scope(name, target)
        self._lease_event('LEASE_ACQUISITION_ATTEMPT', tool=name, repository=repository, paths=paths)
        try:
            result = json.loads(self.tool('acquire', {'repository': repository, 'paths': paths, 'mode': 'write',
                                                      'automatic': True}))
        except ModelError as error:
            self._lease_event('LEASE_CONFLICT' if error.code == 'LEASE_CONFLICT' else 'LEASE_ACQUISITION_FAILED',
                              tool=name, code=error.code, repository=repository, paths=paths)
            raise
        self._lease_event('LEASE_ACQUISITION_SUCCESS', tool=name, lease_id=result['lease']['id'],
                          repository=repository, paths=paths)
        return result

    def _command_dir(self, command):
        try:
            return bash_workdir(command, self.identity.workspace)
        except ModelError:
            return None

    def check_publication(self, command, *, runner=None):
        """Refuse a push that would publish commits of another task (PUBLICATION_SCOPE_CONFLICT)."""
        from . import publication_scope as scope
        query = runner or scope.git
        if not self.direct_execution:
            self._check_legacy_publication(command, query)
            return
        if scope.COMMIT_MAKERS.search(command or ''):
            # Remember HEAD so the commits this command creates are attributed to this task.
            started = time.time()
            for folder in self._commit_folders(command):
                self._heads_before = {**getattr(self, '_heads_before', {}),
                                      folder: (query(folder, 'rev-parse', 'HEAD'), started)}
            # `git -C "$REPO" commit` hides the repository from the literal path parser.
            # Snapshot every repository in the task folder so those commits are still owned.
            self._repo_heads_before = (self._workspace_heads(query), started)
        if not scope.publishes(command) or not self.identity:
            return
        if self.direct_execution and (not runner or not (self.runtime_profile or {}).get('network_access')):
            raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'Pushing to a Git remote requires authorized network access')
        folder = self._command_dir(command)
        if not folder:
            raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'git push needs a literal working directory')
        state = None
        candidates = []
        targets = scope.push_targets(command, folder, strict=self.direct_execution)
        if self.direct_execution and not targets:
            raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'Push one named remote branch explicitly: '
                             'git -C <repo> push origin HEAD:refs/heads/<branch>, or PushWithCompanyCredential '
                             'when the push needs a token (no inline Git configuration)')
        for repo, remote, src, dst in targets:
            if runner and self.locks_enabled():
                checked = self._covering_check(str(repo.resolve()))
                if checked is None:
                    raise ModelError('WRITE_LEASE_REQUIRED', 'The push repository needs a covering write lease')
            pending = scope.unpublished(repo, remote, src, dst, runner=runner)
            if self.direct_execution:
                if pending is None:
                    raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'Fetch the remote before pushing a verified task revision')
                candidates.append((repo, remote, dst, pending['candidate']))
            if not pending or not pending['commits']:
                continue
            state = state or self.call('snapshot')['state']
            foreign = scope.foreign_commits(pending['commits'], state)
            if foreign and self.direct_execution:
                foreign = self._claim_created_here(repo, foreign, query)
            if not foreign:
                continue
            try:
                self.call('publication_scope', repository=str(repo), target=f'{remote}/{dst}',
                          candidate=pending['candidate'], commits=foreign)
            except ModelError:
                pass    # the refusal below does not depend on recording it
            log.warning('Publication scope conflict channel=%s dispatch=%s target=%s/%s foreign=%d',
                        self.binding['channel_id'], self.binding['dispatch_id'], remote, dst, len(foreign))
            if self.direct_execution:
                raise ModelError('PUBLICATION_SCOPE_CONFLICT', 'Push only commits owned by this task from a clean branch')
        self._direct_push_targets = candidates

    def _check_legacy_publication(self, command, query):
        from . import publication_scope as scope

        self.publication_command = None
        self.publication_target = None
        self._commit_observations = {}
        self._flush_commit_observations()
        invocations = list(scope.git_segments(command, self.identity.workspace))
        if scope.publishes(command) or any(argv[0] == 'push' for _, argv in invocations):
            folder, remote, src, dst = scope.legacy_push(command, self.identity.workspace)
            if self.runtime_profile and not self.runtime_profile.get('network_access', True):
                raise ModelError('BLOCKED_EXECUTION_CAPABILITY', 'Pushing requires authorized network access')
            repository = scope.repository(folder, query)
            destination = scope.destination_id(folder, remote, query)
            pending = scope.unpublished(folder, remote, src, dst, runner=query, existing_branch=True)
            if not repository or not destination or pending is None:
                raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'Cannot verify a fast-forward update to the named remote branch')
            if not pending['commits']:
                # A retry after success is a no-op, including after a runtime restart.
                if scope.remote_head(folder, remote, dst, query) != pending['candidate']:
                    raise ModelError('PUBLICATION_SCOPE_UNVERIFIED', 'The remote branch tip could not be confirmed')
                observation = (f'{remote}/{dst}', pending['candidate'])
                if observation not in self.publication_results:
                    self.publication_results.append(observation)
                self.publication_command = 'true'
                return
            publication = {'repository': repository, 'destination': destination, 'target': f'{remote}/{dst}',
                           'base': pending['base'], 'candidate': pending['candidate'],
                           'commits': [sha for sha, _ in pending['commits']]}
            result = self.call('publication_scope', publication=publication)
            if result.get('authorized') is not True:
                decision = result.get('decision')
                self.pending_user_decision = decision['id'] if decision and decision['status'] == 'PENDING' else None
                raise ModelError('PUBLICATION_SCOPE_CONFLICT', scope.conflict_message(
                    result.get('foreign', []), remote, dst, decision))
            self.pending_user_decision = None
            ref = 'refs/heads/' + dst
            # The candidate is pinned and already proved a fast-forward of the expected base.
            self.publication_command = shlex.join([
                'git', '-C', str(folder), 'push', '--no-follow-tags', '--recurse-submodules=no',
                f"--force-with-lease={ref}:{pending['base']}", remote, pending['candidate'] + ':' + ref,
            ])
            self.publication_target = (folder, remote, dst, pending['candidate'])
            return
        roots = lease_roots(self.identity)
        for folder, argv in invocations:
            if argv[0] in scope.COMMIT_OPERATIONS and folder not in self._commit_observations and _inside(folder, roots):
                repository = scope.repository(folder, query)
                if repository:
                    previous = query(folder, 'rev-parse', '--verify', 'HEAD')
                    reflog = scope.commit_reflog(folder, query)
                    self._commit_observations[folder] = (repository, previous, reflog if previous else [])

    def _commit_outbox_key(self):
        if self.delegation and self.completion_store and self.binding.get('task_id') and self.binding.get('task_revision'):
            return json.dumps([self.binding[key] for key in ('channel_id', 'workflow_id', 'task_id', 'task_revision')])
        return None

    def _flush_commit_observations(self):
        key = self._commit_outbox_key()
        if key:
            with self.completion_store.connection() as db:
                db.executemany('INSERT OR IGNORE INTO coordination_commit_outbox VALUES (?,?)',
                               [(key, json.dumps(item)) for item in self._pending_commits])
                pending = db.execute('SELECT payload FROM coordination_commit_outbox WHERE task_key=? ORDER BY rowid',
                                     (key,)).fetchall()
            self._pending_commits.clear()
            for row in pending:
                self.call('commit', **json.loads(row['payload']))
                with self.completion_store.connection() as db:
                    db.execute('DELETE FROM coordination_commit_outbox WHERE task_key=? AND payload=?',
                               (key, row['payload']))
        else:
            while self._pending_commits:
                self.call('commit', **self._pending_commits[0])
                self._pending_commits.pop(0)

    def _after_legacy_bash(self, query):
        from . import publication_scope as scope

        target, self.publication_target = self.publication_target, None
        if target:
            folder, remote, dst, expected = target
            if scope.remote_head(folder, remote, dst, query) == expected:
                self.publication_results.append((f'{remote}/{dst}', expected))
        observations, self._commit_observations = self._commit_observations, {}
        for folder, (repository, previous, before) in observations.items():
            if scope.repository(folder, query) != repository:
                continue
            for sha in scope.created_commits(before, scope.commit_reflog(folder, query)):
                if sha != previous:
                    self._pending_commits.append({'repository': repository, 'sha': sha, 'before': previous,
                                                  'observed_dispatch_id': self.binding['dispatch_id']})
                    previous = sha
        if self._pending_commits:
            self._flush_commit_observations()

    def after_bash(self, command, *, runner=None):
        """Attribute commits a successful command created to this dispatch's task revision."""
        from . import publication_scope as scope
        query = runner or scope.git
        if not self.direct_execution:
            self._after_legacy_bash(query)
            return
        if runner and scope.publishes(command):
            for repo, remote, dst, expected in self._direct_push_targets:
                if scope.remote_head(repo, remote, dst, runner) == expected:
                    self.direct_pushes.append((f'{remote}/{dst}', expected))
                    self._declared_deploys(repo, dst, expected, runner, remote)
            self._direct_push_targets = []
        if not scope.COMMIT_MAKERS.search(command or ''):
            return
        recorded = True
        for folder in self._commit_folders(command):
            if not self._attribute_direct_commits(folder, query):
                recorded = False
                break
        if not self._attribute_changed_repositories(query):
            return
        if not recorded:
            return

    def _claim_created_here(self, repo, foreign, query):
        """Own unpublished commits this task repository created, even if attribution missed them.

        A commit made with `git --git-dir` or otherwise left unrecorded was refused as
        PUBLICATION_SCOPE_CONFLICT, which stopped the agent from publishing its own work.
        Commits that arrived by clone, fetch, reset or merge are not created here.
        """
        listing = query(str(repo), 'reflog', 'show', '-n', '200', '--format=%H %gs', 'HEAD')
        if not listing:
            return foreign
        created = set()
        for line in listing.splitlines():
            sha, _, action = line.partition(' ')
            if sha and re.match(r'^(?:commit(?: \([^)]*\))?|rebase \([^)]*\)|cherry-pick|revert|am)(?::|$)', action):
                created.add(sha)
        remaining = []
        repository = query(str(repo), 'rev-parse', '--show-toplevel') or str(repo)
        for item in foreign:
            sha = item.get('sha')
            if item.get('owner') != 'not created by this task' or sha not in created:
                remaining.append(item)
                continue
            try:
                self.call('commit', sha=sha, repository=repository)
                if sha not in getattr(self, 'direct_commits', []):
                    self.direct_commits.append(sha)
            except ModelError as error:
                log.warning('Commit ownership not recorded sha=%s code=%s', sha[:12], error.code)
                remaining.append(item)
        return remaining

    def _declared_deploys(self, repo, branch, sha, query, remote='origin'):
        """Remember where the repository says CI deploys this branch, read at the pushed commit."""
        from . import deploy_check

        manifest = query(repo, 'show', f'{sha}:{deploy_check.MANIFEST}')
        found = deploy_check.targets(manifest, branch)
        if found:
            self.direct_deploy_paths = {**(getattr(self, 'direct_deploy_paths', None) or {}), sha: repo}
            repository = deploy_check.github_repository(query(repo, 'remote', 'get-url', remote))
            if repository:
                self.direct_deploy_repos = {**(getattr(self, 'direct_deploy_repos', None) or {}), sha: repository}
        for target in found:
            entry = (target['name'], target['url'], target['field'], sha)
            self.direct_deploys = [x for x in self.direct_deploys if x[:3] != entry[:3]] + [entry]

    def _commit_folders(self, command):
        """Repositories the commit-making Git invocations of a command write to.

        `git -C <repo> commit` commits in <repo>, not in the directory the shell runs in.
        Reading HEAD in the shell's directory instead (the superproject, for a submodule)
        saw no new commit, so the commit was never attributed and the push that followed
        was refused as "not created by this task" (production 2026-11-22 and 2026-11-25).
        """
        from . import publication_scope as scope
        folders = [str(folder) for folder, argv in scope.git_segments(command, self.identity.workspace)
                   if argv and argv[0] in scope.COMMIT_OPERATIONS]
        if not folders:
            folder = self._command_dir(command)
            folders = [folder] if folder else []
        return list(dict.fromkeys(folders))

    def _workspace_heads(self, query):
        """HEAD of the workspace and of every nested repository, keyed by resolved path."""
        root = Path(self.identity.workspace).resolve()
        heads = {}
        if not root.is_dir():
            return heads
        for current, dirs, _files in os.walk(root):
            dirs[:] = [name for name in dirs if name not in {
                'node_modules', '.git', 'dist', '.next', '__pycache__', '.venv', 'venv'}]
            folder = Path(current)
            if folder != root and not (folder / '.git').exists():
                continue
            head = query(str(folder), 'rev-parse', 'HEAD')
            if head:
                heads[str(folder)] = head
        return heads

    def _record_created_commits(self, folder, before, started, query):
        """Record commits this command created in `folder`. False when recording failed."""
        head = query(folder, 'rev-parse', 'HEAD')
        if not head or head == before or started is None:
            return True
        # Only commits this command wrote: a pull/merge also brings in other people's commits,
        # which keep their older committer time and are never attributed to this task.
        listing = query(folder, 'log', '--no-merges', '--max-count=20', '--format=%H %ct',
                            f'{before}..{head}' if before else '-1')
        created = [line.split()[0] for line in (listing or '').splitlines()
                   if len(line.split()) == 2 and int(line.split()[1]) >= int(started) - 5]
        repository = query(folder, 'rev-parse', '--show-toplevel') or folder
        for sha in created[:20]:
            if sha in getattr(self, 'direct_commits', []):
                continue
            try:
                self.call('commit', sha=sha, repository=repository)
                if self.direct_execution:
                    self.direct_commits.append(sha)
            except ModelError as error:
                log.warning('Commit ownership not recorded sha=%s code=%s', sha[:12], error.code)
                return False
        return True

    def _attribute_direct_commits(self, folder, query):
        """Record the commits one command created in `folder`. False when recording failed."""
        before, started = getattr(self, '_heads_before', {}).pop(folder, (None, None))
        return self._record_created_commits(folder, before, started, query)

    def _attribute_changed_repositories(self, query):
        """Attribute commits in repositories whose path the command did not name literally."""
        before, started = getattr(self, '_repo_heads_before', ({}, None))
        self._repo_heads_before = ({}, None)
        if started is None:
            return True
        current = self._workspace_heads(query)
        for folder, head in current.items():
            previous = before.get(folder)
            if not previous or previous == head:
                continue
            if not self._record_created_commits(folder, previous, started, query):
                return False
        return True

    def revoked(self):
        if self.terminal or self.revocation is not None:
            return True   # anything still running for this dispatch is cancelled
        # Polled while a model request or a shell command runs. Every poll is a journal write
        # at the Chat API (~0.45 s) that also blocks this event loop: every 2 s during model
        # waits it made 360 of one turn's 644 journal calls (TAGGY-3575). While the model
        # thinks nothing writes, so the poll there is slower; a running command keeps 2 s, so a
        # lost lease still stops it before its next write.
        if getattr(self, '_sender', None) is not None:
            # The activity sender polls in the background; the agent only reads its verdict.
            return self.revocation is not None
        if self.closed or time.monotonic() - self.last_check < self._poll_interval():
            return False
        return self._poll_revocation()

    def _poll_interval(self):
        return REVOCATION_POLL if getattr(self, '_phase', None) == 'model' else 2

    def _poll_revocation(self):
        """One lease heartbeat (or touch without a lease). True when the turn must stop."""
        self.last_check = time.monotonic()
        lease = self.lease_id
        try:
            pending = next(iter(self._usage_pending.values()), None)
            self.call('heartbeat' if lease else 'touch', **({'model_usage': pending} if pending else {}))
            if pending and self._usage_pending.get(pending['id']) == pending:
                self._usage_pending.pop(pending['id'], None)
            self._unreachable_since = None
            return False
        except ModelError as error:
            if error.code == 'coordination_unavailable':
                if self._is_stopping():
                    # This process is going away, so the journal cannot be reached from here
                    # any more. The turn stops, but as an interrupted one whose successor
                    # resumes it — not as a lease the channel took away. UNREACHABLE_GRACE
                    # is untouched for a healthy process.
                    self.revocation = 'service_restarted'
                    log.info('Coordination stopped with the runtime channel=%s lease=%s',
                             self.binding['channel_id'], self.lease_id)
                    return True
                # One failed request is not a revocation. Writes stay fenced by guard();
                # only a journal that stays unreachable stops the turn.
                self._unreachable_since = self._unreachable_since or self.last_check
                if self.last_check - self._unreachable_since < UNREACHABLE_GRACE:
                    return False
            if lease and error.code in self._DEAD_LEASE and (lease in getattr(self, 'released', ()) or self.lease_id != lease
                                                               or not self.locks_enabled()):
                # The agent released this lease itself (2026-12-13: the Coder released its lease
                # after committing, the heartbeat already in flight came back LEASE_RECOVERY_REQUIRED
                # and the finished, committed turn failed as coordination_lease_lost).
                if self.lease_id == lease:
                    self.lease_id = None
                self.held.pop(lease, None)
                return False
            self.revocation = error.code
            log.warning('Coordination lease lost channel=%s lease=%s code=%s',
                        self.binding['channel_id'], self.lease_id, error.code)
            return True

    def observed(self, name, ok):
        capability = {'Read': 'fs_read', 'Grep': 'fs_read', 'Glob': 'fs_read',
                      'Write': 'fs_write', 'Edit': 'fs_write', 'Bash': 'shell_exec'}.get(name)
        if ok and capability and (capability, ok) not in self.tool_capabilities:
            try:
                self.call('capability', agent_id=self.actor, runtime=self.runtime,
                    target=self.identity.workspace, capability=capability,
                    status='proven' if ok else 'failed', source='devagents_tool_result:' + name,
                    credential_ref='runtime:' + self.identity.id, privilege_level='scoped')
            except ModelError as error:
                now = time.monotonic()
                if error.code != 'coordination_unavailable':
                    raise
                self._unreachable_since = self._unreachable_since or now
                if now - self._unreachable_since >= UNREACHABLE_GRACE:
                    raise
                return  # Leave proof uncached so the next successful observation retries.
            self.tool_capabilities.add((capability, ok))

    def ask(self, arguments):
        if not self.direct_execution and any(l['instance_id'] == self.binding['instance_id'] and l['mode'] == 'write' and l['status'] in {'active', 'revoking'} for l in self.call('snapshot')['state']['leases'].values()):
            raise ModelError('RELEASE_WRITE_LEASE_BEFORE_DECISION', 'Reconcile worktrees and release writes before waiting for user')
        question = str(arguments.get('question', '')).strip()
        if not question:
            raise ModelError('invalid_question', 'Question is required')
        if is_status_chatter(question):
            return question
        category = arguments.get('category', 'EXTERNAL_USER_ONLY_INFORMATION'
                                 if self.direct_execution else 'TECHNICAL_INTERNAL_BLOCKER')
        identifier = arguments.get('decision_id')
        if category in {'SECURITY_AUTHORIZATION', 'DESTRUCTIVE_ACTION_AUTHORIZATION'} and not identifier:
            raise ModelError('decision_id_required', 'Authorization questions require explicit stable IDs')
        key = ' '.join(question.lower().split())
        if self.direct_execution:
            revision = self.call('snapshot')['state'].get('task_revision')
            scoped = f"{self.binding['workflow_id']}:{revision}:{self.actor}:{category}:{identifier or key}"
            identifier = 'question-' + hashlib.sha256(scoped.encode()).hexdigest()[:24]
        elif not identifier:
            identifier = 'question-' + hashlib.sha256(key.encode()).hexdigest()[:24]
        result = self.call('decision', id=identifier, question=question, category=category,
            scope=arguments.get('scope'), discovery_id=arguments.get('discovery_id'),
            blocking_tasks=arguments.get('blocking_tasks', []))
        item = result['decision']
        self.blocked = item['status'] == 'PENDING'
        self.pending_user_decision = item['id'] if self.blocked else None
        # UI renders the one canonical question. Repeated calls expose only reference ID.
        return f'[COORDINATION] Pending decision: {item["id"]}' if item['status'] == 'PENDING' else f'Decision {item["id"]}: {item.get("answer", item["status"])}'

    def canonical_reply(self, reply):
        if self.direct_execution:
            from .agent_workflow import _HEADER

            return _HEADER.sub('', reply, count=1).lstrip()
        from .agent_workflow import _HEADER, ensure_header
        observed = _HEADER.match(reply)
        expected = f"[WF:{self.version}][agent:{self.agent_role}]"
        if observed and observed.group(0).strip() != expected:
            self.call('gate', id='reply-header-' + self.binding['instance_id'],
                kind='WORKFLOW_VERSION_DIAGNOSTIC', result='failed', metadata={
                    'source': 'provider_reply', 'observed': observed.group(0).strip()[:256], 'authoritative': expected})
        if (not self.scheduler or self.scheduler.execution_policy.parse_legacy_reply) and 'BLOCKED_EXECUTION_CAPABILITY' in reply:
            self.blocked = True
        return ensure_header(reply, self.version, self.agent_role)

    def completion_payload(self, status, error_code=None, result=None):
        outcome = ('blocked' if self.blocked or status == 'blocked' else
                   'completed' if status == 'completed' else 'failed')
        data = {'status': outcome, 'error_code': error_code,
                'executor_stopped': (status not in {'interrupted', 'timed_out'}
                                     or error_code in {'model_request_timed_out', 'service_restarted', 'tool_timed_out'})
                                    and 'uncertain' not in str(error_code),
                'failed_before_start': not self.start_acknowledged}
        if isinstance(result, dict) and result.get('retry_after'):
            data['retry_after'] = result['retry_after']   # the journal resumes the task after the reset
        if self.scheduler:
            from dataclasses import asdict
            from .schedulers.models import ExecutionOutcome

            observed = ('cancelled' if status == 'cancelled' and not self.blocked
                        and error_code != 'service_restarted' else outcome)
            policy = self.execution_policy or self.scheduler.execution_policy
            wants_reply = policy.parse_legacy_reply or getattr(policy, 'outcome_reply', False)
            reply = result.get('text') if wants_reply and result else ''
            decision = self.scheduler.on_outcome(ExecutionOutcome(
                observed, self.pending_user_decision, error_code, self.scheduler_assignment, reply or '',
            ))
            data['scheduler_decision'] = asdict(decision)
        if self._usage_pending:
            data['usage_receipts'] = list(self._usage_pending.values())[-600:]
        if result is not None:
            data['result'] = result
        # The receipt is stored (coordination_completions) and replayed until the journal
        # answers it: no credential-shaped text in either (TAGGY-3639).
        from .secret_redaction import redact
        return {'binding': self.binding, 'actor': self.actor, 'delegation': self.delegation, 'data': redact(data)}

    def _task_folder(self):
        from . import task_workspace
        identity = self.identity
        if not identity or identity.ssh_host or identity.sandbox != 'workspace-write':
            return None
        return identity.workspace if task_workspace.task_root(identity.workspace) else None

    def publish_task_folder(self, text):
        """TAGGY-3532 merge-on-publish: a write turn's committed work goes straight to main."""
        from . import task_workspace
        if self.publication_results:
            evidence = '\n'.join(f'- {target} at {sha}' for target, sha in self.publication_results)
            return f'{text}\n\nPublication verified (runtime):\n{evidence}\nDeployment requires separate verification.'
        if self.execution_policy and not self.execution_policy.publish_task_workspace:
            return text
        folder = self._task_folder()
        if not folder or not task_workspace.enabled():
            return text
        try:
            outcome = task_workspace.publish(folder)
        except Exception as error:   # never lose the turn's reply over publication
            log.exception('Task folder publication failed folder=%s', folder)
            outcome = {'pushed': [], 'problems': [f'{folder}: {error}']}
        lines = [f"- pushed {item['commits']} commit(s) of {item['repository']} to {item['target']} at {item['sha'][:12]}"
                 for item in outcome['pushed']] + [f'- NOT published: {problem}' for problem in outcome['problems']]
        for item in outcome['pushed']:
            log.info('Task folder published repo=%s sha=%s', item['repository'], item['sha'])
        return text + ('\n\nTask folder publication (runtime):\n' + '\n'.join(lines) if lines else '')

    def _retire_if_done(self, finished):
        """Delete the task folder once the task is DONE and everything in it is on main."""
        from . import task_workspace
        if self.direct_execution:
            return
        folder = self._task_folder()
        task = ((finished or {}).get('state') or {}).get('task') or {}
        if not folder or task.get('status') != 'DONE':
            return
        try:
            outcome = task_workspace.retire(folder)
            log.info('Task folder retire folder=%s removed=%s problems=%s', folder, outcome['removed'], outcome['problems'])
        except Exception:
            log.exception('Task folder retire failed folder=%s', folder)

    def finish(self, status, error_code=None, result=None):
        if self.closed:
            return
        payload = self.completion_payload(status, error_code, result)
        if self.delegation and self.completion_store:
            with self.completion_store.connection() as db:
                db.execute('INSERT OR REPLACE INTO coordination_completions VALUES(?,?)',
                           (self.binding['dispatch_id'], json.dumps(payload)))
        try:
            finished = self.call('finish', **payload['data'])
        except ModelError as error:
            if not (self._is_stopping() and self.delegation and self.completion_store):
                raise
            # One attempt, then leave the durable receipt for the next process to replay
            # (collaboration recovery reads coordination_completions). Retrying here is what
            # kept the worker alive until systemd SIGKILLed it.
            log.warning('Completion persisted locally for replay channel=%s dispatch=%s code=%s',
                        self.binding['channel_id'], self.binding['dispatch_id'], error.code)
            self.closed = True
            self._authorization = ''
            return
        self._retire_if_done(finished)
        if self.delegation and self.completion_store:
            with self.completion_store.connection() as db:
                db.execute('DELETE FROM coordination_completions WHERE dispatch_id=? AND payload=?',
                           (self.binding['dispatch_id'], json.dumps(payload)))
        self.closed = True
        self._authorization = ''
