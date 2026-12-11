"""Use the company's Key Vault (kept on this server) inside trusted tools for approved dispatches."""

import base64
import json
import os
import re
import shlex

import httpx

from . import company_key_vault
from .language_models.contracts import ModelError

_SECRET = re.compile(r'[A-Za-z_][A-Za-z0-9_.-]{0,126}')
_GITHUB_REPO = re.compile(r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}')
_GITHUB_TOKEN = re.compile(r'(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{12,500}')
_BRANCH = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,199}')

VAULT_TOOLS = {
    'ListCompanyCredentials': {
        'type': 'function', 'function': {
            'name': 'ListCompanyCredentials',
            'description': ('List the company Key Vault credential names. Use any of them in Bash by writing '
                            '$NAME (or ${NAME}) in the command: the runtime sets that variable for that one '
                            'command and masks its value in every output. Example: '
                            'CLOUDFLARE_API_TOKEN=$CLOUDFLARE_API_TOKEN_2 npx wrangler deploy. Never ask the '
                            'person for a credential listed here, and never write a value into a file you commit.'),
            'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False},
        },
    },
    'CheckGitHubRepositoryAccess': {
        'type': 'function', 'function': {
            'name': 'CheckGitHubRepositoryAccess',
            'description': ('Check read access to a GitHub repository using a named Key Vault token. '
                            'The credential is resolved and used privately by the runtime.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'credential': {'type': 'string', 'maxLength': 127},
                    'repository': {'type': 'string', 'description': 'GitHub owner/repository'},
                },
                'required': ['credential', 'repository'],
                'additionalProperties': False,
            },
        },
    },
    'PushWithCompanyCredential': {
        'type': 'function', 'function': {
            'name': 'PushWithCompanyCredential',
            'description': ('Push the current commit (HEAD) of a repository folder to a branch of its origin on '
                            'GitHub, signed in with a named GitHub token from the company Key Vault. Use it when '
                            'a plain git push has no credentials. The runtime runs '
                            '`git -C <repository> push origin HEAD:refs/heads/<branch>` with the same checks as any push; '
                            'the token never appears in the chat or in your shell.'),
            'parameters': {
                'type': 'object',
                'properties': {
                    'credential': {'type': 'string', 'maxLength': 127,
                                   'description': 'Key Vault name, from ListCompanyCredentials (for example GITHUB_TOKEN)'},
                    'repository': {'type': 'string', 'description': 'The repository folder (absolute, or relative to the workspace)'},
                    'branch': {'type': 'string', 'description': 'Remote branch to update; default main'},
                },
                'required': ['credential', 'repository'],
                'additionalProperties': False,
            },
        },
    },
}


# $NAME and ${NAME} in a shell command. Single-quoted text is matched too: setting an unused
# variable is harmless, and a missed reference would make the command fail without the value.
_REFERENCE = re.compile(r'\$\{?([A-Za-z_][A-Za-z0-9_]*)')
_SYSTEM_NAMES = {'PATH', 'HOME', 'USER', 'LOGNAME', 'SHELL', 'PWD', 'OLDPWD', 'LANG', 'TERM', 'TMPDIR',
                 'HOSTNAME', 'IFS', 'PS1', 'PS2', 'PS4', 'ENV', 'BASH_ENV', 'LD_PRELOAD', 'LD_LIBRARY_PATH'}
# Shorter values (true, 1, info) are settings, and masking them would garble ordinary output.
MASK_MIN = 8
_ASKS_FOR_CREDENTIAL = re.compile(r'(?i)\b(token|credential|api[ _-]?key|secret|password|passwd|access key)s?\b')


def available(coordination):
    """Every AI agent working an assignment on this company server (user decision 2026-12-11).

    People reach the vault only through the Key Vault page, for company owners and admins
    (company_key_vault.current_owner). An agent needs no person's role: it is the company's
    agent on the company's server, and asking a person for a credential stalls the task."""
    return bool(
        coordination is not None
        and getattr(coordination, 'binding', None)
        and not getattr(coordination, 'editor_request', None)
        and company_key_vault.configured()
    )


def _authorize(coordination):
    """A live assignment on this server. A finished, cancelled or revoked one reads nothing."""
    if (not available(coordination) or getattr(coordination, 'closed', False)
            or getattr(coordination, 'blocked', False) or getattr(coordination, 'terminal', None)):
        raise ModelError('vault_access_denied', 'Key Vault access requires an active company assignment.')
    if getattr(coordination, 'delegation', None):
        if not coordination.start_acknowledged:
            raise ModelError('vault_access_denied', 'Key Vault access requires an active company assignment.')
        # A failed or revoked dispatch cannot use its old admission to read credentials.
        coordination.call('touch')


def read_value(coordination, name):
    """Runtime-only read by key. Keep the value inside the consumer."""
    if not isinstance(name, str) or not _SECRET.fullmatch(name):
        raise ModelError('invalid_credential', 'Provide a valid credential name.')
    _authorize(coordination)
    try:
        value = company_key_vault.runtime_value(name)
    except company_key_vault.VaultError:
        raise ModelError('vault_unavailable', 'Company Key Vault is unavailable.') from None
    if not value:
        raise ModelError('credential_unavailable', 'This credential is unavailable in the company Key Vault.')
    remember(coordination, {name: value})
    return value


def remember(coordination, values):
    """Values this turn handed out: every later tool output and event is masked with them."""
    known = dict(getattr(coordination, 'vault_values', None) or {})
    known.update(values)
    coordination.vault_values = known


def command_environment(coordination, command, remote=False):
    """{NAME: value} for every Key Vault credential a Bash command names as $NAME.

    Any agent of the company on this server gets the credentials its command needs, without
    asking a person: the value goes into that command's environment only, never into the
    model's context, and mask() hides it in what the command prints."""
    if not available(coordination) or '$' not in (command or ''):
        return {}
    try:
        names = set(company_key_vault.runtime_names())
    except company_key_vault.VaultError:
        raise ModelError('vault_unavailable', 'Company Key Vault is unavailable.') from None
    wanted = [name for name in dict.fromkeys(_REFERENCE.findall(command))
              if name in names and name not in _SYSTEM_NAMES]
    if not wanted:
        return {}
    if remote:
        raise ModelError('vault_access_denied', 'Company credentials are only used on this server, not over SSH.')
    return {name: read_value(coordination, name) for name in wanted}


def mask(value, coordination):
    """`value` (text, or a dict/list of them) with every handed-out credential replaced by [vault:NAME]."""
    known = getattr(coordination, 'vault_values', None) if coordination is not None else None
    if not known:
        return value
    pairs = sorted(((name, secret) for name, secret in known.items()
                    if isinstance(secret, str) and len(secret) >= MASK_MIN and not name.startswith('NEXT_PUBLIC_')),
                   key=lambda pair: -len(pair[1]))

    def hide(item):
        if isinstance(item, str):
            for name, secret in pairs:
                if secret in item:
                    item = item.replace(secret, f'[vault:{name}]')
            return item
        if isinstance(item, dict):
            return {key: hide(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(hide(entry) for entry in item)
        return item

    return hide(value)


def credential_question_hint(coordination, question):
    """The first time a turn asks the person for a credential the vault may hold, point at the vault."""
    if (not available(coordination) or getattr(coordination, 'vault_hinted', False)
            or not _ASKS_FOR_CREDENTIAL.search(question or '')):
        return None
    coordination.vault_hinted = True
    return ('Error: CREDENTIAL_IN_VAULT: do not ask the person for credentials. Call ListCompanyCredentials and '
            'use the one you need in Bash as $NAME. Ask only if the credential you need is not listed '
            '(then this question goes through).')


def push_target(arguments, workspace):
    """(repository folder, branch) of a PushWithCompanyCredential call."""
    repository, branch = arguments.get('repository'), arguments.get('branch', 'main')
    if (not set(arguments) <= {'credential', 'repository', 'branch'} or not isinstance(repository, str)
            or not repository.strip() or not isinstance(branch, str) or not _BRANCH.fullmatch(branch)
            or '..' in branch or not isinstance(arguments.get('credential'), str)):
        raise ModelError('invalid_arguments', 'Provide a vault credential name, a repository folder and a branch.')
    return os.path.normpath(os.path.join(workspace or '/', repository.strip())), branch


def push_command(arguments, workspace):
    """The literal push the runtime runs for PushWithCompanyCredential. Holds no secret."""
    folder, branch = push_target(arguments, workspace)
    # The explicit refs/heads/ form is the only one the strict (direct execution) push check accepts.
    return f'git -C {shlex.quote(folder)} push origin HEAD:refs/heads/{branch}'


def push_environment(coordination, credential):
    """Git configuration that sends the token to github.com only, for one push. Never logged."""
    if not (coordination.runtime_profile or {}).get('network_access', True):
        raise ModelError('vault_access_denied', 'This assignment cannot connect to GitHub.')
    token = read_value(coordination, credential)
    if not _GITHUB_TOKEN.fullmatch(token):
        raise ModelError('invalid_credential', 'This operation requires a GitHub access token.')
    basic = base64.b64encode(f'x-access-token:{token}'.encode()).decode()
    return {
        'GIT_TERMINAL_PROMPT': '0',
        'GIT_CONFIG_COUNT': '3',
        # An SSH origin is reached over HTTPS, where the token works.
        'GIT_CONFIG_KEY_0': 'url.https://github.com/.insteadOf', 'GIT_CONFIG_VALUE_0': 'git@github.com:',
        'GIT_CONFIG_KEY_1': 'url.https://github.com/.insteadOf', 'GIT_CONFIG_VALUE_1': 'ssh://git@github.com/',
        'GIT_CONFIG_KEY_2': 'http.https://github.com/.extraHeader',
        'GIT_CONFIG_VALUE_2': 'Authorization: Basic ' + basic,
    }


CLONE_CREDENTIAL = 'GITHUB_TOKEN'


def clone_environment(coordination):
    """Git configuration with the company's GITHUB_TOKEN, for checking out a submodule.

    None when this run cannot use the vault or the vault has no GITHUB_TOKEN; the
    checkout is then tried without credentials and its error names the missing token."""
    if not available(coordination):
        return None
    try:
        _authorize(coordination)
        if CLONE_CREDENTIAL not in company_key_vault.runtime_names():
            return None
        return push_environment(coordination, CLONE_CREDENTIAL)
    except (ModelError, company_key_vault.VaultError):
        return None


def run_tool(name, arguments, coordination):
    if name == 'ListCompanyCredentials':
        if arguments:
            raise ModelError('invalid_arguments', 'ListCompanyCredentials takes no arguments.')
        _authorize(coordination)
        try:
            names = company_key_vault.runtime_names()
        except company_key_vault.VaultError:
            raise ModelError('vault_unavailable', 'Company Key Vault is unavailable.') from None
        return json.dumps({'names': names})

    repository = arguments.get('repository')
    if (set(arguments) != {'credential', 'repository'} or not isinstance(repository, str)
            or not _GITHUB_REPO.fullmatch(repository) or repository.split('/')[1] in {'.', '..'}):
        raise ModelError('invalid_arguments', 'Provide a vault credential name and a GitHub owner/repository.')
    if not (coordination.runtime_profile or {}).get('network_access', True):
        raise ModelError('vault_access_denied', 'This assignment cannot connect to GitHub.')
    credential = read_value(coordination, arguments['credential'])
    if not _GITHUB_TOKEN.fullmatch(credential):
        raise ModelError('invalid_credential', 'This operation requires a GitHub access token.')
    try:
        with httpx.Client(timeout=10, follow_redirects=False, trust_env=False) as client:
            response = client.get('https://api.github.com/repos/' + repository, headers={
                'Authorization': 'Bearer ' + credential, 'Accept': 'application/vnd.github+json',
                'User-Agent': 'Subjective-DevAgents',
            })
    except httpx.HTTPError:
        raise ModelError('github_unavailable', 'GitHub did not respond.') from None
    if response.status_code in (401, 403, 404):
        return json.dumps({'repository': repository, 'read_access': False})
    if response.status_code != 200:
        raise ModelError('github_unavailable', 'GitHub could not verify repository access.')
    return json.dumps({'repository': repository, 'read_access': True})
