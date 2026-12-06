"""Use company vault credentials inside trusted tools for approved dispatches."""

import ctypes
import json
import os
import re
import sys
from urllib.parse import quote

import httpx

from .agent_workflow import workflow_api
from .language_models.contracts import ModelError

_SECRET = re.compile(r'[A-Za-z_][A-Za-z0-9_.-]{0,126}')
_GITHUB_REPO = re.compile(r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}')
_GITHUB_TOKEN = re.compile(r'(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{12,500}')
_RUNTIME_TOKEN = ''
_TOKEN_VARIABLE = 'SUBJECTIVE_KEY_VAULT_RUNTIME_TOKEN'
_PR_SET_DUMPABLE = 4

VAULT_TOOLS = {
    'ListCompanyCredentials': {
        'type': 'function', 'function': {
            'name': 'ListCompanyCredentials',
            'description': 'List available company Key Vault credential names for this assignment.',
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
}


def seal_runtime_token():
    """Keep the installed company token out of subprocess environments and /proc."""
    global _RUNTIME_TOKEN
    token = os.environ.pop(_TOKEN_VARIABLE, '')
    if not re.fullmatch(r'[A-Za-z0-9_-]{32,256}', token) or sys.platform != 'linux':
        return
    try:
        # Bash tools may have the service UID. Non-dumpable stops them reading
        # the exec-time environment via /proc even after os.environ.pop().
        if ctypes.CDLL(None).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) == 0:
            _RUNTIME_TOKEN = token
    except (AttributeError, OSError):
        return


def available(coordination):
    return bool(
        getattr(coordination, 'delegation', None)
        and not getattr(coordination, 'editor_request', None)
        and os.environ.get('COORDINATION_COMPANY_ID')
        and _RUNTIME_TOKEN
    )


def _request(coordination, name=None):
    if (not available(coordination) or not coordination.start_acknowledged
            or coordination.closed or coordination.blocked or coordination.terminal):
        raise ModelError('vault_access_denied', 'Key Vault access requires an active company assignment.')
    base = workflow_api()
    if not base.startswith('https://'):
        raise ModelError('vault_unavailable', 'Company Key Vault is unavailable.')
    # A failed or revoked dispatch cannot use its old approval to read credentials.
    coordination.call('touch')
    company = quote(os.environ['COORDINATION_COMPANY_ID'], safe='')
    url = f'{base}/companies/{company}/key-vault-runtime'
    owner = coordination.delegation['owner_id']
    body = {'owner': owner, **({'name': name} if name else {})}
    try:
        with httpx.Client(timeout=10, follow_redirects=False, trust_env=False) as client:
            response = client.post(url, json=body, headers={
                'X-Key-Vault-Runtime-Token': _RUNTIME_TOKEN,
                'User-Agent': 'Mozilla/5.0 (Subjective vault runtime)',
            })
            if response.status_code in (401, 403):
                raise ModelError('vault_access_denied', 'Only an active company owner or admin can authorize vault access.')
            if response.status_code == 404 and name:
                raise ModelError('credential_unavailable', 'This credential is unavailable in the company Key Vault.')
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError('Invalid vault response')
            return payload
    except (httpx.HTTPError, ValueError):
        raise ModelError('vault_unavailable', 'Company Key Vault is unavailable.') from None


def read_value(coordination, name):
    """Runtime-only read by key. Keep the value inside the consumer."""
    if not isinstance(name, str) or not _SECRET.fullmatch(name):
        raise ModelError('invalid_credential', 'Provide a valid credential name.')
    value = _request(coordination, name).get('value')
    if not isinstance(value, str) or not value:
        raise ModelError('vault_unavailable', 'Company Key Vault returned an invalid response.')
    return value


def run_tool(name, arguments, coordination):
    if name == 'ListCompanyCredentials':
        if arguments:
            raise ModelError('invalid_arguments', 'ListCompanyCredentials takes no arguments.')
        names = _request(coordination).get('names')
        if not isinstance(names, list):
            raise ModelError('vault_unavailable', 'Company Key Vault returned an invalid response.')
        return json.dumps({'names': [item for item in names if isinstance(item, str) and _SECRET.fullmatch(item)]})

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
