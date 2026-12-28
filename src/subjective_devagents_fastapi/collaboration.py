"""Authoritative, idempotent server dispatch admission; no browser or instance addressing."""
from __future__ import annotations
from dataclasses import replace
import hashlib
import json
import os
import re
import threading
from pathlib import Path
import time


from .channel_coordination import ChannelSession
from .language_models.contracts import ModelError

_admission = threading.RLock()


def validate_hint(hint):
    import re
    if not isinstance(hint, dict) or set(hint) != {'binding'} or not isinstance(hint['binding'], dict) or set(hint['binding']) != {'channel_id', 'dispatch_id'}:
        raise ModelError('runtime_scope_mismatch', 'Wake requests contain dispatch references only')
    if any(not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_:-]{1,256}', value) for value in hint['binding'].values()):
        raise ModelError('runtime_scope_mismatch', 'Invalid wake dispatch reference')


def fetch_assignment(hint):
    import httpx
    validate_hint(hint)
    base = os.environ.get('COORDINATION_CALLBACK_URL', '').rstrip('/')
    token = os.environ.get('SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN', '')
    if not base or not token:
        raise ModelError('coordination_unavailable', 'Existing workflow service authentication is unavailable')
    route = '/internal/collaboration/' + hint['binding']['channel_id'] + '/dispatch/' + hint['binding']['dispatch_id']
    try:
        with httpx.Client(timeout=12, follow_redirects=False, trust_env=False) as client:
            response = client.post(base + route, headers={'X-Workflow-Service-Token': token})
        payload = response.json()
        if response.status_code != 200 or not payload.get('ok'):
            import re
            error = payload.get('error')
            code = error.get('code') if isinstance(error, dict) else None
            # Pass the Chat API's own refusal code on (SCHEDULER_AGENT_UNAVAILABLE, STALE_ASSIGNMENT ...):
            # it decides whether retrying can help. Collapsed into one generic code, a refusal no retry
            # could fix was retried until "not started within 120s" (TAGGY-3575, 2026-12-11).
            if isinstance(code, str) and re.fullmatch(r'[A-Z][A-Z0-9_]{2,63}', code):
                raise ModelError(code, str(error.get('message') or code)[:400])
            raise ModelError('runtime_assignment_unavailable', 'Approved runtime assignment is unavailable')
        job = payload['data']
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise ModelError('coordination_unavailable', 'Cannot retrieve approved runtime assignment') from None
    if any(job.get('binding', {}).get(key) != value for key, value in hint['binding'].items()):
        raise ModelError('runtime_scope_mismatch', 'Authoritative assignment differs from wake reference')
    return job


async def poll_pending_dispatches(service):
    """Recover undelivered wakes through the installed runtime's authenticated callback."""
    import asyncio
    import httpx
    import logging

    log = logging.getLogger(__name__)
    base = os.environ['COORDINATION_CALLBACK_URL'].rstrip('/')
    headers = {'X-Workflow-Service-Token': os.environ['SUBJECTIVE_DEVAGENTS_WORKFLOW_SERVICE_TOKEN']}
    async with httpx.AsyncClient(timeout=10, follow_redirects=False, trust_env=False) as client:
        while True:
            delay = 5
            try:
                response = await client.post(base + '/internal/collaboration/pending', headers=headers)
                response.raise_for_status()
                for binding in response.json()['data']['dispatches']:
                    try:
                        await asyncio.to_thread(execute, service, {'binding': binding})
                    except ModelError as error:
                        if error.code in {'runtime_capacity', 'runtime_busy'}:
                            break
                        log.info('Dispatch pickup declined: %s', error.code)
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
                log.warning('Dispatch pickup unavailable: %s', type(error).__name__)
                delay = 30
            await asyncio.sleep(delay)


def execute(service, payload, _unused=None):
    # Bound unauthenticated wakeups; only the authoritative approved job supplies executable data.
    validate_hint(payload)
    if not _admission.acquire(blocking=False):
        raise ModelError('runtime_busy', 'Runtime admission is already processing a dispatch')
    try:
        job = fetch_assignment(payload)
        return _execute_approved(service, job)
    finally:
        _admission.release()


def _execute_approved(service, job):
    binding, execution = job['binding'], job['execution']
    claims = {**binding, 'owner_id': job['owner_id']}
    profile = execution['agents'][binding['agent_id']]
    if profile.get('company_id') != os.environ.get('COORDINATION_COMPANY_ID'):
        raise ModelError('runtime_scope_mismatch', 'Runtime company differs from installation')
    from .schedulers import configured_registry
    from .schedulers.models import Assignment, SchedulerError, SchedulerPin
    pin = execution.get('scheduler')
    scheduler = None
    if pin:
        try:
            scheduler = configured_registry().lookup(SchedulerPin(**pin))
        except SchedulerError as error:
            raise ModelError(error.code, str(error)) from None
    model = service.backend.model
    with _admission:
        with model.store.connection() as db:
            row = db.execute('SELECT conversation_id FROM collaboration_dispatches WHERE dispatch_id=?', (binding['dispatch_id'],)).fetchone()
        if row:
            conversation_id = row['conversation_id']
            conversation = model.store.conversation(conversation_id)
            if conversation['active_turn_id']:
                return {'ok': True, 'turn_id': conversation['active_turn_id'], 'reused': True}
            with model.store.connection() as db:
                previous = db.execute('SELECT id FROM turns WHERE conversation_id=? AND request_id=?',
                    (conversation_id, binding['dispatch_id'])).fetchone()
            if previous:
                return {'ok': True, 'turn_id': previous['id'], 'reused': True}
        else:
            conversation_id = None
        capacity = model.capacity() if hasattr(model, 'capacity') else {'available': 1}
        if capacity['available'] <= 0:
            # Refuse instead of accepting into a hidden in-process queue: the journal then
            # shows the dispatch waiting for capacity rather than failing to start.
            raise ModelError('runtime_capacity', 'The runtime is draining for a restart; this dispatch waits until it is back'
                             if capacity.get('draining') else f"All {capacity.get('workers')} runtime workers are busy")
        # Profiles can select a configured provider/model, never arbitrary workspaces/accounts/URLs.
        workspace = service._default_workspace(profile['provider'])
        if job.get('workspace'):
            base = Path(workspace).resolve()
            pinned = Path(job['workspace']).resolve()
            if not pinned.is_relative_to(base) or not pinned.is_dir():
                raise ModelError('WORKSPACE_CHANGED', 'Original task workspace is unavailable under the authorized root')
            workspace = str(pinned)
        base_workspace = workspace
        from . import task_workspace
        if task_workspace.task_root(workspace):
            # A task already pinned to its folder: resolve the account on the shared base.
            base_workspace = str(task_workspace.task_root(workspace)[0])
        identity = service.backend.identity({'provider': profile['provider'], 'model': profile.get('model', ''),
            'workspace': base_workspace}, execution_required=True)
        if scheduler and scheduler.execution_policy.direct_prompt and (
            identity.provider != profile['provider'] or profile.get('model') and identity.model != profile['model']
        ):
            raise ModelError('SCHEDULER_AGENT_UNAVAILABLE', 'Configured provider or model is unavailable')
        if identity.strategy != 'api_agent' or identity.ssh_host:
            raise ModelError('coordinated_runtime_required', 'Collaboration requires a local runtime with per-tool fencing')
        editor_request_id = execution.get('editor_request_id')
        if not editor_request_id and not job.get('workspace') and task_workspace.enabled():
            # A new task gets its own folder; start() records it and later dispatches are pinned there.
            workspace = str(task_workspace.create(base_workspace, task_workspace.folder_name(
                base_workspace, binding, str(execution.get('prompt') or ''))))
        if workspace != identity.workspace:
            identifier = 'task-' + hashlib.sha256(f'{identity.id}\x1f{workspace}'.encode()).hexdigest()[:40]
            identity = replace(identity, id=identifier, workspace=workspace)
            try:
                model.identities.register_runtime(identity)
            except ValueError:
                raise ModelError('invalid_runtime_identity', 'Task workspace identity is invalid') from None
        assignment = execution.get('runtime_assignment') or execution.get('assignment_brief') or execution['prompt']
        direct = bool(scheduler and scheduler.execution_policy.direct_prompt)
        solo = bool(scheduler and scheduler.metadata.id == 'legacy_multi_agent'
                    and len(execution['agents']) == 1 and not execution.get('manager_agent_id'))
        if direct:
            assignment = addressed_assignment(assignment, profile, binding['agent_id'])
        selected, requirements = select_runtime(
            profile, identity, assignment, stage=execution.get('authorized_stage'),
            capabilities=execution.get('required_runtime_capabilities'),
            grants=execution.get('authorized_runtime_capabilities'), direct=direct or solo,
            editor=bool(editor_request_id))
        if selected.sandbox != identity.sandbox:
            identifier = 'readonly-' + hashlib.sha256(identity.id.encode()).hexdigest()
            identity = replace(identity, id=identifier, sandbox='read-only')
            try:
                model.identities.register_runtime(identity)
            except ValueError:
                raise ModelError('invalid_runtime_identity', 'Read-only execution identity is invalid') from None
        from . import agent_workflow
        channel = ChannelSession(binding, binding['agent_id'], '')
        channel.delegation = {k: claims[k] for k in ('channel_id', 'dispatch_id', 'instance_id', 'workflow_id', 'agent_id', 'owner_id')}
        channel.successor_available = True
        if editor_request_id:
            channel.editor_request = (editor_request_id, profile['company_id'], claims['owner_id'],
                                      binding['agent_id'], binding['channel_id'])
        channel.verification = selected.sandbox == 'read-only' and (selected.test_exec or selected.build_exec)
        channel.scheduler = scheduler
        settings = execution.get('scheduler_parameters')
        channel.scheduler_parameters = ({key: value for key, value in settings.items()
                                         if isinstance(key, str) and isinstance(value, str)}
                                        if isinstance(settings, dict) else {})
        if scheduler:
            stage = execution.get('scheduler_stage')
            channel.scheduler_assignment = Assignment(
                binding['agent_id'], execution.get('manager_agent_id'),
                tuple((agent, tuple(str(name) for name in (entry.get('display_name'), entry.get('handle'), agent) if name))
                      for agent, entry in execution['agents'].items()),
                stage=stage if isinstance(stage, str) else '',
                parameters=tuple(sorted(channel.scheduler_parameters.items())),
            )
        channel.runtime_profile = {**selected.as_dict(), 'node_versions': list(selected.node_versions),
                                   'python_versions': list(selected.python_versions),
                                   'requirements': requirements.summary()}
        # Never pinned: every dispatch loads the company's CURRENT published workflow. The
        # channel's version is only the floor (the newest one already proven); an older load is
        # refused (WORKFLOW_VERSION_MISMATCH) and its successor reloads.
        known = channel.call('snapshot')['state'].get('workflow_version')
        try:
            loaded = agent_workflow.resolve_current(profile['company_id'], known)
        except agent_workflow.WorkflowVersionMismatch as error:
            raise ModelError('WORKFLOW_VERSION_MISMATCH', str(error)) from None
        export = loaded['export']
        channel.workflow_meta = {'workflow_source': loaded['source'], 'workflow_digest': loaded['digest'],
                                 'workflow_loaded_at': loaded['loaded_at']}
        if direct or solo and not profile.get('role_file'):
            channel.security_policy = agent_workflow.direct_security_policy(export)
            agent_role = binding['agent_id']
            prompt = execution['prompt']
        else:
            folder = agent_workflow.materialize(export, profile['company_id'], agent_workflow.workflow_root(service.app_home))
            definition = agent_workflow.compose_definition(export, profile, folder)
            from .deploy_methods import facts_block

            instruction = execution['prompt']
            if scheduler:
                instruction += channel.execution_policy.prompt_suffix
            prompt = agent_workflow.wrap_turn(definition, instruction + (
                facts_block(execution['prompt']) if not identity.ssh_host else ''))
            agent_role = agent_workflow.agent_id_for(profile['role_file'])
        if conversation_id is None:
            conversation_id = model.create(identity.id)['id']
            with model.store.connection() as db:
                db.execute('INSERT INTO collaboration_dispatches VALUES(?,?)', (binding['dispatch_id'], conversation_id))
        # Callback identity is resolved from the approved job; the existing service token stays in process env.
        channel.fence_root = str(Path(model.store.path).parent / 'mutation-fences')
        channel.defer_start(identity, export['version']['version'], agent_role)
        attachments = load_attachments(service, execution['attachment_ref'], claims['owner_id']) if execution.get('attachment_ref') else ()
        turn = model.submit(conversation_id, prompt, binding['dispatch_id'], timeout=1800, attachments=attachments, coordination=channel)
        return {'ok': True, 'turn_id': turn['id']}


def addressed_assignment(assignment, profile, agent_id):
    """Resolve runtime capability intent from the selected agent's human instruction."""
    names = sorted({str(value).lstrip('@') for value in
                    (profile.get('display_name'), profile.get('handle'), agent_id) if value},
                   key=lambda name: (-len(name), name))
    prefix = (r'^\s*(?:(?:hi|hey|hello)[\s,]+)?@(?:' + '|'.join(map(re.escape, names))
              + r')(?![\w-])[\s,:—–-]+')
    instruction = re.sub(prefix, '', assignment, count=1, flags=re.IGNORECASE)
    if instruction == assignment:
        plain_prefix = r'^\s*(?:' + '|'.join(map(re.escape, names)) + r')\s*[,:]\s*'
        instruction = re.sub(plain_prefix, '', assignment, count=1, flags=re.IGNORECASE)
    instruction = instruction.strip()
    return re.sub(r'^(?:please\s+)?(?:can|could|would|will) you\s+', '', instruction,
                  count=1, flags=re.IGNORECASE)


def widen(requirements, wanted, profiles, grants):
    """Ask for more capability, but only what the agent is granted and a profile offers.

    select_profile deliberately returns the least-privileged compatible profile, so a
    requirement the contract did not mention is a capability the dispatch will not have —
    the agent finds out when guard() refuses its first vitest or git push. Widening is
    bounded on both sides, so it can never turn a runnable dispatch into
    BLOCKED_NO_COMPATIBLE_RUNTIME: a capability the agent is not granted, or that no host
    profile offers, is left alone and still refused with its usual reason.
    """
    from .runtime_profiles import CAPABILITY_ALIASES, RUNTIME_CAPABILITIES

    permitted = None if grants is None else {CAPABILITY_ALIASES.get(name, name) for name in grants}
    held = requirements.runtime_capabilities()
    flags = {'fs_write': 'write', 'test_exec': 'test_exec', 'build_exec': 'build_exec',
             'browser_exec': 'browser_exec'}
    for name in sorted({CAPABILITY_ALIASES.get(name, name) for name in wanted}):
        if name not in RUNTIME_CAPABILITIES or name in held:
            continue
        if permitted is not None and name not in permitted:
            continue
        if not any(getattr(candidate, name, False) for candidate in profiles):
            continue
        if name in flags:
            setattr(requirements, flags[name], True)
        else:
            requirements.capabilities = requirements.capabilities | {name}
    return requirements


def select_runtime(profile, identity, assignment, *, stage=None, capabilities=None, grants=None, direct=False,
                   editor=False):
    """Match stage requirements against authorized host profiles before any model call."""
    from .runtime_profiles import Requirements, RuntimeProfile, available_profiles, requirements_for, select_profile
    if editor:
        # Editor turns only read an authorized snapshot and return a proposal. The editor owns the save.
        return RuntimeProfile(identity.id + ':editor', 'read-only', (), fs_read=False, git_read=False,
                              shell_exec=False, network_access=False), Requirements(capabilities=frozenset())
    sandbox = 'workspace-write' if profile.get('mode') == 'write' and identity.sandbox == 'workspace-write' else 'read-only'
    requirements = requirements_for(assignment, None if identity.ssh_host else identity.workspace,
                                    stage=stage, capabilities=capabilities)
    profiles = available_profiles(identity.id, sandbox, verify_allowed=True)
    if identity.allowed_tools:
        tools = set(identity.allowed_tools)
        bash = 'Bash' in tools
        profiles = [replace(candidate, fs_read=bash or bool(tools & {'Read', 'Grep', 'Glob'}),
                            fs_write=candidate.fs_write and (bash or bool(tools & {'Write', 'Edit'})),
                            git_read=candidate.git_read and bash, git_write=candidate.git_write and bash,
                            shell_exec=candidate.shell_exec and bash, test_exec=candidate.test_exec and bash,
                            build_exec=candidate.build_exec and bash, browser_exec=candidate.browser_exec and bash)
                    for candidate in profiles]
    if capabilities is not None:
        # A stage contract is a floor, not a ceiling: "run the tests, then push" is a
        # publication dispatch, whose contract is git_write alone, so the tests it was
        # asked for had no runtime to run in.
        asked = requirements_for(assignment, None if identity.ssh_host else identity.workspace)
        requirements = widen(requirements, asked.runtime_capabilities(), profiles, grants)
        requirements.node_majors |= asked.node_majors
        for major, source in asked.node_sources.items():
            requirements.node_sources.setdefault(major, source)
    if direct:
        # One agent does every part of the task under a direct scheduler, and re-deriving
        # least privilege from each message cost it the tools the task still needs: a
        # "go ahead" after a plan left it read-only, with no test execution and no
        # git_write. Its authorization is the agent's grants, not the latest sentence.
        requirements = widen(requirements, grants or (), profiles, grants)
    if requirements.test_exec:
        # A dispatch that runs tests may need a browser for them, and finding out from a
        # refused `npx playwright test` halfway through the turn stopped the task. widen()
        # leaves it alone where no host profile offers a browser or the agent lacks the grant.
        requirements = widen(requirements, ('browser_exec',), profiles, grants)
    if direct and sandbox == 'workspace-write' and (grants is None or 'fs_write' in grants):
        # Keep authorized tools available during investigation, even if the latest turn
        # does not explicitly repeat the original request to edit the workspace.
        writers = [candidate for candidate in profiles if candidate.sandbox == sandbox and candidate.fs_write]
        if writers:
            profiles = writers
    return select_profile(requirements, profiles, grants=grants), requirements


# The journal's answer settles the receipt: the execution is over or not this runtime's.
REPLAY_SETTLED = frozenset({'INSTANCE_NOT_RUNNING', 'DISPATCH_NOT_RUNNING', 'DISPATCH_ALREADY_STARTED',
                            'STALE_ASSIGNMENT', 'DISPATCH_NOT_FOUND', 'not_a_member'})
# The journal refuses this receipt as written, and the same bytes will be refused again.
# These used to be retried every second, forever: five receipts in one channel sent ~290,000
# refused requests a day for over a week (SECRET_VALUE_REJECTED, TAGGY-3639).
REPLAY_PERMANENT = frozenset({'SECRET_VALUE_REJECTED', 'SECRET_FIELD_REJECTED', 'INVALID_COORDINATION'})
REPLAY_BACKOFF_FIRST = 5.0      # seconds after the first failed replay
REPLAY_BACKOFF_MAX = 600.0      # doubling up to ten minutes per receipt


def _replay_log():
    import logging
    return logging.getLogger(__name__)


def _dead_letter(store, row, payload_text, code, now):
    with store.connection() as db:
        db.execute('INSERT INTO coordination_completions_dead VALUES(?,?,?,?)',
                   (row['dispatch_id'], payload_text, code, now))
        db.execute('DELETE FROM coordination_completions WHERE dispatch_id=? AND payload=?',
                   (row['dispatch_id'], row['payload']))
        db.execute('DELETE FROM coordination_completion_retries WHERE dispatch_id=?', (row['dispatch_id'],))


def _settle(store, row):
    with store.connection() as db:
        db.execute('DELETE FROM coordination_completions WHERE dispatch_id=? AND payload=?',
                   (row['dispatch_id'], row['payload']))
        db.execute('DELETE FROM coordination_completion_retries WHERE dispatch_id=?', (row['dispatch_id'],))


def _defer(store, row, code, now):
    attempts = int(row['attempts'] or 0) + 1
    delay = min(REPLAY_BACKOFF_MAX, REPLAY_BACKOFF_FIRST * 2 ** (attempts - 1))
    with store.connection() as db:
        db.execute('INSERT INTO coordination_completion_retries VALUES(?,?,?,?) ON CONFLICT(dispatch_id) DO UPDATE '
                   'SET attempts=excluded.attempts,next_attempt_at=excluded.next_attempt_at,last_code=excluded.last_code',
                   (row['dispatch_id'], attempts, now + delay, str(code)[:120]))
    return attempts, delay


def replay_completions(store, *, clock=time.time):
    """Retry committed worker results after transient chat outages or a runtime restart.

    Called every second. Each receipt has its own schedule: a failed replay waits 5 s, then
    doubles up to 10 min. A receipt the journal refuses for good (REPLAY_PERMANENT) moves to
    coordination_completions_dead with one log line. Receipts stored before redaction existed
    are redacted before they are sent. Logs carry ids and codes only, never the receipt.
    """
    from .secret_redaction import redact
    now = clock()
    with store.connection() as db:
        rows = db.execute('SELECT c.dispatch_id, c.payload, r.attempts, r.next_attempt_at '
                          'FROM coordination_completions c '
                          'LEFT JOIN coordination_completion_retries r ON r.dispatch_id = c.dispatch_id').fetchall()
    for row in rows:
        if row['next_attempt_at'] is not None and row['next_attempt_at'] > now:
            continue
        try:
            payload = redact(json.loads(row['payload']))
            channel = ChannelSession(payload['binding'], payload['actor'], '')
            channel.delegation = payload['delegation']
            data = payload['data']
        except (ValueError, TypeError, KeyError):
            # Unreadable receipt: it can never be sent. Kept as it is for an operator.
            _dead_letter(store, row, row['payload'], 'INVALID_RECEIPT', now)
            _replay_log().error('Completion receipt unreadable; moved to dead letters dispatch=%s', row['dispatch_id'])
            continue
        try:
            channel.call('finish', **data)
        except ModelError as error:
            if error.code in REPLAY_PERMANENT:
                _dead_letter(store, row, json.dumps(payload), error.code, now)
                _replay_log().error('Completion refused for good; moved to dead letters dispatch=%s channel=%s code=%s',
                                    row['dispatch_id'], payload['binding'].get('channel_id'), error.code)
                continue
            if error.code not in REPLAY_SETTLED:
                attempts, delay = _defer(store, row, error.code, now)
                _replay_log().warning('Completion replay failed dispatch=%s channel=%s code=%s attempt=%d next_in=%ds',
                                      row['dispatch_id'], payload['binding'].get('channel_id'), error.code,
                                      attempts, int(delay))
                continue
        except Exception as error:  # noqa: BLE001 - one receipt never stops the others
            attempts, delay = _defer(store, row, type(error).__name__, now)
            _replay_log().warning('Completion replay errored dispatch=%s error=%s attempt=%d next_in=%ds',
                                  row['dispatch_id'], type(error).__name__, attempts, int(delay))
            continue
        _settle(store, row)


def save_attachments(service, files, owner_id):
    """Persist images on the runtime host; chat jobs keep only an owner-checked reference."""
    import uuid
    from .language_models.contracts import MAX_ATTACHMENTS
    if not isinstance(files, list) or not 0 < len(files) <= MAX_ATTACHMENTS:
        raise ModelError('invalid_attachment', 'A bounded list of images is required')
    service.backend.attachments(files)  # Apply the same size/type checks as ordinary sends.
    folder = Path(service.app_home) / 'collaboration-attachments'
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    reference = str(uuid.uuid4())
    descriptor = os.open(folder / (reference + '.json'), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump({'owner_id': owner_id, 'files': files}, stream)
    return reference


def load_attachments(service, reference, owner_id):
    import re
    if not isinstance(reference, str) or not re.fullmatch(r'[a-f0-9-]{36}', reference):
        raise ModelError('invalid_attachment', 'Invalid durable attachment reference')
    try:
        record = json.loads((Path(service.app_home) / 'collaboration-attachments' / (reference + '.json')).read_text())
    except (OSError, ValueError):
        raise ModelError('invalid_attachment', 'Durable attachments are unavailable') from None
    if record.get('owner_id') != owner_id:
        raise ModelError('runtime_scope_mismatch', 'Attachments belong to another requester')
    return service.backend.attachments(record['files'])
