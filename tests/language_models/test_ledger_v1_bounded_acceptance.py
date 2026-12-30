"""TAGGY-3670 end to end: ledger_v1 keeps its ledger over turns and stops instead of looping.

Real Chat API journal and queue, real DevAgents worker, fences, git and shell; scripted model.
"""
import asyncio
import subprocess

import pytest

from bounded_harness import World, last, workspace
from subjective_devagents_fastapi.schedulers.api import catalog

PIN = {'id': 'ledger_v1', 'version': '1.0.0'}


def criteria(*names, **extra):
    return [{'id': name, 'text': f'{name}.txt says {name}', 'check': f'grep -qx {name} {name}.txt', **extra} for name in names]


def plan(items, goal='the files say their names', **extra):
    return ('Ledger', {'action': 'plan', 'goal': goal, 'steps': ['write the files'], 'size': 'small', 'criteria': items, **extra})


def write(name, content=None):
    return ('Write', {'file_path': f'{name}.txt', 'content': f'{content or name}\n'})


@pytest.fixture
def world(tmp_path, monkeypatch):
    made = []

    def make(**options):
        made.append(World(tmp_path, monkeypatch, **options))
        return made[-1]
    yield make
    for item in made:
        item.close()


async def until_limit():
    await asyncio.sleep(0.4)


def ledger(chat):
    return chat.task['scheduler_state']['state']


def test_1_context_handoff_keeps_ledger_attempts_evidence_and_open_criteria(world):
    chat_world, notes = world(turn_seconds=1.5), []

    async def reply(messages, turn, call):
        if turn == 1:
            if call <= 3:
                return [plan(criteria('one', 'two')), write('one'), 'Done.'][call - 1]
            await until_limit()
            return ('Read', {'file_path': 'one.txt'})
        notes.append(messages[0]['content'])
        return [write('two'), 'Done: both files.'][call - 1]
    chat = chat_world.chat('ledger_v1', reply, publish='off')
    chat.say('Claude, write one.txt and two.txt')
    chat.settle()
    assert [item['status'] for item in chat.dispatches] == ['FAILED', 'COMPLETED']
    assert chat.dispatches[0]['failure_code'] == 'CONTEXT_HANDOFF'
    assert "This task's ledger (turn 2" in notes[0] and '1 of 8 check attempts' in notes[0]
    assert '- one [test] passed' in notes[0] and '- two [test] failed' in notes[0]
    kept = ledger(chat)
    assert (kept['attempts'], kept['turns']) == (2, 2) and chat.task['scheduler_state']['scheduler'] == PIN
    assert {key: item['status'] for key, item in kept['status'].items()} == {'one': 'passed', 'two': 'passed'}
    assert '[pass] one' in chat.text() and chat.task['status'] == 'DONE'


def test_2_exhausted_attempts_reach_a_controlled_outcome(world):
    names = [f'n{i}' for i in range(10)]

    async def reply(messages, turn, call):
        if turn == 1 and call == 1:
            return plan(criteria(*names))
        done = len([m for m in messages if 'The runtime ran your checks' in str(m['content'])])
        if last(messages, 'assistant').startswith('Done') or call == 2:
            return write(names[done])
        return 'Done.'
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say('Claude, write the ten files')
    chat.settle()
    assert [item['status'] for item in chat.dispatches] == ['BLOCKED']
    assert chat.dispatches[0]['failure_reason'] == 'LEDGER_ATTEMPTS_EXHAUSTED'
    assert chat.task['status'] == 'BLOCKED' and chat.text().startswith('BLOCKED: checks still fail after 8 attempts')
    calls = chat.calls
    chat.settle()   # nothing else is queued
    assert chat.calls == calls and len(chat.dispatches) == 1


def test_3_publish_attempts_hold_across_turns(world):
    async def reply(messages, turn, call):
        # Never commits. Each turn changes a file, so it is the publish limit that ends the task.
        if turn == 1 and call == 1:
            return plan(criteria('one'))
        if call == (2 if turn == 1 else 1):
            return write('one') if turn == 1 else write(f'extra{turn}')
        if call <= (4 if turn == 1 else 2):
            return 'Done.'
        await until_limit()
        return ('Read', {'file_path': 'one.txt'})
    chat = world(turn_seconds=1.5).chat('ledger_v1', reply, publish='commit')
    chat.say('Claude, write one.txt and commit it')
    chat.settle()
    assert [item['failure_reason'] for item in chat.dispatches] == ['context_handoff', 'context_handoff', 'LEDGER_PUBLISH_FAILED']
    assert ledger(chat)['publish_attempts'] == 3 and 'Uncommitted changes' in chat.text()


def test_4_turns_without_progress_are_not_dispatched_forever(world):
    async def reply(messages, turn, call):
        await until_limit()
        return plan(criteria('one')) if turn == 1 and call == 1 else ('Read', {'file_path': 'value.txt'})
    chat = world(turn_seconds=1.2).chat('ledger_v1', reply, publish='off')
    chat.say('Claude, write one.txt')
    chat.settle(max_dispatches=8)
    # The first turn recorded the plan; the next two changed nothing.
    assert [item['failure_reason'] for item in chat.dispatches] == ['context_handoff', 'context_handoff', 'LEDGER_NO_PROGRESS']
    assert 'turns in a row changed no file' in chat.text() and chat.task['status'] == 'BLOCKED'


PAGE = 'Claude, the Download page of our dashboard says "Sign in to Download" although I am signed in. Fix it.'
PAGE_CRITERIA = [
    {'id': 'unit', 'text': 'the page passes the session', 'check': 'grep -qx session page.txt', 'kind': 'test'},
    {'id': 'live', 'text': 'the revision is deployed', 'check': 'git rev-parse HEAD', 'kind': 'deployment'},
    {'id': 'page', 'text': 'a signed-in user sees the downloads in the dashboard', 'check': None, 'kind': 'acceptance'}]


def page_agent(messages, turn, call):
    if turn == 1:
        return [plan(PAGE_CRITERIA[:2]), plan(PAGE_CRITERIA), write('page', 'session'),
                'Fixed, tested and deployed.'][call - 1]
    if turn == 2:
        return ['It should work now.', ('Write', {'file_path': 'bridge.txt', 'content': 'retry\n'}),
                'The embedded page asked once and lost the answer; it now retries.'][call - 1]
    return 'Good to hear.'


def test_5_passing_checks_do_not_make_an_unverified_browser_criterion_done(world):
    refused = []

    def reply(messages, turn, call):
        if call == 2:
            refused.append(last(messages, 'tool'))
        return page_agent(messages, turn, call)
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say(PAGE)
    chat.settle()
    assert refused[0].startswith('Error: LEDGER_ACCEPTANCE_REQUIRED')
    task, text = chat.task, chat.text()
    assert task['status'] == 'WAITING_USER' and task['scheduler_outcome'] == 'needs_input'
    assert 'a signed-in user sees the downloads' in task['mandatory_user_input']['question']
    assert 'NOT VERIFIED YET' in text and 'Execution: finished, not verified' in text and '[pass] unit' in text and '[NOT VERIFIED, for you to check] page' in text
    assert ledger(chat)['status']['page']['status'] == 'unverified'


def test_6_problem_not_fixed_reopens_the_criterion_and_keeps_the_evidence(world):
    notes = {}

    def reply(messages, turn, call):
        notes.setdefault(turn, messages[0]['content'])
        if turn == 2 and call == 2:
            assert 'problem not fixed' in last(messages)   # "should work" without a change is sent back
        return page_agent(messages, turn, call)
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say(PAGE)
    chat.settle()
    revision, folder, first = chat.task['revision'], workspace(chat), ledger(chat)
    chat.say('problem not fixed')
    chat.settle()
    kept = ledger(chat)
    assert '- page [acceptance] reopened' in notes[2] and '- unit [test] passed' in notes[2]
    assert chat.task['revision'] == revision and workspace(chat) == folder   # same task, same files
    assert kept['total_attempts'] == first['total_attempts'] + 1 and kept['attempts'] == 1
    assert kept['original'] == first['original'] and kept['reports'][0]['text'] == 'problem not fixed'
    assert any('still fails: problem not fixed' in line for line in kept['history'])
    assert (folder / 'page.txt').read_text() == 'session\n' and (folder / 'bridge.txt').exists()
    assert chat.task['status'] == 'WAITING_USER'   # changed, and again only the person can tell
    # Only the person's own confirmation completes it.
    chat.say('it works now, thanks')
    chat.settle()
    assert chat.task['status'] == 'DONE', chat.text()


def test_6b_failure_reported_after_done_continues_from_the_delivered_ledger(world):
    notes = []

    def reply(messages, turn, call):
        if turn == 1:
            return [plan(criteria('one')), write('one'), 'Done.'][call - 1]
        notes.append(messages[0]['content'])
        return [write('more'), 'Found another place and fixed it.'][call - 1] if turn == 2 else 'A changelog is a list of changes.'
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say('Claude, write one.txt')
    chat.settle()
    assert chat.task['status'] == 'DONE' and chat.task['revision'] == '1'
    chat.say('still not fixed')
    chat.settle()
    assert chat.task['revision'] == '2' and '- one [test] passed' in notes[0] and '- reported [acceptance] reopened' in notes[0]
    assert chat.task['status'] == 'WAITING_USER'


def test_6c_an_unrelated_request_after_done_starts_a_new_ledger(world):
    notes = []

    def reply(messages, turn, call):
        if turn == 1:
            return [plan(criteria('one')), write('one'), 'Done.'][call - 1]
        notes.append(messages[0]['content'])
        return [plan(criteria('two')), write('two'), 'Done.'][call - 1]
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say('Claude, write one.txt')
    chat.settle()
    chat.say('now write two.txt')
    chat.settle()
    assert "This task's ledger" not in notes[0] and chat.task['status'] == 'DONE'
    assert [item['id'] for item in ledger(chat)['ledger']['criteria']] == ['two']


def test_7_concurrent_strategies_keep_their_own_state_pin_and_policy(world):
    seen = {'ledger_v1': [], 'simple_v1': [], 'crew_v1': []}
    shared = world(turn_seconds=1.2)

    def idle_ledger(messages, turn, call):
        seen['ledger_v1'].append(messages[0]['content'])
        return _slow(plan(criteria('one')) if turn == 1 and call == 1 else ('Read', {'file_path': 'value.txt'}))

    def simple(messages, turn, call):
        seen['simple_v1'].append(messages[0]['content'])
        return [write('simple'), 'Wrote simple.txt.'][call - 1]

    def crew(messages, turn, call):
        seen['crew_v1'].append(messages[0]['content'])
        return [plan(criteria('crew')), write('crew'), 'Built.\nHANDOFF: review'][min(call, 3) - 1]
    chats = [shared.chat('ledger_v1', idle_ledger, publish='off'), shared.chat('simple_v1', simple),
             shared.chat('crew_v1', crew, builder='ai_coder', publish='off')]
    for chat in chats:
        chat.say('Claude, write the file')
    shared.settle(chats, limit=60)
    for chat in chats:
        assert {item['scheduler']['id'] for item in chat.dispatches} == {chat.scheduler}
        assert chat.state['scheduler_preference'] == chat.scheduler
    one, two, three = chats
    assert one.dispatches[-1]['failure_reason'] == 'LEDGER_NO_PROGRESS'
    assert [item['status'] for item in two.dispatches] == ['COMPLETED'] and two.task['status'] == 'DONE'
    assert three.task['status'] == 'DONE', three.text()
    assert 'scheduler_state' in one.task and 'scheduler_state' not in two.task and 'scheduler_state' not in three.task
    assert len({str(workspace(chat)) for chat in chats}) == 3
    assert all('Task ledger (Plan, Build, Verify)' not in text for text in seen['simple_v1'])
    assert all('kind=acceptance' in text for text in seen['ledger_v1'])
    assert not any('kind=acceptance' in text for text in seen['crew_v1'])
    # Another choice applies to the next task only; every strategy stays selectable.
    assert {'ledger_v1', 'simple_v1', 'crew_v1', 'manager_v1'} <= {entry['id'] for entry in catalog()['schedulers']}


async def _slow(value):
    await until_limit()
    return value


BUG = {'.gitignore': '__pycache__/\n', 'cart.py': 'def total(prices, discount=0):\n    return sum(prices) * discount\n',
       'test_cart.py': 'import unittest\nfrom cart import total\n\n\nclass Cart(unittest.TestCase):\n'
                       '    def test_no_discount(self):\n        self.assertEqual(total([10, 5]), 15)\n\n'
                       '    def test_discount(self):\n        self.assertEqual(total([10, 10], 0.25), 15)\n'}


def coding_agent(fix):
    check = 'python3 -m unittest -q test_cart'

    def reply(messages, turn, call):
        asked = last(messages)
        if call == 1:
            return ('Bash', {'command': 'cat cart.py test_cart.py'})
        if call == 2:
            return plan([{'id': 'tests', 'text': 'the cart tests pass', 'check': check}], goal='total() applies the discount')
        if call == 3:
            return ('Edit', {'file_path': 'cart.py', 'old_string': '* discount', 'new_string': '+ discount'})
        if call == 5 and 'The runtime ran your checks: 0 of 1' in asked:
            return ('Edit', {'file_path': 'cart.py', 'old_string': '+ discount', 'new_string': fix})
        if 'Publishing is on for this chat' in asked:
            step = last(messages, 'tool')
            if 'committed' not in step and 'HEAD -> main' not in step:
                return ('Bash', {'command': 'git add cart.py && git commit -qm "Fix cart discount" && echo committed'})
            if 'committed' in step:
                return ('Bash', {'command': 'git push origin HEAD:refs/heads/main'})
        return 'The discount is applied.'
    return reply


@pytest.mark.parametrize('fix, outcome', [('* (1 - discount)', 'DONE'), ('* (2 - discount)', 'BLOCKED')])
def test_8_a_real_coding_task_ends_published_or_with_a_precise_blocker(world, tmp_path, fix, outcome):
    shared = world(files=BUG)
    remote = tmp_path / 'origin.git'
    run = lambda *args, cwd=shared.base: subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout
    run('init', '-q', '--bare', '-b', 'main', str(remote), cwd=tmp_path)
    run('remote', 'add', 'origin', str(remote))
    run('push', '-q', 'origin', 'main')
    run('remote', 'set-head', 'origin', 'main')
    before = run('rev-parse', 'main', cwd=remote)
    chat = shared.chat('ledger_v1', coding_agent(fix), publish='push')
    chat.say('Claude, total() ignores the discount. Fix it and push.')
    chat.settle()
    assert chat.task['status'] == outcome, chat.text()
    assert len(chat.dispatches) == 1 and chat.calls < 20
    after = run('rev-parse', 'main', cwd=remote)
    if outcome == 'DONE':
        assert after != before and '(1 - discount)' in run('show', 'main:cart.py', cwd=remote)
        assert '[pass] tests' in chat.text() and '[pass] pushed' in chat.text()
    else:
        assert after == before and '[FAIL] tests' in chat.text() and 'FAILED (failures=2)' in chat.text()
        assert chat.text().startswith('BLOCKED: checks still fail after 8 attempts')


def test_9_a_recorded_blocker_stops_instead_of_being_started_again(world):
    def reply(messages, turn, call):
        return ('Coordination', {'operation': 'blocker', 'data': {'reason': 'No browser and no test account on this server.'}})
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say(PAGE)
    chat.settle(max_dispatches=6)
    assert [item['status'] for item in chat.dispatches] == ['BLOCKED'] and 'No browser and no test account' in chat.text()


def test_10_a_provider_failure_is_still_recovered_with_the_ledger(world):
    from subjective_devagents_fastapi.language_models.contracts import ModelError

    def reply(messages, turn, call):
        if turn == 1:
            if call == 3:
                raise ModelError('invalid_provider_output', 'fixture')
            return [plan(criteria('one', 'two')), write('one')][call - 1]
        assert "This task's ledger (turn 2" in messages[0]['content']
        return [write('two'), 'Done.'][call - 1]
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say('Claude, write one.txt and two.txt')
    chat.settle()
    assert [item['status'] for item in chat.dispatches] == ['FAILED', 'COMPLETED'] and chat.task['status'] == 'DONE'


def test_11_a_report_survives_the_turn_that_received_it(world):
    from subjective_devagents_fastapi.language_models.contracts import ModelError
    notes = {}

    def reply(messages, turn, call):
        notes.setdefault(turn, messages[0]['content'])
        if turn == 1:
            return page_agent(messages, 1, call)
        if turn == 2:
            raise ModelError('invalid_provider_output', 'dies before anything is saved')
        return [('Write', {'file_path': 'bridge.txt', 'content': 'retry\n'}), 'Fixed the lost answer.'][call - 1]
    chat = world().chat('ledger_v1', reply, publish='off')
    chat.say(PAGE)
    chat.settle()
    chat.say('problem not fixed')
    chat.settle()
    kept = ledger(chat)
    assert [item['status'] for item in chat.dispatches] == ['BLOCKED', 'FAILED', 'BLOCKED']
    assert '- page [acceptance] reopened' in notes[3] and '- unit [test] passed' in notes[3]
    assert [item['text'] for item in kept['reports']] == ['problem not fixed'] and kept['attempts'] == 1


def test_12_the_largest_plan_is_handed_over_whole(world):
    big = [{'id': f'c{i}', 'text': 't' * 500, 'check': f'test -f f{i}.txt || echo ' + 'x' * 900 + ' | grep y'} for i in range(12)]

    async def reply(messages, turn, call):
        if turn == 1:
            if call <= 3:
                return [plan(big, goal='g' * 2000, steps=['s' * 500] * 30), write('f0'), 'Done.'][call - 1]
            await until_limit()
            return ('Read', {'file_path': 'f0.txt'})
        return [('Bash', {'command': 'touch ' + ' '.join(f'f{i}.txt' for i in range(12))}), 'Done.'][call - 1]
    chat = world(turn_seconds=2.5).chat('ledger_v1', reply, publish='off')
    chat.say('Claude, make the twelve files')
    chat.settle()
    assert [item['status'] for item in chat.dispatches] == ['FAILED', 'COMPLETED'], chat.text()[:300]
    assert len(ledger(chat)['ledger']['criteria']) == 12 and ledger(chat)['attempts'] == 2
