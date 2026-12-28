"""Stored finish receipts: permanent refusals go to dead letters, others back off per receipt.

Five receipts refused with SECRET_VALUE_REJECTED were replayed every second for over a week,
~290,000 requests a day to the Chat API, because replay_completions kept every row whose
refusal was not in its short "settled" list (TAGGY-3639).
"""
import json
import logging

import pytest

from subjective_devagents_fastapi import collaboration
from subjective_devagents_fastapi.channel_coordination import ChannelSession
from subjective_devagents_fastapi.language_models.contracts import ModelError
from subjective_devagents_fastapi.language_models.store import TurnStore
from subjective_devagents_fastapi.secret_redaction import REDACTED, redact

TOKEN = 'eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJlLXZhbHVlLWhlcmU'
BINDING = {'channel_id': 'conv_test', 'dispatch_id': 'd1', 'instance_id': 'i1', 'workflow_id': 'w1'}


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def store(tmp_path):
    return TurnStore(tmp_path / 'language_models.sqlite3')


@pytest.fixture
def calls(monkeypatch):
    sent, answers = [], []

    def call(self, op, **data):
        sent.append((op, data))
        answer = answers.pop(0) if answers else None
        if isinstance(answer, BaseException):
            raise answer
        return {'ok': True}

    monkeypatch.setattr(ChannelSession, 'call', call)
    return sent, answers


def put(store, dispatch_id='d1', text='TASK COMPLETE', raw=None):
    payload = {'binding': {**BINDING, 'dispatch_id': dispatch_id}, 'actor': 'ai_coder',
               'delegation': {'dispatch_id': dispatch_id, 'owner_id': 'owner'},
               'data': {'status': 'completed', 'result': {'text': text}}}
    with store.connection() as db:
        db.execute('INSERT OR REPLACE INTO coordination_completions VALUES(?,?)',
                   (dispatch_id, raw if raw is not None else json.dumps(payload)))


def table(store, name):
    with store.connection() as db:
        return [dict(row) for row in db.execute(f'SELECT * FROM {name}').fetchall()]


def stored_text(store):
    with store.connection() as db:
        return '\n'.join(str(value) for name in ('coordination_completions', 'coordination_completions_dead')
                         for row in db.execute(f'SELECT * FROM {name}').fetchall() for value in tuple(row))


@pytest.mark.parametrize('code', ['SECRET_VALUE_REJECTED', 'SECRET_FIELD_REJECTED', 'INVALID_COORDINATION'])
def test_a_permanent_refusal_moves_the_receipt_to_dead_letters_once(store, calls, caplog, code):
    sent, answers = calls
    put(store)
    answers.append(ModelError(code, 'refused'))
    clock = Clock()
    with caplog.at_level(logging.ERROR):
        collaboration.replay_completions(store, clock=clock)
    assert not table(store, 'coordination_completions')
    assert [(row['dispatch_id'], row['code']) for row in table(store, 'coordination_completions_dead')] == [('d1', code)]
    assert not table(store, 'coordination_completion_retries')
    assert any('dead letters' in record.getMessage() and code in record.getMessage() for record in caplog.records)
    assert all('TASK COMPLETE' not in record.getMessage() for record in caplog.records)
    clock.now += 3600
    collaboration.replay_completions(store, clock=clock)
    assert len(sent) == 1   # never sent again


def test_other_failures_back_off_per_receipt_instead_of_every_second(store, calls):
    sent, answers = calls
    put(store, 'd1')
    put(store, 'd2')
    clock = Clock()
    answers.extend([ModelError('coordination_unavailable', 'outage'), None])   # d1 fails, d2 settles
    collaboration.replay_completions(store, clock=clock)
    assert [row['dispatch_id'] for row in table(store, 'coordination_completions')] == ['d1']
    retry = table(store, 'coordination_completion_retries')[0]
    assert (retry['attempts'], retry['next_attempt_at'], retry['last_code']) == (1, 1005.0, 'coordination_unavailable')
    for _ in range(4):                       # the loop's next four one-second passes
        clock.now += 1
        collaboration.replay_completions(store, clock=clock)
    assert len(sent) == 2
    clock.now = 1005.0
    answers.append(ModelError('coordination_unavailable', 'outage'))
    collaboration.replay_completions(store, clock=clock)
    assert len(sent) == 3
    assert table(store, 'coordination_completion_retries')[0]['next_attempt_at'] == 1015.0   # 10 s
    clock.now = 1015.0
    collaboration.replay_completions(store, clock=clock)   # answered: settled
    assert not table(store, 'coordination_completions') and not table(store, 'coordination_completion_retries')


def test_backoff_stops_doubling_at_ten_minutes(store, calls):
    sent, answers = calls
    put(store)
    clock, delays = Clock(), []
    for _ in range(10):
        answers.append(ModelError('coordination_unavailable', 'outage'))
        collaboration.replay_completions(store, clock=clock)
        due = table(store, 'coordination_completion_retries')[0]['next_attempt_at']
        delays.append(due - clock.now)
        clock.now = due
    assert delays == [5, 10, 20, 40, 80, 160, 320, 600, 600, 600]
    assert len(sent) == 10


def test_a_settled_answer_removes_the_receipt(store, calls):
    _, answers = calls
    put(store)
    answers.append(ModelError('DISPATCH_NOT_RUNNING', 'over'))
    collaboration.replay_completions(store, clock=Clock())
    assert not table(store, 'coordination_completions') and not table(store, 'coordination_completions_dead')


def test_a_receipt_stored_before_redaction_is_redacted_when_it_is_replayed_and_in_dead_letters(store, calls):
    sent, answers = calls
    put(store, text=f'called with Authorization: Bearer {TOKEN}')
    answers.append(ModelError('SECRET_FIELD_REJECTED', 'refused'))
    collaboration.replay_completions(store, clock=Clock())
    assert TOKEN not in json.dumps(sent)
    assert REDACTED in sent[0][1]['result']['text']
    assert TOKEN not in stored_text(store)


def test_an_unreadable_receipt_is_kept_as_a_dead_letter_and_does_not_block_the_others(store, calls):
    sent, _ = calls
    put(store, 'bad', raw='{not json')
    put(store, 'good')
    collaboration.replay_completions(store, clock=Clock())
    assert [row['code'] for row in table(store, 'coordination_completions_dead')] == ['INVALID_RECEIPT']
    assert [data['result']['text'] for _, data in sent] == ['TASK COMPLETE']
    assert not table(store, 'coordination_completions')


def test_an_unexpected_error_backs_off_and_the_other_receipts_still_go(store, calls):
    sent, answers = calls
    put(store, 'd1')
    put(store, 'd2')
    answers.extend([RuntimeError('boom'), None])
    collaboration.replay_completions(store, clock=Clock())
    assert len(sent) == 2
    assert table(store, 'coordination_completion_retries')[0]['last_code'] == 'RuntimeError'


def test_finish_receipts_are_redacted_before_they_are_stored_or_sent():
    session = ChannelSession(dict(BINDING), 'ai_coder', '')
    payload = session.completion_payload('completed', result={
        'text': f'Done. Authorization: Bearer {TOKEN}', 'steps': [f'export GH=ghp_{"a1" * 12}'],
        'diffs': [{'path': 'k.pem', 'diff': '-----BEGIN RSA PRIVATE KEY-----\nMIIEvQIBADAN\n-----END RSA PRIVATE KEY-----'}]})
    text = json.dumps(payload)
    assert TOKEN not in text and 'ghp_' not in text and 'MIIEvQIBADAN' not in text
    assert payload['data']['result']['text'] == f'Done. Authorization: {REDACTED}'
    assert payload['binding'] == BINDING


def test_redact_keeps_keys_placeholders_and_plain_text():
    value = {'api_key': 'x', 'text': 'Bearer <id-token>, Bearer YOUR_TOKEN, all tests pass', 'n': 3}
    assert redact(value) == value
