"""Turn timing (execution record) and scripts/latency_report.py (server report)."""
import importlib.util
import json
import sqlite3
from pathlib import Path

from subjective_devagents_fastapi.turn_timing import TurnClock, duration

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'latency_report.py'


def load_report():
    spec = importlib.util.spec_from_file_location('latency_report', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_the_clock_splits_a_turn_into_model_tools_and_the_rest():
    clock = Clock()
    turn = TurnClock(queued_seconds=4, clock=clock)
    clock.now = 1
    turn.observe('model_usage', {'id': 'm1', 'model': 'claude-sonnet-5', 'status': 'running'})
    clock.now = 31
    turn.observe('model_usage', {'id': 'm1', 'status': 'completed', 'output_tokens': 120})
    turn.observe('tool_call', {'tool_call_id': 't1', 'name': 'Bash'})
    clock.now = 43
    turn.observe('tool_result', {'tool_call_id': 't1', 'name': 'Bash', 'ok': True})
    turn.observe('model_usage', {'id': 'm2', 'status': 'running'})
    clock.now = 50
    turn.observe('model_usage', {'id': 'm2', 'status': 'provider_error'})
    clock.now = 60
    turn.coordination = {'touch': [10, 6.5], 'guard': [2, 1.0]}
    s = turn.summary()
    assert (s['total_s'], s['model_s'], s['model_calls'], s['model_failed'], s['model_slowest_s']) == (60, 37, 2, 1, 30)
    assert (s['tool_s'], s['tool_slowest'], s['other_s'], s['output_tokens']) == (12, 'Bash', 11, 120)
    assert (s['coordination_calls'], s['coordination_s']) == (12, 7.5)
    assert turn.line() == ('Timing: 1m00s total after 4s waiting to start; model 37s over 2 calls (slowest 30s, '
                           '1 failed); tools 12s over 1 calls (slowest Bash 12s); other 11s; '
                           'Chat API journal 8s over 12 calls')


def test_durations_read_well():
    assert [duration(x) for x in (0.4, 59, 61, 3725)] == ['0s', '59s', '1m01s', '1h02m']


def test_cliproxy_lines_give_durations_status_and_upstream():
    report = load_report()
    lines = [
        '[2026-12-11 14:08:32] [ad6d1d95] [info ] [xai_executor_request.go:311] xai: using base_url=https://x/v1',
        '[2026-12-11 14:08:34] [ad6d1d95] [warn ] [usage_helpers.go:306] xai executor: upstream served model '
        '"grok-4.7-build" for requested model "grok-4.7" (auth_index=1)',
        '[2026-12-11 14:08:34] [ad6d1d95] [info ] [gin_logger.go:108] 200 |         2.37s |       127.0.0.1 | POST    "/v1/chat/completions"',
        '[2026-12-11 14:08:28] [b306bc27] [info ] [gin_logger.go:108] 200 |            0s |       127.0.0.1 | GET     "/v1/models"',
        '[2026-12-11 01:53:00] [aa11bb22] [info ] [gin_logger.go:108] 499 |     2m23.5s |       127.0.0.1 | POST    "/v1/chat/completions"',
    ]
    parsed = report.parse_cliproxy(lines)
    posts = [r for r in parsed['requests'] if r['method'] == 'POST']
    assert [(r['s'], r['status'], r['executor']) for r in posts] == [(2.37, 200, 'xai'), (143.5, 499, '')]
    assert parsed['substituted'] == {('grok-4.7', 'grok-4.7-build'): 1}
    assert report.go_duration('512ms') == 0.512 and report.go_duration('1h2m3s') == 3723


def test_a_turn_is_measured_from_its_recorded_events(tmp_path):
    report = load_report()
    db = sqlite3.connect(tmp_path / 'turns.sqlite3')
    db.executescript('CREATE TABLE turns (id TEXT, identity TEXT, prompt TEXT, timeout REAL, status TEXT, '
                     'error_code TEXT, created REAL, updated REAL);'
                     'CREATE TABLE events (sequence INTEGER PRIMARY KEY, turn_id TEXT, kind TEXT, data TEXT, created REAL);')
    db.execute('INSERT INTO turns VALUES (?,?,?,?,?,?,?,?)',
               ('turn-1', json.dumps({'id': 'pytest_agent', 'provider': 'claude', 'model': 'claude-sonnet-5'}),
                'CHANNEL CONTEXT Channel: #mcp_configuration_page Topic', 1800, 'cancelled', 'service_restarted',
                1000.0, 1300.0))
    for kind, data, at in [('model_usage', {'id': 'a', 'status': 'running'}, 1070.0),
                           ('model_usage', {'id': 'a', 'status': 'completed'}, 1160.0),
                           ('tool_call', {'tool_call_id': 'x', 'name': 'Bash'}, 1161.0),
                           ('tool_result', {'tool_call_id': 'x', 'ok': True}, 1291.0)]:
        db.execute('INSERT INTO events (turn_id, kind, data, created) VALUES (?,?,?,?)',
                   ('turn-1', kind, json.dumps(data), at))
    db.commit()
    turns = report.load_turns(str(tmp_path / 'turns.sqlite3'), since=0)
    b = turns[0]['breakdown']
    assert turns[0]['channel'] == 'mcp_configuration_page' and turns[0]['agent'] == 'pytest_agent'
    assert (b['total'], b['start'], b['model_s'], b['tool_s'], b['other_s']) == (300, 70, 90, 130, 10)
    found = report.findings(turns, {'requests': [], 'substituted': report.Counter()}, report.Counter({'SCHEDULER_AGENT_UNAVAILABLE': 3}),
                            3, ['2026_12_11 deferred: agent turns still running'])
    text = '\n'.join(found)
    assert 'waited 1m10s before its first model call' in text
    assert 'model call(s) over 1.0' not in text and 'model call(s) over 1m00s' in text
    assert 'tool Bash took 2m10s' in text and 'cancelled by a service restart' in text
    assert 'SCHEDULER_AGENT_UNAVAILABLEx3' in text and 'deferred 1 time(s)' in text


def test_a_model_the_routed_account_does_not_serve_is_retried_and_explained():
    from subjective_devagents_fastapi.language_models import strategies
    body = ('{"error":{"message":"The supported API model names are deepseek-flash, deepseek-v4-pro, but you passed '
            'gpt-5.6-sol. (request_id: 7d)","type":"invalid_request_error","param":null,"code":"invalid_request_error"}}')
    assert strategies.http_error_code(400, body) == 'model_unavailable'
    assert strategies.http_error_code(400, '{"error":{"message":"bad tool schema"}}') == 'api_http_error'
    summary = strategies.provider_error_summary(body)
    assert 'type=invalid_request_error' in summary and 'deepseek-flash' in summary
    assert strategies.provider_error_summary('{"error":{"message":"key sk-abcdefghijklmnop rejected"}}').count('<redacted>') == 1
    assert strategies.provider_error_summary('not json') == ''


def test_a_stalled_first_attempt_is_given_up_early():
    from subjective_devagents_fastapi.language_models import strategies
    assert strategies.stall_limit(0) == strategies.STALL_FLOOR == 150
    assert strategies.stall_limit(30) == 150 and strategies.stall_limit(60) == 240
    assert strategies.stall_limit(144) == strategies.API_AGENT_CALL_TIMEOUT
