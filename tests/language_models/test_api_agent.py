"""ApiAgent: the tool-executing replacement for the CLI drivers, over real HTTP and pipes."""
from dataclasses import replace
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from subjective_devagents_fastapi.language_models import ApiAgent, Identity, IdentityRegistry, ModelRequest
from subjective_devagents_fastapi.language_models.legacy import proxy_identity


@pytest.fixture
def identity(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return Identity("agent-a", "claude", strategy="api_agent", model="test-model", workspace=str(workspace),
                    home=str(tmp_path / "home"), api_base_url="http://127.0.0.1:9", api_key_env="TEST_AGENT_KEY",
                    sandbox="workspace-write")


@pytest.fixture
def request_data(identity):
    return ModelRequest("turn", identity, "please help", timeout=5)


class ScriptedProxy:
    """A fake CLIProxyAPI: each call to /chat/completions pops the next scripted response."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __enter__(self):
        responses, requests = self.responses, self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization"), body))
                status, delay, payload = responses.pop(0) if responses else (500, 0, {"error": "no script left"})
                time.sleep(delay)
                encoded = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                try:
                    self.wfile.write(encoded)
                except BrokenPipeError:
                    pass

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def completion(content=None, tool_calls=None, finish_reason="stop"):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return (200, 0, {"choices": [{"message": message, "finish_reason": finish_reason}]})


def tool_call(call_id, name, **arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_tool_loop_runs_bash_then_answers(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="echo hi")]),
        completion(content="The command printed hi."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event: events.append(event), lambda: False)
    assert result.status == "completed"
    assert result.text == "The command printed hi."
    assert ("activity", {"text": "Running: echo [arguments hidden]"}) in events
    [runtime] = [data for kind, data in events if kind == "runtime"]
    assert runtime["strategy"] == "api_agent"
    assert runtime["workspace"] == request_data.identity.workspace
    assert "Bash" in runtime["effective_tools"]
    [call] = [data for kind, data in events if kind == "tool_call"]
    assert call == {"tool_call_id": "1", "name": "Bash", "detail": "echo [arguments hidden]"}
    assert [data for kind, data in events if kind == "runtime_status"] == [{"phase": "model"}, {"phase": "working"}, {"phase": "model"}]
    [tool_result] = [data for kind, data in events if kind == "tool_result"]
    assert tool_result["tool_call_id"] == "1"
    assert tool_result["name"] == "Bash"
    assert tool_result["ok"] is True
    # Second request carries the tool result back, per the documented wire format.
    second_messages = proxy.requests[1][2]["messages"]
    assert second_messages[-1]["role"] == "tool" and "hi" in second_messages[-1]["content"]
    assert proxy.requests[0][1] == "Bearer fixture-key"


def test_coordinated_tool_loop_keeps_runtime_evidence_and_capability_observation(request_data, monkeypatch):
    """Merging coordination guards must not bypass tool-result evidence."""
    class Coordination:
        def __init__(self):
            self.observations = []

        def revoked(self):
            return False

        def context(self):
            return "Coordinated test workspace."

        def guard(self, name, arguments):
            assert name == "Read"

        def observed(self, name, ok):
            self.observations.append((name, ok))

    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/note.txt"
    open(target, "w").write("existing source")
    coordination = Coordination()
    with ScriptedProxy([
        completion(tool_calls=[tool_call("read", "Read", file_path=target)]),
        completion(content="Read source."),
    ]) as proxy:
        request = replace(request_data, coordination=coordination,
                          identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event: events.append(event), lambda: False)
    assert result.status == "completed"
    [runtime] = [data for kind, data in events if kind == "runtime"]
    assert "Coordination" in runtime["effective_tools"]
    assert coordination.observations == [("Read", True)]
    [evidence] = [data for kind, data in events if kind == "tool_result"]
    assert evidence["tool_call_id"] == "read" and evidence["ok"] is True


def test_read_write_and_edit_round_trip_through_the_real_filesystem(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/note.txt"
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Write", file_path=target, content="hello world")]),
        completion(tool_calls=[tool_call("2", "Read", file_path=target)]),
        completion(tool_calls=[tool_call("3", "Edit", file_path=target, old_string="world", new_string="there")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "Done."
    assert open(target).read() == "hello there"


def test_edit_and_write_refuse_a_generated_file_and_show_its_header(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/tokens.generated.css"
    original = ("/* GENERATED \u2014 DO NOT EDIT.\n *\n * Source: libs/design_system/src/tokens.css\n"
                " * Regenerate: node libs/design_system/scripts/distribute.mjs\n */\n:root { --bg: #fff; }\n")
    open(target, "w").write(original)
    events = []
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Edit", file_path=target, old_string="#fff", new_string="#000")]),
        completion(tool_calls=[tool_call("2", "Write", file_path=target, content="replaced")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
    assert result.status == "completed" and open(target).read() == original
    outputs = [str(proxy.requests[i][2]["messages"][-1].get("content")) for i in (1, 2)]
    assert sum("GENERATED_FILE" in out for out in outputs) == 2
    assert any("Regenerate: node libs/design_system/scripts/distribute.mjs" in out for out in outputs)


def test_generated_file_refusal_ignores_ordinary_files():
    from subjective_devagents_fastapi.language_models.strategies import generated_file_refusal
    assert generated_file_refusal("a.ts", "// edit freely\nconst a = 1\n") is None
    assert generated_file_refusal("a.ts", None) is None
    assert generated_file_refusal("a.go", "// Code generated by protoc. DO NOT EDIT.\n")
    assert generated_file_refusal("a.ts", "/** @generated */\n")


def test_edit_on_a_file_larger_than_the_output_cap_does_not_truncate_it(request_data, monkeypatch):
    # Regression: Edit's internal "read current content" call used to go through the same
    # 20,000-char cap meant for what the model sees, then wrote that truncated stand-in back
    # over the real file — silently destroying anything larger than the cap. This is exactly
    # what happened to a real 3398-line file during a live session (truncated to ~475 lines,
    # the literal string "[truncated]" written into the file as content).
    from subjective_devagents_fastapi.language_models.strategies import TOOL_OUTPUT_LIMIT
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/big.js"
    original = "\n".join(f"line {i}" for i in range(3000))
    assert len(original) > TOOL_OUTPUT_LIMIT
    open(target, "w").write(original)
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Edit", file_path=target, old_string="line 2999", new_string="line LAST")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed"
    final = open(target).read()
    assert "[truncated]" not in final
    assert final == original.replace("line 2999", "line LAST")
    assert final.count("\n") == original.count("\n")


def test_write_and_edit_emit_file_diff_events(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/note.txt"
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Write", file_path=target, content="hello world\n")]),
        completion(tool_calls=[tool_call("2", "Edit", file_path=target, old_string="world", new_string="there")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
    assert result.status == "completed"
    diffs = [data for kind, data in events if kind == "file_diff"]
    assert len(diffs) == 2
    assert diffs[0]["path"] == target and diffs[0]["status"] == "created"
    assert "+hello world" in diffs[0]["diff"] and "-hello world" not in diffs[0]["diff"]
    assert diffs[1]["status"] == "modified"
    assert "-hello world" in diffs[1]["diff"] and "+hello there" in diffs[1]["diff"]


def test_write_without_content_change_emits_no_diff(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/same.txt"
    open(target, "w").write("same content")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Write", file_path=target, content="same content")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
    assert result.status == "completed"
    assert not [data for kind, data in events if kind == "file_diff"]


def test_system_prompt_warns_against_self_restart(identity):
    from subjective_devagents_fastapi.language_models.strategies import agent_system_prompt
    prompt = agent_system_prompt(identity)
    assert "running inside the devagents backend service" in prompt
    assert "Never kill or restart" in prompt


def test_system_prompt_mentions_ask_user(identity):
    from subjective_devagents_fastapi.language_models.strategies import agent_system_prompt
    assert "AskUser" in agent_system_prompt(identity)


def test_read_only_sandbox_refuses_mutating_tools_without_calling_them(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="rm -rf /")]),
        completion(content="Understood, I cannot do that here."),
    ]) as proxy:
        identity = replace(request_data.identity, api_base_url=proxy.url, sandbox="read-only")
        result = ApiAgent().run(replace(request_data, identity=identity), lambda *_: None, lambda: False)
    assert result.status == "completed"
    tool_message = proxy.requests[1][2]["messages"][-1]
    assert tool_message["role"] == "tool" and "not permitted" in tool_message["content"]
    first_tools = {t["function"]["name"] for t in proxy.requests[0][2]["tools"]}
    assert first_tools == {"Read", "Grep", "Glob", "TodoWrite", "AskUser"}


def test_allowed_tools_further_restricts_the_declared_set(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([completion(content="ok")]) as proxy:
        identity = replace(request_data.identity, api_base_url=proxy.url, allowed_tools=("Read", "Grep"))
        ApiAgent().run(replace(request_data, identity=identity), lambda *_: None, lambda: False)
    assert {t["function"]["name"] for t in proxy.requests[0][2]["tools"]} == {"Read", "Grep"}


def test_ask_user_ends_the_turn_with_the_question_as_the_reply(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="echo context")]),
        completion(tool_calls=[tool_call("2", "AskUser", question="Should I use approach A or B?")]),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
    assert result.status == "completed" and result.text == "Should I use approach A or B?"
    # Only two rounds happened: AskUser must stop the loop, not get treated as just another tool.
    assert len(proxy.requests) == 2
    assert ("message", {"text": "Should I use approach A or B?"}) in events
    assert any(kind == "activity" and "Asking:" in data["text"] for kind, data in events)


def test_ask_user_with_no_question_is_an_error_not_a_fatal_stop(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "AskUser", question="")]),
        completion(content="Never mind, I figured it out."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "Never mind, I figured it out."
    assert "required" in proxy.requests[1][2]["messages"][-1]["content"]


def test_ask_user_is_available_in_read_only_sandbox(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([completion(tool_calls=[tool_call("1", "AskUser", question="Which file?")])]) as proxy:
        identity = replace(request_data.identity, api_base_url=proxy.url, sandbox="read-only")
        result = ApiAgent().run(replace(request_data, identity=identity), lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "Which file?"


def test_unknown_tool_name_is_reported_back_to_the_model_not_fatal(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "DeleteEverything")]),
        completion(content="ok"),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed"
    assert "not permitted" in proxy.requests[1][2]["messages"][-1]["content"]


@pytest.mark.parametrize("status,expected", [(401, "authentication_required"), (429, "rate_limited"),
                                            (500, "provider_error"), (400, "api_http_error")])
def test_http_failures_map_to_stable_codes_without_retry(request_data, monkeypatch, status, expected):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([(status, 0, {"error": "boom"})]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "failed" and result.error_code == expected
    assert len(proxy.requests) == 1


def test_missing_credential_fails_before_any_request(request_data, monkeypatch):
    monkeypatch.delenv("TEST_AGENT_KEY", raising=False)
    result = ApiAgent().run(request_data, lambda *_: None, lambda: False)
    assert result.status == "failed" and result.error_code == "authentication_required"


def test_attachments_are_sent_as_inline_image_content_parts(request_data, monkeypatch):
    import base64
    from subjective_devagents_fastapi.language_models.contracts import Attachment
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    png = b"\x89PNG-fixture"
    with ScriptedProxy([completion(content="I see the image.")]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url),
                          attachments=(Attachment("a.png", "image/png", png),))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "I see the image."
    user_message = proxy.requests[0][2]["messages"][-1]
    assert user_message["content"][0] == {"type": "text", "text": "please help"}
    image_part = user_message["content"][1]
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["url"] == f"data:image/png;base64,{base64.b64encode(png).decode()}"


def test_registry_reports_attachment_support_for_api_agent(identity):
    from subjective_devagents_fastapi.language_models.registry import image_support
    assert image_support(identity) is True


def test_context_size_check_ignores_image_bytes(request_data, monkeypatch):
    from subjective_devagents_fastapi.language_models.contracts import Attachment
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    big_image = b"\x89PNG" + b"x" * 400_000  # well over MAX_CONTEXT_BYTES once base64-inflated
    with ScriptedProxy([completion(content="ok")]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url),
                          attachments=(Attachment("big.png", "image/png", big_image),))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed"


def test_cancellation_mid_tool_call_stops_the_loop(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="echo hi")]),
        completion(content="should not get here"),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        calls = {"n": 0}

        def cancelled():
            calls["n"] += 1
            return calls["n"] > 2  # let the first round complete, then stop before executing the tool

        result = ApiAgent().run(request, lambda *_: None, cancelled)
    assert result.status == "cancelled" and result.error_code == "cancelled_mid_tool"
    assert len(proxy.requests) == 1


def test_tool_loop_limit_is_enforced(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    from subjective_devagents_fastapi.language_models.strategies import MAX_TOOL_ROUNDS
    with ScriptedProxy([completion(tool_calls=[tool_call(str(i), "Bash", command="true")])
                        for i in range(MAX_TOOL_ROUNDS + 1)]) as proxy:
        # A local fake server is near-instant per round, but MAX_TOOL_ROUNDS rounds of
        # real async/HTTP overhead still need more than request_data's 5s fixture timeout.
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url), timeout=60)
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "failed" and result.error_code == "tool_loop_limit_exceeded"


def test_history_travels_on_every_request_with_no_native_session(request_data, monkeypatch):
    from subjective_devagents_fastapi.language_models.contracts import Message
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([completion(content="ok")]) as proxy:
        identity = replace(request_data.identity, api_base_url=proxy.url)
        request = replace(request_data, identity=identity, history=(Message("user", "before"), Message("assistant", "answer")))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.session_id is None
    roles = [m["role"] for m in proxy.requests[0][2]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


# --- registry -------------------------------------------------------------------------------


def test_registry_accepts_api_agent_with_ssh_and_os_user(identity):
    remote = replace(identity, ssh_host="devagents-worker", os_user="worker")
    assert IdentityRegistry([remote]).get(remote.id) == remote


def test_registry_rejects_api_agent_for_cursor(identity):
    with pytest.raises(ValueError, match="Unsupported api_agent provider"):
        IdentityRegistry([replace(identity, provider="cursor")])


def test_registry_rejects_relative_api_agent_workspace(identity):
    with pytest.raises(ValueError, match="absolute path"):
        IdentityRegistry([replace(identity, workspace="relative/path")])


def test_registry_accepts_plain_http_for_api_agent_unlike_api(identity):
    # The proxy this strategy targets runs TLS-off by design; "api" keeps its stricter rule.
    assert IdentityRegistry([identity]).get(identity.id).api_base_url == "http://127.0.0.1:9"


# --- legacy wiring ----------------------------------------------------------------------------


def test_legacy_proxy_identity_is_none_without_configuration(monkeypatch):
    monkeypatch.delenv("SUBJECTIVE_DEVAGENTS_LLM_PROXY_URL", raising=False)
    monkeypatch.delenv("SUBJECTIVE_DEVAGENTS_LLM_MODEL_CLAUDE", raising=False)
    assert proxy_identity("claude", "alice", "/tmp/ws", "/home/alice") is None


def test_legacy_proxy_identity_is_none_for_cursor_even_when_configured(monkeypatch):
    monkeypatch.setenv("SUBJECTIVE_DEVAGENTS_LLM_PROXY_URL", "http://127.0.0.1:8317/v1")
    assert proxy_identity("cursor", "alice", "/tmp/ws", "/home/alice") is None


def test_legacy_proxy_identity_is_built_when_configured(monkeypatch):
    monkeypatch.setenv("SUBJECTIVE_DEVAGENTS_LLM_PROXY_URL", "http://127.0.0.1:8317/v1")
    monkeypatch.setenv("SUBJECTIVE_DEVAGENTS_LLM_MODEL_CLAUDE", "claude-sonnet-4-5")
    found = proxy_identity("claude", "alice", "/tmp/ws", "/home/alice")
    assert found is not None and found.strategy == "api_agent" and found.model == "claude-sonnet-4-5"
    assert found.api_base_url == "http://127.0.0.1:8317/v1" and found.api_key_env == "SUBJECTIVE_DEVAGENTS_LLM_PROXY_API_KEY"


def test_kimi_runs_only_through_the_proxy(monkeypatch, tmp_path):
    """Kimi has no CLI: with the proxy and a model set it is an api_agent identity; without,
    a turn is refused with what to configure instead of looking for a "kimi" binary."""
    import getpass

    from subjective_devagents_fastapi.language_models import legacy
    from subjective_devagents_fastapi.language_models.contracts import ModelError

    monkeypatch.setenv("SUBJECTIVE_DEVAGENTS_LLM_PROXY_URL", "http://127.0.0.1:8317/v1")
    monkeypatch.setenv(legacy.PROXY_KEY_ENV, "fixture-key")   # part of "configured" too
    monkeypatch.setenv("SUBJECTIVE_DEVAGENTS_LLM_MODEL_KIMI", "kimi-k2.8-code")
    found = proxy_identity("kimi", "alice", "/tmp/ws", "/home/alice")
    assert found is not None and found.provider == "kimi" and found.strategy == "api_agent"
    assert found.model == "kimi-k2.8-code"
    assert legacy.proxy_configured("kimi")

    monkeypatch.delenv("SUBJECTIVE_LANGUAGE_MODELS_CONFIG", raising=False)
    monkeypatch.setenv("SUBJECTIVE_LANGUAGE_MODELS_DB", str(tmp_path / "turns.sqlite3"))
    adapter = legacy.LegacyLanguageModel(str(tmp_path))
    try:
        conversation = {"target": "t", "provider": "kimi", "osUser": getpass.getuser(), "workspace": str(tmp_path)}
        assert adapter.identity(conversation).strategy == "api_agent"
        monkeypatch.delenv("SUBJECTIVE_DEVAGENTS_LLM_MODEL_KIMI")
        assert not legacy.proxy_configured("kimi")
        with pytest.raises(ModelError, match="SUBJECTIVE_DEVAGENTS_LLM_MODEL_KIMI"):
            adapter.identity(conversation)
    finally:
        adapter.close()


def _git(workspace, *args):
    import subprocess
    subprocess.run(["git", "-C", workspace, "-c", "user.email=t@t", "-c", "user.name=t", *args],
                   check=True, capture_output=True)


def test_files_changed_by_bash_become_diffs_when_the_turn_ends(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    ws = request_data.identity.workspace
    _git(ws, "init", "-q")
    open(f"{ws}/a.txt", "w").write("one\ntwo\n")
    open(f"{ws}/old.txt", "w").write("keep\n")
    open(f"{ws}/committed.txt", "w").write("v1\n")
    _git(ws, "add", ".")
    _git(ws, "commit", "-q", "-m", "base")
    open(f"{ws}/old.txt", "w").write("keep\nchanged before the turn\n")  # dirty before, untouched by the turn
    script = ("sed -i 's/two/TWO/' a.txt && printf 'new\\n' > made.txt && printf 'v2\\n' > committed.txt "
              "&& git -c user.email=t@t -c user.name=t commit -q -m agent committed.txt")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command=script)]),
        completion(tool_calls=[tool_call("2", "Write", file_path=f"{ws}/written.txt", content="w\n")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
    assert result.status == "completed"
    diffs = {data["path"].rsplit("/", 1)[-1]: data for kind, data in events if kind == "file_diff"}
    assert set(diffs) == {"a.txt", "made.txt", "committed.txt", "written.txt"}
    assert diffs["a.txt"]["status"] == "modified" and "-two" in diffs["a.txt"]["diff"] and "+TWO" in diffs["a.txt"]["diff"]
    assert diffs["made.txt"]["status"] == "created" and "+new" in diffs["made.txt"]["diff"]
    # a change the agent committed during the turn still shows
    assert "-v1" in diffs["committed.txt"]["diff"] and "+v2" in diffs["committed.txt"]["diff"]
    # Write's own diff is the only one for written.txt
    assert sum(1 for kind, data in events if kind == "file_diff" and data["path"].endswith("written.txt")) == 1


def test_a_turn_without_bash_or_outside_git_takes_no_snapshot(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    ws = request_data.identity.workspace
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="printf x > plain.txt")]),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
    assert result.status == "completed"
    assert open(f"{ws}/plain.txt").read() == "x"
    assert not [data for kind, data in events if kind == "file_diff"]


# --- context window ---------------------------------------------------------------------------


def test_fit_history_drops_the_oldest_turns_and_keeps_the_definition():
    from subjective_devagents_fastapi.language_models.strategies import DEFINITION_MARKER, agent_text_bytes, fit_history

    definition = {"role": "user", "content": f"{DEFINITION_MARKER}\nYou are Coder Agent."}
    history = [definition, {"role": "assistant", "content": "Ready."}]
    for index in range(10):
        history += [{"role": "user", "content": f"q{index} " + "x" * 10_000}, {"role": "assistant", "content": f"a{index}"}]
    messages = [{"role": "system", "content": "sys"}, *history, {"role": "user", "content": "latest question"}]
    fitted, dropped = fit_history(messages, budget=45_000)
    assert dropped > 0 and agent_text_bytes(fitted) <= 45_000
    assert fitted[1] == definition and fitted[2]["content"] == "Ready."
    assert fitted[3]["role"] == "user"  # history restarts on a question
    assert "q9" in fitted[-3]["content"]  # the newest turns survive
    assert fitted[-1]["content"].endswith("latest question") and "oldest message(s)" in fitted[-1]["content"]
    assert fit_history(messages, budget=10_000_000) == (messages, 0)


def test_shorten_tool_results_keeps_the_newest_ones():
    from subjective_devagents_fastapi.language_models.strategies import shorten_tool_results

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    for index in range(8):
        messages += [{"role": "assistant", "content": None, "tool_calls": [{"id": str(index)}]},
                     {"role": "tool", "tool_call_id": str(index), "content": "o" * 20_000}]
    shortened = shorten_tool_results(messages, 2, budget=100_000, keep=4)
    tools = [m["content"] for m in messages if m["role"] == "tool"]
    assert shortened == 4
    assert all(text.startswith("[Earlier tool output left out") for text in tools[:4])
    assert all(text == "o" * 20_000 for text in tools[4:])


def test_a_conversation_larger_than_the_context_still_answers(request_data, monkeypatch):
    """TAGGY channel agents failed with context_too_large once their history passed 512 KB."""
    from subjective_devagents_fastapi.language_models import Message
    from subjective_devagents_fastapi.language_models.strategies import DEFINITION_MARKER, MAX_CONTEXT_BYTES

    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    history = [Message("user", f"{DEFINITION_MARKER}\nYou are Architect Agent."), Message("assistant", "Ready.")]
    for index in range(12):
        history += [Message("user", f"channel turn {index}\n" + "c" * 50_000), Message("assistant", f"answer {index}")]
    assert sum(len(m.content) for m in history) > MAX_CONTEXT_BYTES
    with ScriptedProxy([completion(content="Done.")]) as proxy:
        request = replace(request_data, prompt="what now?", history=tuple(history),
                          identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event_args: events.append(event_args), lambda: False)
        sent = proxy.requests[0][2]["messages"]
    assert result.status == "completed" and result.text == "Done."
    assert DEFINITION_MARKER in sent[1]["content"]
    assert sum(len(str(m.get("content") or "")) for m in sent) < MAX_CONTEXT_BYTES
    assert any(kind == "activity" and "oldest messages" in data["text"] for kind, data in events)


def test_provider_errors_say_what_the_operator_can_do(request_data, monkeypatch):
    from subjective_devagents_fastapi.language_models.strategies import http_error_code

    kimi_limit = '{"error":{"message":"You\'ve reached your 5-hour usage limit. Your quota will reset...","type":"access_terminated_error"}}'
    assert http_error_code(403, kimi_limit) == "quota_exhausted"
    assert http_error_code(503, "auth_unavailable: no auth available (last upstream error: ... usage limit ...)") == "quota_exhausted"
    assert http_error_code(429, "slow down") == "rate_limited"
    assert http_error_code(401, "bad key") == "authentication_required"
    assert http_error_code(503, "upstream down") == "provider_unavailable"
    # A broken gateway is transient and retryable; only an unclassified 4xx stays in the
    # fallback bucket, so "the upstream is down" and "it rejected our request" are distinct.
    assert http_error_code(500, "boom") == "provider_error"
    assert http_error_code(502, "bad gateway") == "provider_error"
    assert http_error_code(400, "unsupported parameter") == "api_http_error"
    assert http_error_code(404, "no such route") == "api_http_error"
    # Anthropic's answer for a retired model names only the model; the error type carries the verdict.
    retired = '{"type":"error","error":{"type":"not_found_error","message":"model: claude-retired-20250101"}}'
    assert http_error_code(404, retired) == "model_unavailable"

    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([(403, 0, {"error": {"message": "You've reached your 5-hour usage limit.", "type": "access_terminated_error"}})]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "failed" and result.error_code == "quota_exhausted"


def test_selected_proxy_model_reaches_inference(monkeypatch, tmp_path):
    from subjective_devagents_fastapi.language_models import legacy, catalog
    monkeypatch.delenv("SUBJECTIVE_LANGUAGE_MODELS_CONFIG", raising=False)
    monkeypatch.setenv("SUBJECTIVE_LANGUAGE_MODELS_DB", str(tmp_path / "selected.sqlite3"))
    monkeypatch.setenv(legacy.PROXY_KEY_ENV, "fixture-key")
    monkeypatch.setenv(legacy.PROXY_MODEL_ENV["codex"], "gpt-default")
    monkeypatch.setattr(catalog, "proxy_models", lambda: {"codex": ["gpt-selected"]})
    with ScriptedProxy([completion(content="Selected model answered.")]) as proxy:
        monkeypatch.setenv(legacy.PROXY_URL_ENV, proxy.url)
        backend = legacy.LegacyLanguageModel(str(tmp_path))
        try:
            result = backend.send({"target": "selected", "provider": "codex", "model": "gpt-selected", "workspace": str(tmp_path)},
                {}, {"prompt": "hello", "timeout": 5}, lambda *a: None, lambda *a: None, None)
            assert result["success"]
            assert proxy.requests[0][0] == "/v1/chat/completions"
            assert proxy.requests[0][2]["model"] == "gpt-selected"
        finally:
            backend.close()


@pytest.mark.parametrize("status", [408, 504])
def test_upstream_timeout_is_reported_as_timeout(request_data, monkeypatch, status):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([(status, 0, {"error": "request timeout"})]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "timed_out"
    assert result.error_code == "timed_out"


def test_inference_wait_has_separate_bound(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    monkeypatch.setattr("subjective_devagents_fastapi.language_models.strategies.API_AGENT_CALL_TIMEOUT", 0.1)
    with ScriptedProxy([(200, 0.4, completion(content="too late")[2])]) as proxy:
        request = replace(request_data, timeout=30, identity=replace(request_data.identity, api_base_url=proxy.url))
        started = time.monotonic()
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
        elapsed = time.monotonic() - started
    assert result.status == "timed_out"
    assert result.error_code == "timed_out"
    assert elapsed < 1


def test_search_status_never_publishes_raw_pattern(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("search", "Grep", pattern="fixture7", path=".")]),
        completion(content="Search finished."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        events = []
        result = ApiAgent().run(request, lambda *event: events.append(event), lambda: False)
    assert result.status == "completed"
    progress = [data for kind, data in events if kind in {"activity", "tool_call"}]
    assert "fixture7" not in str(progress)
    assert any(data.get("detail") == "." for data in progress)


def test_collaboration_inference_retry_does_not_repeat_tools(request_data, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv('TEST_AGENT_KEY','fixture-key')
    executed=[]
    monkeypatch.setattr('subjective_devagents_fastapi.language_models.strategies.execute_agent_tool',lambda *args: executed.append(args[0]) or 'done')
    control=SimpleNamespace(context=lambda:'test',revoked=lambda:False,guard=lambda *_:None,observed=lambda *_:None)
    with ScriptedProxy([completion(tool_calls=[tool_call('one','Bash',command='pwd')]),
        (504,0,{'error':'timeout'}),completion(content='Done')]) as proxy:
        request=replace(request_data,coordination=control,identity=replace(request_data.identity,sandbox='read-only',api_base_url=proxy.url))
        events=[]
        result=ApiAgent().run(request,lambda *event:events.append(event),lambda:False)
    assert result.status=='completed' and executed==['Bash']
    assert proxy.requests[2][2]['messages'][-1]['role']=='tool'
    assert len([data for kind,data in events if kind=='model_usage' and data['status']=='completed'])==2


def test_coordinated_progress_renews_window_without_hiding_stalled_requests(request_data, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv('TEST_AGENT_KEY','fixture-key')
    monkeypatch.setattr('subjective_devagents_fastapi.language_models.strategies.execute_agent_tool',lambda *_:'done')
    control=SimpleNamespace(context=lambda:'test',revoked=lambda:False,guard=lambda *_:None,observed=lambda *_:None)
    replies=[completion(tool_calls=[tool_call('one','Bash',command='pwd')]),completion(tool_calls=[tool_call('two','Bash',command='pwd')]),completion(content='Done')]
    with ScriptedProxy([(status,.2,body) for status,_,body in replies]) as proxy:
        request=replace(request_data,timeout=.5,coordination=control,identity=replace(request_data.identity,sandbox='read-only',api_base_url=proxy.url))
        started=time.monotonic()
        result=ApiAgent().run(request,lambda *_:None,lambda:False)
    assert result.status=='completed' and time.monotonic()-started>.5


@pytest.mark.parametrize(('name', 'arguments', 'changed', 'expected'), [
    ('Grep', {'pattern': 'example'}, False, 'blocked'),
    ('Bash', {'command': 'rg pytest .'}, False, 'blocked'),
    ('Edit', {'file_path': 'example.txt'}, False, 'blocked'),
    ('Edit', {'file_path': 'example.txt'}, True, 'completed'),
    ('Bash', {'command': 'sed -i s/example/fixed/ example.txt'}, True, 'completed'),
    ('Bash', {'command': 'pytest -q'}, False, 'completed'),
    ('Bash', {'command': 'python fix.py'}, True, 'blocked'),
])
def test_coder_scoping_window_requires_evidence(request_data, monkeypatch, name, arguments, changed, expected):
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    now = 0
    monkeypatch.setattr(strategies, 'time', SimpleNamespace(monotonic=lambda: now))
    calls = []

    async def respond(_identity, _token, _messages, _tools, timeout, _cancelled):
        nonlocal now
        calls.append(timeout)
        now += min(2, timeout)
        if timeout < 2:
            return strategies.ModelResult('timed_out', error_code='timed_out')
        if len(calls) == 3:
            return {'content': 'Done'}, 'stop', {}
        return {'tool_calls': [tool_call(str(len(calls)), name, **arguments)]}, 'tool_calls', {}

    def dispatch(_call, _tools, _identity, _transport, _cancelled, _timeout, emit, *_args):
        if name == 'Edit' and changed:
            emit('file_diff', {'path': arguments['file_path']})
        return 'ok'

    def snapshot(*_args):
        dirty = {'example.txt': 'changed'} if changed and now > 2 else {}
        return {'repo': {'head': 'head', 'dirty': dirty}}

    checkpoints = []
    control = SimpleNamespace(agent_role='coder_agent', context=lambda: 'test', revoked=lambda: False,
                              checkpoint=checkpoints.append)
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', dispatch)
    monkeypatch.setattr(strategies, 'workspace_snapshot', snapshot)
    monkeypatch.setattr(strategies, 'bash_file_diffs', lambda *_args: [])
    result = agent.run(replace(request_data, coordination=control), lambda *_: None, lambda: False)

    assert result.status == expected
    if expected == 'blocked':
        assert now == request_data.timeout
        assert result.error_code == 'coder_scoping_limit'
        # The compact scoping checkpoint travels with the BLOCKED result (one journal transaction).
        assert result.checkpoint['reason'] == 'coder_scoping_limit' and result.checkpoint['schema'] == 'scoping/1'
        assert not any(c.get('reason') == 'coder_scoping_limit' for c in checkpoints)
    else:
        assert now > request_data.timeout


def test_coder_slow_search_stops_on_the_clock(request_data, monkeypatch):
    """Two slow rounds may still edit. A third, after three minutes with no edit, stops."""
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    now = 0
    monkeypatch.setattr(strategies, 'time', SimpleNamespace(monotonic=lambda: now))
    calls = []

    async def respond(_identity, _token, _messages, _tools, timeout, _cancelled):
        nonlocal now
        calls.append(timeout)
        now += 100
        return {'tool_calls': [tool_call(str(len(calls)), 'Grep', pattern=f'q{len(calls)}')]}, 'tool_calls', {}

    control = SimpleNamespace(agent_role='coder_agent', context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None)
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', lambda *_args, **_kwargs: 'ok')
    result = agent.run(replace(request_data, timeout=1800, coordination=control), lambda *_: None, lambda: False)

    assert result.status == 'blocked'
    assert result.error_code == 'coder_scoping_limit'
    assert len(calls) == 2
    assert now < 1800


def test_coder_read_only_search_cannot_hold_the_task_window(request_data, monkeypatch):
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    now = 0
    monkeypatch.setattr(strategies, 'time', SimpleNamespace(monotonic=lambda: now))
    timeouts = []

    async def respond(_identity, _token, _messages, _tools, timeout, _cancelled):
        nonlocal now
        now += 0.01
        if timeouts:
            return {'content': 'Done'}, 'stop', {}
        return {'tool_calls': [tool_call('one', 'Bash', command='sed -n p DatasourcePicker.tsx')]}, 'tool_calls', {}

    def dispatch(_call, _tools, _identity, _transport, _cancelled, timeout, *_args):
        timeouts.append(timeout)
        return 'ok'

    control = SimpleNamespace(agent_role='coder_agent', context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None)
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', dispatch)
    monkeypatch.setattr(strategies, 'workspace_snapshot', lambda *_args: {'repo': {'head': 'head', 'dirty': {}}})
    result = agent.run(replace(request_data, timeout=1800, coordination=control), lambda *_: None, lambda: False)

    assert result.status == 'completed'
    assert timeouts == [strategies.CODER_SCOPING_READ_SECONDS]


def test_coder_search_stops_before_the_task_timeout(request_data, monkeypatch):
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    now = 0
    monkeypatch.setattr(strategies, 'time', SimpleNamespace(monotonic=lambda: now))
    calls = []

    async def respond(_identity, _token, _messages, _tools, timeout, _cancelled):
        nonlocal now
        calls.append(timeout)
        now += 0.01
        return {'tool_calls': [tool_call(str(len(calls)), 'Grep', pattern=f'q{len(calls)}')]}, 'tool_calls', {}

    control = SimpleNamespace(agent_role='coder_agent', context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None)
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', lambda *_args, **_kwargs: 'ok')
    result = agent.run(replace(request_data, timeout=100, coordination=control), lambda *_: None, lambda: False)

    assert result.status == 'blocked'
    assert result.error_code == 'coder_scoping_limit'
    assert len(calls) == strategies.CODER_SCOPING_ROUNDS
    assert now < 100


def test_coder_third_repeat_of_a_search_stops_the_turn(request_data, monkeypatch):
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    now = 0
    monkeypatch.setattr(strategies, 'time', SimpleNamespace(monotonic=lambda: now))
    executed = []

    async def respond(_identity, _token, _messages, _tools, timeout, _cancelled):
        nonlocal now
        now += 0.01
        return {'tool_calls': [tool_call(str(len(executed) + 1), 'Read', file_path='config.py')]}, 'tool_calls', {}

    def dispatch(*_args, **_kwargs):
        executed.append('Read')
        return 'file body'

    control = SimpleNamespace(agent_role='coder_agent', context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None)
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', dispatch)
    result = agent.run(replace(request_data, timeout=100, coordination=control), lambda *_: None, lambda: False)

    assert result.status == 'blocked'
    assert result.error_code == 'coder_scoping_limit'
    assert executed == ['Read']
    assert now < 100


def test_coordinated_model_timeout_exhaustion_has_explicit_reason(request_data, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv('TEST_AGENT_KEY','fixture-key')
    control=SimpleNamespace(context=lambda:'test',revoked=lambda:False)
    with ScriptedProxy([(504,0,{'error':'timeout'})]*3) as proxy:
        request=replace(request_data,coordination=control,identity=replace(request_data.identity,api_base_url=proxy.url))
        result=ApiAgent().run(request,lambda *_:None,lambda:False)
    assert result.error_code=='model_request_timed_out' and len(proxy.requests)==3


def test_provider_usage_reaches_activity_receipt_without_estimation(request_data, monkeypatch):
    monkeypatch.setenv('TEST_AGENT_KEY','fixture-key')
    status,delay,body=completion(content='Done')
    body['usage']={'prompt_tokens':100,'completion_tokens':50,'total_tokens':150,'prompt_tokens_details':{'cached_tokens':20,'cached_creation_tokens':10}}
    with ScriptedProxy([(status,delay,body)]) as proxy:
        events=[]
        result=ApiAgent().run(replace(request_data,identity=replace(request_data.identity,api_base_url=proxy.url)),lambda *event:events.append(event),lambda:False)
    receipt=[data for kind,data in events if kind=='model_usage' and data['status']=='completed'][0]
    assert result.status=='completed' and receipt['input_tokens']==100 and receipt['total_tokens']==150 and receipt['cache_read_tokens']==20


def _fixed_deadline_turn(request_data, monkeypatch, *, successor, answers):
    """A coordinated turn on a fixed 1000 s deadline whose model answers take 600 s each."""
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies
    from subjective_devagents_fastapi.schedulers.models import ExecutionPolicy

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    now = 0.0
    monkeypatch.setattr(strategies, 'time', SimpleNamespace(monotonic=lambda: now))
    calls = []

    async def respond(_identity, _token, _messages, _tools, timeout, _cancelled):
        nonlocal now
        calls.append(timeout)
        if len(calls) > answers:
            now += timeout
            return strategies.ModelResult("timed_out", error_code="timed_out")
        now += 600
        return {'tool_calls': [tool_call(str(len(calls)), 'Read', file_path=f'f{len(calls)}.py')]}, 'tool_calls', {}

    events = []
    control = SimpleNamespace(context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None,
                              successor_available=successor,
                              execution_policy=ExecutionPolicy(guard_coder_scoping=False, fixed_deadline=True))
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', lambda *_a, **_k: 'file body')
    result = agent.run(replace(request_data, timeout=1000, coordination=control),
                       lambda kind, data: events.append((kind, data)), lambda: False)
    return result, events, calls


def test_turn_limit_while_still_working_hands_off_to_a_successor(request_data, monkeypatch):
    """TAGGY-3575 turn 84c8378e: 85 steady answers, then the fixed 1800 s deadline ended the turn
    as "Model request timed out after retries" and the crew run failed. Out of time while
    working is a handoff: the successor continues from the checkpoint."""
    result, events, _ = _fixed_deadline_turn(request_data, monkeypatch, successor=True, answers=2)
    assert result.status == 'failed' and result.error_code == 'context_handoff'
    assert result.checkpoint is not None
    assert any(kind == 'turn_limit_handoff' for kind, _ in events)


def test_turn_limit_hands_off_when_the_last_model_call_is_squeezed_out(request_data, monkeypatch):
    # One answer at 600 s; the following calls stall, and the last one gets only what is left of
    # the 1000 s deadline and times out exactly there.
    result, events, calls = _fixed_deadline_turn(request_data, monkeypatch, successor=True, answers=1)
    assert result.error_code == 'context_handoff'
    assert len(calls) >= 2 and calls[-1] < 400


def test_turn_limit_without_a_successor_or_without_progress_still_times_out(request_data, monkeypatch):
    result, _, _ = _fixed_deadline_turn(request_data, monkeypatch, successor=False, answers=2)
    assert result.status == 'timed_out'
    result, events, _ = _fixed_deadline_turn(request_data, monkeypatch, successor=True, answers=0)
    assert result.error_code == 'model_request_timed_out'
    assert not any(kind == 'turn_limit_handoff' for kind, _ in events)


def test_model_refused_on_every_try_ends_as_not_served_not_a_retryable_error(request_data, monkeypatch):
    """Three refusals in a row: no connected account serves the model. Retrying the dispatch
    cannot help, so the turn says so and the person picks another model for the agent."""
    from types import SimpleNamespace
    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    control = SimpleNamespace(context=lambda: 'test', revoked=lambda: False)
    refusal = (400, 0, {'error': {'message': 'The requested model claude-x is not supported for this account'}})
    with ScriptedProxy([refusal] * 3) as proxy:
        request = replace(request_data, coordination=control, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.error_code == 'model_not_served' and len(proxy.requests) == 3


def test_reply_cut_off_at_the_output_limit_asks_for_smaller_steps(request_data, monkeypatch):
    """2026-12-12: Sonnet wrote 32,000 output tokens (a whole file in one reply) and the turn
    failed as incomplete_provider_output. A cut-off reply ran nothing: keep only its start,
    ask for smaller steps and continue."""
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(content="x" * 50_000, finish_reason="length"),
        completion(tool_calls=[tool_call("1", "Bash", command="echo hi")]),
        completion(content="Done in smaller steps."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "Done in smaller steps."
    second = proxy.requests[1][2]["messages"]
    assert second[-1]["role"] == "user" and "output limit" in second[-1]["content"]
    assert second[-2]["role"] == "assistant" and len(second[-2]["content"]) < 2_100


def test_replies_cut_off_again_and_again_still_fail(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([completion(content="x", finish_reason="length") for _ in range(4)]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "failed" and result.error_code == "incomplete_provider_output"
    assert len(proxy.requests) == 3


def test_tool_loop_limit_while_still_working_hands_off_to_a_successor(request_data, monkeypatch):
    """2026-12-12: a Coder continued after its time budget and its second turn failed at the
    200-step limit, which ended the task. The step limit is a budget like the deadline."""
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models import strategies
    from subjective_devagents_fastapi.schedulers.models import ExecutionPolicy

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    monkeypatch.setattr(strategies, 'MAX_TOOL_ROUNDS', 5)
    calls = []

    async def respond(_identity, _token, _messages, _tools, _timeout, _cancelled):
        calls.append(1)
        return {'tool_calls': [tool_call(str(len(calls)), 'Read', file_path=f'f{len(calls)}.py')]}, 'tool_calls', {}

    events = []
    control = SimpleNamespace(context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None,
                              successor_available=True,
                              execution_policy=ExecutionPolicy(guard_coder_scoping=False, fixed_deadline=True))
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    monkeypatch.setattr(agent, '_dispatch', lambda *_a, **_k: 'file body')
    result = agent.run(replace(request_data, timeout=1000, coordination=control),
                       lambda kind, data: events.append((kind, data)), lambda: False)
    assert result.status == 'failed' and result.error_code == 'context_handoff'
    assert len(calls) == 5
    assert any(kind == 'activity' and '5-step turn limit' in data['text'] for kind, data in events)


def test_a_write_waits_out_a_journal_restart_instead_of_failing(request_data, monkeypatch):
    """2026-12-12 18:21 UTC: a Chat API deploy kept the journal away for minutes and agents that
    ran a command then failed with coordination_unavailable. The write waits and then runs."""
    from subjective_devagents_fastapi.language_models.contracts import ModelError

    class Coordination:
        def __init__(self):
            self.guards, self.waits = 0, 0

        def revoked(self):
            return False

        def context(self):
            return "Coordinated test workspace."

        def guard(self, name, arguments):
            self.guards += 1
            if self.guards <= 2:
                raise ModelError('coordination_unavailable', 'down')

        def wait_out_outage(self, cancelled):
            self.waits += 1
            return True

        def observed(self, name, ok):
            pass

    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    target = request_data.identity.workspace + "/note.txt"
    open(target, "w").write("source")
    coordination = Coordination()
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Read", file_path=target)]),
        completion(content="Read it."),
    ]) as proxy:
        request = replace(request_data, coordination=coordination,
                          identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "Read it."
    assert coordination.waits == 2 and coordination.guards == 3
    assert "source" in proxy.requests[1][2]["messages"][-1]["content"]


from subjective_devagents_fastapi.language_models.contracts import ModelResult  # noqa: E402


def _coordinated(**extra):
    from types import SimpleNamespace

    from subjective_devagents_fastapi.schedulers.models import ExecutionPolicy

    return SimpleNamespace(context=lambda: 'test', revoked=lambda: False, checkpoint=lambda *_: None,
                           successor_available=True,
                           execution_policy=ExecutionPolicy(guard_coder_scoping=False, fixed_deadline=True), **extra)


def test_a_short_rate_limit_is_waited_out_inside_the_turn(request_data, monkeypatch):
    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    monkeypatch.setattr(strategies, 'RATE_LIMIT_UNKNOWN_WAIT', 0.2)
    answers = [ModelResult('failed', error_code='rate_limited'),
               ({'content': 'Done after the wait.'}, 'stop', {})]

    async def respond(*_args):
        return answers.pop(0)

    events = []
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    result = agent.run(replace(request_data, timeout=1000, coordination=_coordinated()),
                       lambda kind, data: events.append((kind, data)), lambda: False)
    assert result.status == 'completed' and result.text == 'Done after the wait.'
    assert any(kind == 'activity' and 'rate-limited; retrying' in data['text'] for kind, data in events)


def test_a_long_rate_limit_ends_the_turn_with_the_reset_time(request_data, monkeypatch):
    """2026-12-13: every Claude account cooled down for an hour. The turn stops with the reset
    time so the journal resumes the task then, instead of failing it."""
    monkeypatch.setenv('TEST_AGENT_KEY', 'fixture-key')
    calls = []

    async def respond(*_args):
        calls.append(1)
        return ModelResult('failed', error_code='rate_limited', retry_after=3600)

    events = []
    agent = ApiAgent()
    monkeypatch.setattr(agent, '_call', respond)
    result = agent.run(replace(request_data, timeout=1000, coordination=_coordinated()),
                       lambda kind, data: events.append((kind, data)), lambda: False)
    assert result.status == 'failed' and result.error_code == 'rate_limited' and result.retry_after == 3600
    assert len(calls) == 1
    assert any(kind == 'activity' and 'about 60 min' in data['text'] for kind, data in events)


def test_the_proxy_reset_time_is_read_from_its_429():
    from subjective_devagents_fastapi.language_models.strategies import retry_after_seconds

    assert retry_after_seconds({'retry-after': '42'}) == 42
    body = json.dumps({'error': {'code': 'model_cooldown', 'reset_seconds': 3661}})
    assert retry_after_seconds({}, body) == 3661
    assert retry_after_seconds({}, '{"error": {"type": "rate_limit_error"}}') is None


def test_crew_and_direct_runs_resume_after_a_rate_limit():
    from subjective_devagents_fastapi.schedulers.models import Action, ExecutionOutcome
    from subjective_devagents_fastapi.schedulers.simple_v1 import SimpleV1

    decision = SimpleV1().on_outcome(ExecutionOutcome('failed', None, 'rate_limited', None, ''))
    assert decision.action == Action.RESUME_EXECUTION


def test_claude_steps_are_sent_with_a_bounded_reasoning_effort(request_data, monkeypatch):
    """2026-12-13: with no effort sent, Sonnet reasoned 11k-29k tokens (2-5 min) before each grep."""
    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    for provider, expected in (("claude", "medium"), ("codex", None)):
        with ScriptedProxy([completion(content="ok")]) as proxy:
            identity = replace(request_data.identity, api_base_url=proxy.url, provider=provider)
            ApiAgent().run(replace(request_data, identity=identity), lambda *_: None, lambda: False)
        assert proxy.requests[0][2].get("reasoning_effort") == expected
    monkeypatch.setattr(strategies, "CLAUDE_REASONING_EFFORT", "")
    with ScriptedProxy([completion(content="ok")]) as proxy:
        identity = replace(request_data.identity, api_base_url=proxy.url, provider="claude")
        ApiAgent().run(replace(request_data, identity=identity), lambda *_: None, lambda: False)
    assert "reasoning_effort" not in proxy.requests[0][2]


def test_an_empty_reply_is_asked_again_instead_of_failing_the_turn(request_data, monkeypatch):
    """2026-12-13: one empty Sonnet reply (no text, no tool call) ended a Coder turn after 47
    good steps as incomplete_provider_output. It ran nothing: ask again and continue."""
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="echo hi")]),
        completion(content=""),
        completion(content="Done."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and result.text == "Done."
    third = proxy.requests[2][2]["messages"]
    assert third[-1]["role"] == "user" and "was empty" in third[-1]["content"]
    assert third[-2]["role"] == "tool"   # the empty assistant reply is not sent back


def test_empty_replies_again_and_again_still_fail(request_data, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([completion(content="") for _ in range(4)]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "failed" and result.error_code == "incomplete_provider_output"
    assert len(proxy.requests) == 3


def test_one_command_past_its_own_limit_is_stopped_and_the_turn_goes_on(request_data, monkeypatch):
    """2026-12-13: a Selenium agent started `npx vite` in the foreground; it ran until the
    30-minute turn deadline and the task failed as tool_timed_out."""
    from subjective_devagents_fastapi.language_models import strategies

    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    monkeypatch.setattr(strategies, "TOOL_CALL_SECONDS", 1.0)
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Bash", command="sleep 30")]),
        completion(content="Started it in the background instead."),
    ]) as proxy:
        request = replace(request_data, timeout=20,
                          identity=replace(request_data.identity, api_base_url=proxy.url))
        started = time.monotonic()
        result = ApiAgent().run(request, lambda *_: None, lambda: False)
    assert result.status == "completed" and time.monotonic() - started < 15
    tool_message = proxy.requests[1][2]["messages"][-1]
    assert tool_message["role"] == "tool" and "TOOL_CALL_TIMED_OUT" in tool_message["content"]
    assert "nohup" in tool_message["content"]


def test_grep_skips_dependency_folders(request_data, monkeypatch):
    workspace = request_data.identity.workspace
    os.makedirs(os.path.join(workspace, "src"))
    os.makedirs(os.path.join(workspace, "node_modules", "pkg"))
    with open(os.path.join(workspace, "src", "app.ts"), "w") as handle:
        handle.write("const needle = 1;\n")
    with open(os.path.join(workspace, "node_modules", "pkg", "index.js"), "w") as handle:
        handle.write("var needle = 2;\n")
    monkeypatch.setenv("TEST_AGENT_KEY", "fixture-key")
    with ScriptedProxy([
        completion(tool_calls=[tool_call("1", "Grep", pattern="needle")]),
        completion(content="Found it."),
    ]) as proxy:
        request = replace(request_data, identity=replace(request_data.identity, api_base_url=proxy.url))
        ApiAgent().run(request, lambda *_: None, lambda: False)
    found = proxy.requests[1][2]["messages"][-1]["content"]
    assert "app.ts" in found and "node_modules" not in found


def test_an_autonomous_strategy_answers_askuser_with_decide_yourself(request_data):
    """2026-12-13: a Plan, Build, Verify Coder asked a question and the task waited for the
    person for good. Autonomous strategies answer it; authorization questions still go out."""
    from types import SimpleNamespace

    from subjective_devagents_fastapi.language_models.strategies import AUTONOMOUS_ASK_REPLY
    from subjective_devagents_fastapi.schedulers.models import ExecutionPolicy

    asked = []
    coordination = SimpleNamespace(
        execution_policy=ExecutionPolicy(autonomous=True), direct_execution=True, pending_user_decision='q-1',
        ask=lambda arguments: asked.append(arguments) or '[COORDINATION] Pending decision: q-1',
        activity=lambda _name: None)
    tools = {"AskUser": {}}

    def call(**arguments):
        return ApiAgent._dispatch({"id": "1", "function": {"name": "AskUser", "arguments": json.dumps(arguments)}},
                                  tools, request_data.identity, None, lambda: False, 5, lambda *_: None,
                                  coordination=coordination)

    assert call(question="Which menu style?") == AUTONOMOUS_ASK_REPLY and not asked
    blocked = call(question="Delete the production table?", category="DESTRUCTIVE_ACTION_AUTHORIZATION",
                   decision_id="drop-1")
    assert asked and getattr(blocked, "status", None) == "blocked"


def test_a_read_only_dispatch_is_told_what_it_may_run(identity):
    """2026-12-13: read-only roles were told Bash was unavailable, then ran commands that were refused."""
    from subjective_devagents_fastapi.language_models.strategies import agent_system_prompt, read_only_rule
    assert read_only_rule({"Read"}) == "This session is read-only: Bash, Write and Edit are unavailable."
    rule = read_only_rule({"Read", "Bash"}, {"test_exec": True, "build_exec": False, "browser_exec": True})
    assert "Bash runs read commands" in rule and "pytest" in rule and "playwright" in rule
    assert "npm run build" not in rule
    reader = replace(identity, sandbox="read-only")
    assert "pytest" in agent_system_prompt(reader, tools={"Bash", "Read"}, runtime_profile={"test_exec": True})


def test_an_autonomous_task_is_not_told_to_ask_the_person(identity):
    from subjective_devagents_fastapi.language_models.strategies import agent_system_prompt
    prompt = agent_system_prompt(identity, autonomous=True)
    assert "AskUser" not in prompt and "Nobody answers questions" in prompt
