"""An agent with no pinned model used the provider's default env model on trust.

TAGGY-3575 (2026-12-11): the Code Review Agent had no pinned model, so it ran on
SUBJECTIVE_DEVAGENTS_LLM_MODEL_CLAUDE=claude-sonnet-4-5-20250929. Anthropic had retired it;
CLIProxy no longer listed it, and every review failed its first model call with a bare
api_http_error. The default must be checked like a pinned model, with a message that
names the env and what the proxy serves.
"""
import pytest

from subjective_devagents_fastapi.language_models import catalog, legacy
from subjective_devagents_fastapi.language_models.contracts import ModelError



@pytest.fixture
def proxy(monkeypatch):
    monkeypatch.setenv(legacy.PROXY_URL_ENV, 'http://127.0.0.1:1/v1')
    monkeypatch.setenv(legacy.PROXY_KEY_ENV, 'fixture-proxy-key')
    monkeypatch.setenv(legacy.PROXY_MODEL_ENV['claude'], 'claude-sonnet-4-5-20250929')
    served = {'claude': ['claude-opus-5-5', 'claude-sonnet-5', 'claude-sonnet-5-5']}
    monkeypatch.setattr(catalog, 'proxy_models', lambda *a, **k: served)
    return served


def default_identity():
    return legacy.proxy_identity('claude', 'nobody', '/tmp', '/tmp')


def test_retired_default_is_refused_with_its_env_and_alternatives(proxy):
    with pytest.raises(ModelError) as raised:
        legacy.proxy_default_served(default_identity())
    assert raised.value.code == 'model_not_served'
    message = str(raised.value)
    assert 'claude-sonnet-4-5-20250929' in message and 'SUBJECTIVE_DEVAGENTS_LLM_MODEL_CLAUDE' in message
    assert 'claude-sonnet-5-5' in message


def test_served_default_passes(proxy, monkeypatch):
    monkeypatch.setenv(legacy.PROXY_MODEL_ENV['claude'], 'claude-sonnet-5-5')
    legacy.proxy_default_served(default_identity())


def test_unreachable_catalog_is_not_grounds_to_refuse(proxy, monkeypatch):
    def down(*_, **__):
        raise ModelError('model_catalog_unavailable', 'down')
    monkeypatch.setattr(catalog, 'proxy_models', down)
    legacy.proxy_default_served(default_identity())


def test_a_provider_is_usable_without_any_default_model(proxy, monkeypatch):
    """No model id has to be written at setup: the proxy's own list makes the provider usable."""
    monkeypatch.delenv(legacy.PROXY_MODEL_ENV['claude'], raising=False)
    assert legacy.proxy_configured('claude')
    assert not legacy.proxy_configured('grok')  # the proxy serves no grok model here


def test_no_saved_model_and_no_default_asks_for_a_model_instead_of_a_cli_login(proxy, monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.delenv(legacy.PROXY_MODEL_ENV['claude'], raising=False)
    backend = legacy.LegacyLanguageModel.__new__(legacy.LegacyLanguageModel)
    backend.configured = False
    backend.model = SimpleNamespace(identities=SimpleNamespace(register_legacy=lambda identity: None))
    with pytest.raises(ModelError) as raised:
        backend.identity({'provider': 'claude', 'model': '', 'workspace': str(tmp_path)})
    assert raised.value.code == 'model_required' and 'claude-sonnet-5-5' in str(raised.value)


def test_a_refusal_is_final_only_when_the_catalog_drops_the_model_or_every_try_was_refused(proxy, monkeypatch):
    from types import SimpleNamespace
    from subjective_devagents_fastapi.language_models import strategies
    served = SimpleNamespace(provider='claude', model='claude-sonnet-5-5', api_key_env=legacy.PROXY_KEY_ENV)
    retired = SimpleNamespace(provider='claude', model='claude-sonnet-4-5-20250929', api_key_env=legacy.PROXY_KEY_ENV)
    elsewhere = SimpleNamespace(provider='claude', model='claude-sonnet-4-5-20250929', api_key_env='OTHER_KEY')
    assert not strategies.model_gone(served, 1)          # one account lacked it: retry
    assert strategies.model_gone(retired, 1)             # the live catalog no longer lists it
    assert strategies.model_gone(served, 3)              # every rotated request refused it
    assert not strategies.model_gone(elsewhere, 1)       # not a proxy identity: no catalog to ask
