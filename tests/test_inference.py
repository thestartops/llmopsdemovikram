import ssl
from urllib.error import URLError

import pytest

import inference
from inference import HTTPObservation, InferenceError, Readiness, Settings, complete, ready

MODEL = "llama-3.1-8b-instruct"
PROMPT = [{"role": "user", "content": "hi"}]


def litellm(url: str) -> Settings:
    return Settings("litellm", MODEL, url, "sk-test")


def chat_reply(text: str = "Hello there.", tokens: int = 3) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {"completion_tokens": tokens}}


def test_defaults_to_mock():
    settings = Settings.from_env()
    assert (settings.backend, settings.model) == ("mock", MODEL)


def test_reads_litellm_settings(monkeypatch):
    monkeypatch.setenv("MODEL_BACKEND", "LiteLLM")
    monkeypatch.setenv("LLM_API_URL", "https://llm.kind.local:8443/")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    settings = Settings.from_env()
    assert (settings.backend, settings.api_url, settings.api_key) == ("litellm", "https://llm.kind.local:8443", "sk-test")
    assert "sk-test" not in repr(settings)


@pytest.mark.parametrize("env, problem", [
    ({"MODEL_BACKEND": "vllm"}, "MODEL_BACKEND"),
    ({"MODEL_BACKEND": "litellm"}, "LLM_API_URL"),
    ({"MODEL_BACKEND": "litellm", "LLM_API_URL": "https://edge/v1"}, "LLM_API_URL"),
    ({"MODEL_BACKEND": "litellm", "LLM_API_URL": "https://user:pw@edge"}, "LLM_API_URL"),
    ({"MODEL_BACKEND": "litellm", "LLM_API_URL": "ftp://edge"}, "LLM_API_URL"),
    ({"MODEL_BACKEND": "litellm", "LLM_API_URL": "https://edge", "MODEL_NAME": " "}, "MODEL_NAME"),
    ({"MODEL_BACKEND": "litellm", "LLM_API_URL": "https://edge"}, "LLM_API_KEY"),
    ({"MODEL_BACKEND": "litellm", "LLM_API_URL": "https://edge", "LLM_API_KEY": "sk test"}, "LLM_API_KEY"),
])
def test_rejects_bad_config(monkeypatch, env, problem):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=problem):
        Settings.from_env()


def test_ready_when_key_can_see_the_model(gateway):
    gateway.replies["/v1/models"] = (200, {"data": [{"id": "other"}, {"id": MODEL}]}, {})
    assert ready(litellm(gateway.url)) == Readiness(True, "Model access verified")
    assert gateway.calls[0]["headers"]["authorization"] == "Bearer sk-test"


@pytest.mark.parametrize("reply, detail", [
    ((200, {"data": [{"id": "other"}]}, {}), "Key cannot use this model"),
    ((401, {"error": "bad key"}, {}), "Key rejected (HTTP 401)"),
    ((403, {"error": "no access"}, {}), "Key rejected (HTTP 403)"),
    ((502, {"error": "upstream"}, {}), "Gateway returned HTTP 502"),
    ((200, b"not json", {}), "Gateway sent an invalid reply"),
])
def test_not_ready_says_why(gateway, reply, detail):
    gateway.replies["/v1/models"] = reply
    assert ready(litellm(gateway.url)) == Readiness(False, detail)


def test_not_ready_when_unreachable():
    assert ready(litellm("http://127.0.0.1:9")) == Readiness(False, "Gateway unreachable")


def untrusted_certificate(*args, **kwargs):
    # what urllib raises when the edge certificate is self-signed or from a staging CA
    raise URLError(ssl.SSLCertVerificationError(1, "certificate verify failed: self-signed certificate"))


def test_names_an_untrusted_certificate(monkeypatch):
    monkeypatch.setattr(inference, "urlopen", untrusted_certificate)
    assert ready(litellm("https://edge")) == Readiness(False, "TLS certificate not trusted")
    with pytest.raises(InferenceError, match="SSL_CERT_FILE"):
        complete(litellm("https://edge"), PROMPT, 64)


def test_mock_needs_no_server():
    answer = complete(Settings("mock", MODEL, ""), [{"role": "user", "content": "How do I connect to LiteLLM?"}], 64)
    assert "MODEL_BACKEND=litellm" in answer.text
    assert answer.http is None


def test_chat_through_gateway(gateway):
    gateway.replies["/v1/chat/completions"] = (200, chat_reply("  Hello there.  "), {"x-litellm-call-id": "call-123"})
    answer = complete(litellm(gateway.url), PROMPT, 64, request_id="req-1")

    assert (answer.text, answer.output_tokens) == ("Hello there.", 3)
    assert answer.http == HTTPObservation(200, None, "call-123")
    sent = gateway.calls[0]
    assert sent["headers"]["authorization"] == "Bearer sk-test"
    assert sent["headers"]["x-request-id"] == "req-1"
    assert sent["body"]["model"] == MODEL
    assert sent["body"]["stream"] is False
    assert "frequency_penalty" not in sent["body"]
    assert "presence_penalty" not in sent["body"]


def test_sends_penalties_only_when_set(gateway):
    gateway.replies["/v1/chat/completions"] = (200, chat_reply(), {})
    complete(litellm(gateway.url), PROMPT, 64, frequency_penalty=0.5)
    body = gateway.calls[0]["body"]
    assert body["frequency_penalty"] == 0.5
    assert "presence_penalty" not in body


def test_drops_odd_correlation_ids(gateway):
    headers = {"x-request-id": "bad id <b>", "x-litellm-call-id": "x" * 200}
    gateway.replies["/v1/chat/completions"] = (200, chat_reply(), headers)
    assert complete(litellm(gateway.url), PROMPT, 64).http == HTTPObservation(200)


@pytest.mark.parametrize("reply, problem", [
    ((401, {"error": "bad key"}, {}), r"denied the request \(HTTP 401\)"),
    ((500, {"error": "boom"}, {}), "returned HTTP 500"),
    ((200, b"<html>", {}), "valid JSON"),
    ((200, {"choices": []}, {}), "unexpected response"),
    ((200, chat_reply("   "), {}), "empty reply"),
])
def test_chat_errors(gateway, reply, problem):
    gateway.replies["/v1/chat/completions"] = reply
    with pytest.raises(InferenceError, match=problem):
        complete(litellm(gateway.url), PROMPT, 64)


def test_errors_keep_status_and_call_id(gateway):
    gateway.replies["/v1/chat/completions"] = (403, {}, {"x-litellm-call-id": "call-9"})
    with pytest.raises(InferenceError) as error:
        complete(litellm(gateway.url), PROMPT, 64)
    assert error.value.http == HTTPObservation(403, None, "call-9")


def test_unreachable_gateway():
    with pytest.raises(InferenceError, match="unreachable"):
        complete(litellm("http://127.0.0.1:9"), PROMPT, 64)
