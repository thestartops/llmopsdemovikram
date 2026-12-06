from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def test_mock_chat_from_a_starter_prompt():
    app = run_app()
    assert not app.exception
    next(button for button in app.button if button.label == "How do I connect to LiteLLM?").click().run()

    assert not app.exception
    assert "MODEL_BACKEND=litellm" in app.chat_message[-1].markdown[0].value
    assert app.metric[0].value == "1"


def test_bad_config_stops_with_a_message(monkeypatch):
    monkeypatch.setenv("MODEL_BACKEND", "vllm")
    app = run_app()
    assert [error.value for error in app.error] == ["Set MODEL_BACKEND to mock or litellm."]


def use_gateway(monkeypatch, url: str) -> None:
    monkeypatch.setenv("MODEL_BACKEND", "litellm")
    monkeypatch.setenv("LLM_API_URL", url)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")


def test_chat_is_paused_with_the_reason(monkeypatch):
    use_gateway(monkeypatch, "http://127.0.0.1:9")
    app = run_app()
    assert not app.exception
    assert app.chat_input[0].disabled
    assert "Chat is paused: Gateway unreachable" in app.warning[0].value


def test_gateway_status_is_cached_until_refresh(monkeypatch, gateway):
    gateway.replies["/v1/models"] = (401, {"error": "bad key"}, {})
    use_gateway(monkeypatch, gateway.url)
    app = run_app()
    assert "Key rejected (HTTP 401)" in app.warning[0].value

    app.slider[0].set_value(1.0).run()
    assert len(gateway.calls) == 1

    gateway.replies["/v1/models"] = (200, {"data": [{"id": "llama-3.1-8b-instruct"}]}, {})
    next(button for button in app.button if button.label == "Refresh").click().run()
    assert len(gateway.calls) == 2
    assert not app.warning
    assert not app.chat_input[0].disabled


def test_model_change_rechecks_readiness(monkeypatch, gateway):
    use_gateway(monkeypatch, gateway.url)
    gateway.replies["/v1/models"] = (200, {"data": [{"id": "llama-3.1-8b-instruct"}]}, {})
    app = run_app()
    assert not app.chat_input[0].disabled

    monkeypatch.setenv("MODEL_NAME", "unavailable-model")
    app.run()
    assert app.chat_input[0].disabled
    assert len(gateway.calls) == 2
