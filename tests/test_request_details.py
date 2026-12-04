from inference import HTTPObservation, Settings
from request_details import ChatTrace, details_html


def test_shows_route_and_ids_escaped():
    settings = Settings("litellm", "<b>model</b>", "https://edge", "sk-test")
    html = details_html(settings, ChatTrace("req-1", HTTPObservation(200, "edge-1", "call-1")))

    assert "<b>model</b>" not in html
    assert "&lt;b&gt;model&lt;/b&gt;" in html
    for value in ("POST https://edge/v1/chat/completions", "req-1", "edge-1", "call-1"):
        assert value in html
    assert "sk-test" not in html


def test_mock_has_no_endpoint():
    html = details_html(Settings("mock", "llama-3.1-8b-instruct", ""), None)
    assert "Endpoint" not in html
    assert "inside Streamlit" in html
