"""Render the request details panel for the latest chat request."""

from dataclasses import dataclass
from html import escape

from inference import HTTPObservation, Settings


@dataclass(frozen=True)
class ChatTrace:
    request_id: str
    http: HTTPObservation | None = None


def details_html(settings: Settings, trace: ChatTrace | None) -> str:
    rows = []
    if settings.backend != "mock":
        rows.append(("Endpoint", f"POST {settings.api_url}/v1/chat/completions"))
        rows.append(("Model", settings.model))
    if trace:
        rows.append(("App request ID", trace.request_id))
        if trace.http:
            rows.append(("HTTP status", str(trace.http.status)))
            if trace.http.request_id:
                rows.append(("Returned request ID", trace.http.request_id))
            if trace.http.litellm_call_id:
                rows.append(("LiteLLM call ID", trace.http.litellm_call_id))
    items = "".join(f"<dt>{label}</dt><dd>{escape(value)}</dd>" for label, value in rows)
    note = (
        "The scripted backend runs inside Streamlit."
        if settings.backend == "mock"
        else "HTTP status and returned IDs come from the configured endpoint."
    )
    return f'<div class="request-details"><p class="details-note">{note}</p><dl class="details-list">{items}</dl></div>'
