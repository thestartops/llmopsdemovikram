"""Render the latest chat request and its configured route."""

from dataclasses import dataclass
from html import escape
from typing import Literal

from inference import HTTPObservation, Settings


@dataclass(frozen=True)
class ChatTrace:
    request_id: str
    result: Literal["pending", "completed", "failed"] = "pending"
    elapsed_ms: int | None = None
    http: HTTPObservation | None = None


def flow_graph(settings: Settings, trace: ChatTrace | None) -> str:
    http = trace.http if trace else None
    received = "observed" if trace else "idle"
    summary = "Send a prompt to follow its route."
    streamlit_status = "Waiting for a prompt"
    target_state, target_label = "idle", "Waiting for a prompt"

    if trace:
        streamlit_status = "Prompt received"
        if trace.result == "pending":
            summary = "Request in progress"
            target_state, target_label = "pending", "In progress"
        elif trace.result == "completed":
            summary = f"Reply received · {trace.elapsed_ms:,} ms"
            streamlit_status = "Reply ready"
            target_state, target_label = "observed", "Reply generated"
        else:
            summary = f"Request failed · {trace.elapsed_ms:,} ms"
            target_state, target_label = "failed", "No HTTP response"
        if http:
            target_state = "failed" if http.status >= 400 else "observed"
            target_label = f"HTTP {http.status}"

    nodes = [("Browser", received, "Prompt submitted" if trace else "Chat session")]
    if settings.chat_ingress == "envoy":
        nodes.append(("Envoy ingress", "configured", "Browser route"))
    nodes.append(("Streamlit app", received, streamlit_status))

    if settings.backend == "mock":
        nodes.append(("Scripted backend", target_state, target_label))
    else:
        engine = "LiteLLM" if settings.backend == "litellm" else "vLLM"
        if settings.llm_api_hop == "envoy":
            nodes.append(("Envoy API gateway", target_state, target_label))
            if engine == "LiteLLM" and http and http.litellm_call_id:
                nodes.append((engine, "observed", "Call ID received"))
            else:
                nodes.append((engine, "configured", "Configured hop"))
        else:
            nodes.append((engine, target_state, target_label))

    if settings.backend == "litellm":
        if settings.litellm_upstream == "inference-pool":
            nodes.append(("Inference gateway", "configured", "InferencePool"))
        upstream = {
            "simulator": "Model simulator",
            "vllm": "vLLM GPU server",
            "inference-pool": "vLLM GPU server",
        }.get(settings.litellm_upstream)
        nodes.append((upstream, "configured", "Configured hop") if upstream else ("Model backend", "idle", "Unobserved"))

    items = "".join(
        f'<li class="flow-node {state}"><strong>{name}</strong><span>{label}</span></li>'
        for name, state, label in nodes
    )
    return (
        '<section class="request-flow" aria-label="Chat request route">'
        f'<p class="flow-summary" role="status">{summary}</p>'
        f'<ol class="flow-route">{items}</ol></section>'
    )


def flow_details(settings: Settings, trace: ChatTrace | None) -> str:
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
        else "HTTP status and returned IDs come from the configured endpoint. Configured hops show the planned route."
    )
    return f'<div class="request-flow"><p class="flow-summary">{note}</p><dl class="flow-details">{items}</dl></div>'
