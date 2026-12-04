"""Interactive UI for the model serving demo."""

from html import escape
from pathlib import Path
from uuid import uuid4

import streamlit as st

from inference import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    Completion,
    InferenceError,
    Message,
    Readiness,
    Settings,
    complete,
    ready,
)
from request_details import ChatTrace, details_html

STARTER_PROMPTS = (
    ("What is model serving?", ":material/deployed_code:"),
    ("Why does the first request take longer?", ":material/timer:"),
    ("How do I connect to LiteLLM?", ":material/swap_horiz:"),
)

st.set_page_config(page_title="Model Serving Demo", page_icon=":material/deployed_code:", layout="wide")
st.html(Path(__file__).with_name(".streamlit") / "ui.css")
intro = st.container(key="chat_intro", gap=None)
intro.title("Model Serving Demo", anchor=False)

try:
    settings = Settings.from_env()
except ValueError as error:
    st.error(str(error))
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.last_completion = None
    st.session_state.failed_prompt = None
    st.session_state.failed_error = None
st.session_state.setdefault("total_output_tokens", None)
st.session_state.setdefault("chat_trace", None)

history: list[Message] = st.session_state.history
last_completion: Completion | None = st.session_state.last_completion
demo_mode = settings.backend == "mock"


@st.cache_data(ttl=15, show_spinner=False)
def gateway_status(_settings: Settings) -> Readiness:
    # one gateway check per 15s, not one per click. refresh clears it
    return ready(_settings)


def clear_chat() -> None:
    st.session_state.update(
        history=[], last_completion=None, failed_prompt=None, failed_error=None,
        total_output_tokens=None, chat_trace=None,
    )


with st.sidebar:
    readiness = gateway_status(settings)
    available = readiness.ok
    if demo_mode:
        backend = "Scripted demo"
        model_id = ""
    else:
        backend = "LiteLLM gateway"
        model_id = f"<dt>Model alias</dt><dd>{escape(settings.model)}</dd>"
    status_color = "ready" if available else "waiting"
    st.html(f"""
        <dl class="model-status">
            <dt>Backend</dt><dd>{backend}</dd>
            {model_id}
            <dt>Status</dt>
            <dd class="service-status {status_color}"><span aria-hidden="true"></span>{escape(readiness.detail)}</dd>
        </dl>
        <h2 class="inference-heading">Inference</h2>
    """)

    sampling_help = "Applies to model replies. The demo uses scripted responses." if demo_mode else None
    temperature = st.slider(
        "Temperature", 0.0, 2.0, DEFAULT_TEMPERATURE, 0.05, format="%.2f", help=sampling_help,
    )
    top_p = st.slider(
        "Top-P", 0.1, 1.0, DEFAULT_TOP_P, 0.05, format="%.2f", help=sampling_help,
    )
    max_tokens = st.slider("Max reply tokens", 32, 512, 256, step=32, help=sampling_help)
    with st.expander("Advanced sampling"):
        frequency_penalty = st.slider(
            "Frequency penalty", -2.0, 2.0, 0.0, 0.1,
            help="Higher values discourage tokens in proportion to how often they have already appeared.",
        )
        presence_penalty = st.slider(
            "Presence penalty", -2.0, 2.0, 0.0, 0.1,
            help="Higher values discourage tokens that have already appeared and encourage new words.",
        )
        if demo_mode:
            st.caption("Sampling settings apply when a model backend is connected.")

    with st.container(key="sidebar_actions", gap="small"):
        clear_column, refresh_column = st.columns(2, gap="small")
        clear_column.button("Clear chat", icon=":material/delete:", on_click=clear_chat, width="stretch")
        refresh_column.button(
            "Refresh", icon=":material/refresh:", help="Check the gateway again.",
            on_click=gateway_status.clear, width="stretch",
        )

    request_count = len(history) // 2
    output_tokens = st.session_state.total_output_tokens
    elapsed_ms = last_completion.elapsed_ms if last_completion else 0
    with st.container(key="session_metrics", gap="small"):
        requests_column, tokens_column = st.columns(2, gap="small")
        requests_column.metric(
            "Requests", request_count, border=True, help="Requests that returned a reply in this chat.",
        )
        tokens_column.metric(
            "Tokens", 0 if not request_count else output_tokens,
            border=True, help="Total output tokens reported by the model server in this chat.",
        )
        st.metric(
            "Latency", f"{elapsed_ms / 1000:.2f}s", border=True, help="Round-trip time for the most recent reply.",
        )

if demo_mode:
    intro.caption("Try the chat with scripted replies on any machine.")
if not available:
    st.warning(f"Chat is paused: {readiness.detail}. Fix it, then press **Refresh**.")

with st.expander("Request Details"):
    details_slot = st.empty()
trace: ChatTrace | None = st.session_state.chat_trace
details_slot.html(details_html(settings, trace))

prompt = None
if not history and not st.session_state.failed_prompt:
    with st.container(key="starter_prompts", gap="small"):
        st.subheader("Try a prompt", anchor=False)
        for column, (starter, icon) in zip(st.columns(len(STARTER_PROMPTS)), STARTER_PROMPTS):
            if column.button(starter, icon=icon, width="stretch", disabled=not available):
                prompt = starter

for entry in history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])

if st.session_state.failed_prompt:
    with st.chat_message("user"):
        st.markdown(st.session_state.failed_prompt)
    st.error(st.session_state.failed_error)
    if st.button("Retry last prompt", disabled=not available):
        prompt = st.session_state.failed_prompt

typed_prompt = st.chat_input("Ask a question", max_chars=2000, disabled=not available)
prompt = (typed_prompt or prompt or "").strip()
if prompt:
    message: Message = {"role": "user", "content": prompt}
    request_id = str(uuid4())
    trace = ChatTrace(request_id)
    details_slot.html(details_html(settings, trace))
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Waiting for a reply…"):
        try:
            answer = complete(
                settings, [*history, message], max_tokens,
                temperature=temperature, top_p=top_p,
                frequency_penalty=frequency_penalty, presence_penalty=presence_penalty,
                request_id=request_id,
            )
        except InferenceError as error:
            gateway_status.clear()
            st.session_state.chat_trace = ChatTrace(request_id, error.http)
            st.session_state.failed_prompt = prompt
            st.session_state.failed_error = str(error)
        else:
            st.session_state.chat_trace = ChatTrace(request_id, answer.http)
            history.extend([message, {"role": "assistant", "content": answer.text}])
            st.session_state.last_completion = answer
            if answer.output_tokens is not None:
                total_output_tokens = st.session_state.total_output_tokens or 0
                st.session_state.total_output_tokens = total_output_tokens + answer.output_tokens
            st.session_state.failed_prompt = None
            st.session_state.failed_error = None
    st.rerun()
