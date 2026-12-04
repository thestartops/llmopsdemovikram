"""Chat and readiness checks for the demo, vLLM, and LiteLLM backends."""

import json
import os
from dataclasses import dataclass, field
from http.client import HTTPException
from re import fullmatch
from time import perf_counter
from typing import Literal, TypedDict
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class HTTPObservation:
    status: int
    request_id: str | None = None
    litellm_call_id: str | None = None

    @classmethod
    def from_response(cls, response) -> "HTTPObservation":
        headers = getattr(response, "headers", None) or {}

        def identifier(name: str) -> str | None:
            value = headers.get(name, "")
            return value if fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) else None

        return cls(response.status, identifier("x-request-id"), identifier("x-litellm-call-id"))


class InferenceError(RuntimeError):
    def __init__(self, message: str, http: HTTPObservation | None = None):
        super().__init__(message)
        self.http = http


@dataclass(frozen=True)
class Settings:
    backend: str
    model: str
    api_url: str
    api_key: str = field(default="", repr=False)
    chat_ingress: str = "direct"
    llm_api_hop: str = "direct"
    litellm_upstream: str = "unspecified"

    @classmethod
    def from_env(cls) -> "Settings":
        backend = os.getenv("MODEL_BACKEND", "mock").strip().lower()
        if backend not in {"mock", "vllm", "litellm"}:
            raise ValueError("Set MODEL_BACKEND to mock, vllm, or litellm.")
        model = os.getenv("MODEL_NAME", DEFAULT_MODEL).strip()
        api_url = os.getenv("LLM_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
        api_key = ""
        if backend != "mock":
            url = urlsplit(api_url)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.path
                or url.query
                or url.fragment
            ):
                raise ValueError("Set LLM_API_URL to the server origin, such as http://127.0.0.1:8000.")
            if not model:
                raise ValueError("Set MODEL_NAME to the served model name or gateway alias.")
        if backend == "litellm":
            api_key = os.getenv("LLM_API_KEY", "").strip()
            if not api_key or any(not 33 <= ord(char) <= 126 for char in api_key):
                raise ValueError("Set LLM_API_KEY to a LiteLLM virtual key.")
        chat_ingress = route_setting("CHAT_INGRESS", "direct", "envoy")
        llm_api_hop = route_setting("LLM_API_HOP", "direct", "envoy")
        litellm_upstream = route_setting("LITELLM_UPSTREAM", "unspecified", "simulator", "vllm", "inference-pool")
        return cls(backend, model, api_url, api_key, chat_ingress, llm_api_hop, litellm_upstream)


def route_setting(name: str, default: str, *other_values: str) -> str:
    value = os.getenv(name, default).strip().lower()
    choices = (default, *other_values)
    if value not in choices:
        raise ValueError(f"Set {name} to one of {', '.join(choices)}.")
    return value


@dataclass(frozen=True)
class Completion:
    text: str
    elapsed_ms: int
    output_tokens: int | None = None
    http: HTTPObservation | None = None


def ready(settings: Settings) -> bool:
    if settings.backend == "mock":
        return True
    try:
        if settings.backend == "litellm":
            request = api_request(settings, "/v1/models")
            with urlopen(request, timeout=2) as response:
                result = json.load(response)
            models = result.get("data") if isinstance(result, dict) else None
            return isinstance(models, list) and any(
                isinstance(model, dict) and model.get("id") == settings.model for model in models
            )
        with urlopen(f"{settings.api_url}/health", timeout=2) as response:
            return response.status == 200
    except (OSError, HTTPException, ValueError):
        return False


def api_request(settings: Settings, path: str, data: bytes | None = None) -> Request:
    request = Request(f"{settings.api_url}{path}", data=data)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if settings.api_key:
        request.add_unredirected_header("Authorization", f"Bearer {settings.api_key}")
    return request


def demo_response(prompt: str) -> str:
    prompt = prompt.lower()
    if "first request" in prompt or "cold start" in prompt:
        return (
            "A cold start includes loading model weights and preparing GPU memory. "
            "Once vLLM's health endpoint responds, send a short request to measure inference separately."
        )
    if "switch" in prompt and "vllm" in prompt:
        return (
            "Set `MODEL_BACKEND=vllm` and start the Docker Compose `gpu` profile. "
            "The chat service will forward messages to the model server over the Compose network."
        )
    if "model serving" in prompt:
        return (
            "Model serving makes a trained model available through an API. Here, Streamlit collects "
            "chat messages, vLLM generates a reply, and the UI displays the response and its round-trip time."
        )
    return "This is a scripted demo reply. Switch to vLLM mode to generate answers with the model."


def complete(
    settings: Settings,
    messages: list[Message],
    max_tokens: int,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    request_id: str | None = None,
) -> Completion:
    started = perf_counter()
    if settings.backend == "mock":
        text = demo_response(messages[-1]["content"])
        return Completion(text, round((perf_counter() - started) * 1000))

    body = {
        "model": settings.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if frequency_penalty:
        body["frequency_penalty"] = frequency_penalty
    if presence_penalty:
        body["presence_penalty"] = presence_penalty
    request = api_request(settings, "/v1/chat/completions", json.dumps(body).encode("utf-8"))
    if request_id:
        request.add_header("X-Request-ID", request_id)
    backend_name = "LiteLLM" if settings.backend == "litellm" else "vLLM"
    http = None
    try:
        with urlopen(request, timeout=120) as response:
            http = HTTPObservation.from_response(response)
            result = json.load(response)
    except HTTPError as error:
        http = HTTPObservation.from_response(error)
        if settings.backend == "litellm" and error.code in (401, 403):
            raise InferenceError(
                f"LiteLLM denied the request (HTTP {error.code}). Check the key and model access.", http,
            ) from error
        raise InferenceError(f"{backend_name} returned HTTP {error.code}. Check the server logs for details.", http) from error
    except (OSError, HTTPException) as error:
        raise InferenceError(f"{backend_name} is unreachable or timed out. Check its readiness and retry.", http) from error
    except ValueError as error:
        raise InferenceError(f"{backend_name} did not return valid JSON.", http) from error

    try:
        text = result["choices"][0]["message"]["content"]
        output_tokens = (result.get("usage") or {}).get("completion_tokens")
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise InferenceError(f"{backend_name} returned an unexpected response.", http) from error
    if not isinstance(text, str) or not text.strip():
        raise InferenceError(f"{backend_name} returned an empty reply.", http)
    return Completion(text.strip(), round((perf_counter() - started) * 1000), output_tokens, http)
