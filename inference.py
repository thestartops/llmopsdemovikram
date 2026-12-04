"""Chat and readiness checks for the scripted demo and the LiteLLM gateway."""

import json
import os
import ssl
from dataclasses import dataclass, field
from http.client import HTTPException
from re import fullmatch
from time import perf_counter
from typing import Literal, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_MODEL = "llama-3.1-8b-instruct"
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

    @classmethod
    def from_env(cls) -> "Settings":
        backend = os.getenv("MODEL_BACKEND", "mock").strip().lower()
        if backend not in {"mock", "litellm"}:
            raise ValueError("Set MODEL_BACKEND to mock or litellm.")
        model = os.getenv("MODEL_NAME", DEFAULT_MODEL).strip()
        api_url = os.getenv("LLM_API_URL", "").strip().rstrip("/")
        api_key = ""
        if backend == "litellm":
            url = urlsplit(api_url)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.path
                or url.query
                or url.fragment
            ):
                raise ValueError("Set LLM_API_URL to the gateway origin, such as https://llm.kind.local:8443.")
            if not model:
                raise ValueError("Set MODEL_NAME to the LiteLLM model name.")
            api_key = os.getenv("LLM_API_KEY", "").strip()
            if not api_key or any(not 33 <= ord(char) <= 126 for char in api_key):
                raise ValueError("Set LLM_API_KEY to a LiteLLM virtual key.")
        return cls(backend, model, api_url, api_key)


@dataclass(frozen=True)
class Completion:
    text: str
    elapsed_ms: int
    output_tokens: int | None = None
    http: HTTPObservation | None = None


@dataclass(frozen=True)
class Readiness:
    ok: bool
    detail: str


def ready(settings: Settings) -> Readiness:
    if settings.backend == "mock":
        return Readiness(True, "Ready")
    try:
        with urlopen(api_request(settings, "/v1/models"), timeout=2) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code in (401, 403):
            return Readiness(False, f"Key rejected (HTTP {error.code})")
        return Readiness(False, f"Gateway returned HTTP {error.code}")
    except (OSError, HTTPException) as error:
        return Readiness(False, "TLS certificate not trusted" if untrusted_tls(error) else "Gateway unreachable")
    except ValueError:
        return Readiness(False, "Gateway sent an invalid reply")
    models = result.get("data") if isinstance(result, dict) else None
    if isinstance(models, list) and any(
        isinstance(model, dict) and model.get("id") == settings.model for model in models
    ):
        return Readiness(True, "Model access verified")
    return Readiness(False, "Key cannot use this model")


def untrusted_tls(error: Exception) -> bool:
    # urllib wraps handshake failures in URLError
    cause = error.reason if isinstance(error, URLError) else error
    return isinstance(cause, ssl.SSLCertVerificationError)


def api_request(settings: Settings, path: str, data: bytes | None = None) -> Request:
    request = Request(f"{settings.api_url}{path}", data=data)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    request.add_unredirected_header("Authorization", f"Bearer {settings.api_key}")
    return request


def demo_response(prompt: str) -> str:
    prompt = prompt.lower()
    if "first request" in prompt or "cold start" in prompt:
        return (
            "A cold start includes loading model weights and preparing GPU memory. "
            "Once the model server is ready, send a short request to measure inference separately."
        )
    if "litellm" in prompt:
        return (
            "Set `MODEL_BACKEND=litellm`, point `LLM_API_URL` at the Envoy edge, and set `LLM_API_KEY` "
            "to a LiteLLM team key. Envoy forwards the request to LiteLLM, which checks the key and routes it to the model."
        )
    if "model serving" in prompt:
        return (
            "Model serving makes a trained model available through an API. Here, Streamlit sends chat messages "
            "through Envoy to LiteLLM, LiteLLM routes them to the model, and the UI shows the reply and its round-trip time."
        )
    return "This is a scripted demo reply. Switch to LiteLLM mode to generate answers with the model."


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
    http = None
    try:
        with urlopen(request, timeout=120) as response:
            http = HTTPObservation.from_response(response)
            result = json.load(response)
    except HTTPError as error:
        http = HTTPObservation.from_response(error)
        if error.code in (401, 403):
            raise InferenceError(
                f"LiteLLM denied the request (HTTP {error.code}). Check the key and model access.", http,
            ) from error
        raise InferenceError(f"LiteLLM returned HTTP {error.code}. Check the gateway logs for details.", http) from error
    except (OSError, HTTPException) as error:
        if untrusted_tls(error):
            raise InferenceError("The gateway's TLS certificate is not trusted. Set SSL_CERT_FILE to its CA.", http) from error
        raise InferenceError("LiteLLM is unreachable or timed out. Check the gateway and retry.", http) from error
    except ValueError as error:
        raise InferenceError("LiteLLM did not return valid JSON.", http) from error

    try:
        text = result["choices"][0]["message"]["content"]
        output_tokens = (result.get("usage") or {}).get("completion_tokens")
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise InferenceError("LiteLLM returned an unexpected response.", http) from error
    if not isinstance(text, str) or not text.strip():
        raise InferenceError("LiteLLM returned an empty reply.", http)
    return Completion(text.strip(), round((perf_counter() - started) * 1000), output_tokens, http)
