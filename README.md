# Model Serving Demo

A Streamlit chat for the AI inference platform: browser → Streamlit → Envoy edge (HTTPS) → LiteLLM → model. A scripted backend lets you try the interface on any machine without a cluster. The UI keeps chat history for the current session, reports gateway readiness, and shows round-trip latency and output token counts when the server provides them.

## Run the scripted demo

From the project directory, use Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Or run the same demo with Docker Compose:

```bash
docker compose up --build
```

Open [localhost:8501](http://localhost:8501) and pick a starter prompt. The default `mock` backend provides scripted responses without a model or an API key.

## Connect through Envoy and LiteLLM

Set these in `.env` (copy `.env.example`) or the shell:

```bash
MODEL_BACKEND=litellm
MODEL_NAME=llama-3.1-8b-instruct    # the LiteLLM model_name, not the Hugging Face id
LLM_API_URL=https://<edge host>     # origin only, no path
LLM_API_KEY=<litellm team key>      # must allow MODEL_NAME
```

The edge routes `/v1/models` and `/v1/chat/completions` to LiteLLM, which checks the key on every request. The sidebar calls `GET /v1/models` and shows *Model access verified* only when the key can see `MODEL_NAME`. Send a chat prompt to confirm LiteLLM can also reach the model.

`LLM_API_KEY` is the LiteLLM virtual key for this app, not a model provider key. Provider and model credentials stay in LiteLLM. The app key stays in the Streamlit server environment and never reaches the browser. `.env` is gitignored, so keep the real key there or in the shell, never in `.env.example`.

Issue a team key from the LiteLLM admin API the way step 1 of `scripts/smoke-test.sh` in `ai-inference-platform` does. The admin API is only reachable inside the cluster.

Under Compose, the edge must be reachable from the `chat` container. A real DNS name works as is. A `kubectl port-forward` on the host's loopback does not, so run the app natively for the kind lab.

### TLS

The app verifies the edge certificate. A self-signed certificate (kind) or a Let's Encrypt staging certificate (dev rehearsals) fails verification, and the sidebar status says *TLS certificate not trusted*. Point Python at the certificate you trust with `SSL_CERT_FILE`. It replaces the system CA bundle for that process. Leave it unset when the edge has a production Let's Encrypt certificate.

### Against the kind lab

The kind edge is a ClusterIP service that only answers for `llm.kind.local`:

```bash
kubectl --context kind-aip-kind -n gateway port-forward svc/edge 8443:443
echo "127.0.0.1 llm.kind.local" | sudo tee -a /etc/hosts
openssl s_client -connect 127.0.0.1:8443 -servername llm.kind.local </dev/null 2>/dev/null | openssl x509 > edge-ca.pem

MODEL_BACKEND=litellm LLM_API_URL=https://llm.kind.local:8443 LLM_API_KEY=<team key> \
SSL_CERT_FILE=edge-ca.pem python -m streamlit run app.py --server.address 127.0.0.1
```

## Inspect a request

Expand **Request Details** above the chat to see the completion endpoint, app request ID, and any HTTP status or correlation IDs returned by the endpoint. The edge does not return `x-request-id`, so look for the `x-litellm-call-id` in the LiteLLM logs when LiteLLM sends one.

**Advanced sampling** adds frequency and presence penalties. The default value of zero leaves each optional parameter out of the request. Sampling settings apply to model replies, and the mock backend returns scripted replies.

## Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests answer from a local stand-in for the gateway, so they need no cluster or key. Run `python -m pytest` from the project directory so the app modules import.

## Configuration

| Variable | Default | What it controls |
|---|---|---|
| `MODEL_BACKEND` | `mock` | Scripted demo or `litellm` through the edge |
| `MODEL_NAME` | `llama-3.1-8b-instruct` | LiteLLM model name the key must allow |
| `LLM_API_URL` | Empty | Edge origin, required in LiteLLM mode |
| `LLM_API_KEY` | Empty | LiteLLM team key, required in LiteLLM mode |
| `UI_PORT` | `8501` | Local port published by Compose |

If the prompt and conversation exceed the model context, start a new conversation or reduce the reply limit. For native Python runs, set variables in the shell. Docker Compose reads the local `.env` automatically.

Architecture inspiration came from [llm-deployment-demo](https://github.com/vishakhasadhwani/llm-deployment-demo).
