# Model Serving Demo

Run a Streamlit chat against a self-hosted vLLM model or use the scripted backend to test the interface on a CPU-only machine. The UI keeps chat history for the current session, reports server readiness, and shows round-trip latency and output token counts when the server provides them.

## Run the CPU demo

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

Open [localhost:8501](http://localhost:8501) and pick a starter prompt. The default `mock` backend provides scripted responses without downloading model weights or using an API key.

## Serve a real model

Use a Linux host with an NVIDIA GPU, a working NVIDIA driver, NVIDIA Container Toolkit, and Docker Compose 2.30 or later. The command works on a local GPU machine or an already provisioned GPU VM. Set `MODEL_NAME` in `.env` to use a different compatible chat model.

```bash
cp -n .env.example .env
MODEL_BACKEND=vllm docker compose --profile gpu up --build
```

The first start downloads the Qwen2.5 1.5B Instruct weights into the `model_cache` Docker volume. Watch progress with `docker compose --profile gpu logs -f vllm`. Use **Refresh server status** in the UI after the model loads. On a remote host, forward the UI over SSH with `ssh -N -L 8501:127.0.0.1:8501 USER@HOST` and open the same localhost URL.

The browser connects to Streamlit on port 8501. Streamlit sends server-side requests to `GET /health` and `POST /v1/chat/completions` on vLLM over the Compose network. Docker publishes only the UI port, bound to loopback.

To stop the containers, use `docker compose --profile gpu down`. The model cache persists for the next start.

## Connect to LiteLLM

Set `MODEL_BACKEND=litellm`, `LLM_API_URL` to your LiteLLM or Envoy origin, and `MODEL_NAME` to the alias registered in LiteLLM. Supply a model-scoped LiteLLM virtual key as `LLM_API_KEY` in the Streamlit server environment. Under Compose, the origin must be reachable from the `chat` container. Use HTTPS for remote gateways.

The sidebar checks the alias with authenticated `GET /v1/models`. Send a chat prompt to verify that the gateway can also reach the model backend. The app sends the key from the Streamlit server with both requests.

## Follow a request

The **Request Flow** tab above the chat shows the latest request. It updates while the app waits and when the request completes or fails. **Request Details** shows the completion endpoint, app request ID, and any HTTP status or correlation IDs returned by the endpoint.

Set `CHAT_INGRESS=envoy` when the browser reaches Streamlit through Envoy. Set `LLM_API_HOP=envoy` when Streamlit sends completion requests through Envoy. For LiteLLM, set `LITELLM_UPSTREAM=simulator`, `vllm`, or `inference-pool` to describe its configured route. These values change the diagram. Configured hops show the deployment topology, and the HTTP badge shows the response observed by Streamlit.

**Advanced sampling** adds frequency and presence penalties. The default value of zero leaves each optional parameter out of the request. Sampling settings apply to model replies, and the mock backend returns scripted replies.

## Configuration

| Variable | Default | What it controls |
|---|---|---|
| `MODEL_BACKEND` | `mock` | Scripted demo, direct `vllm`, or `litellm` gateway |
| `MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` | Served model name for vLLM or public model alias for LiteLLM |
| `LLM_API_URL` | `http://127.0.0.1:8000` | Backend or gateway origin. Compose defaults to `http://vllm:8000`. |
| `LLM_API_KEY` | Empty | Server-side virtual key required in LiteLLM mode |
| `UI_PORT` | `8501` | Local port published by Compose |
| `GPU_MEMORY_UTILIZATION` | `0.85` | Fraction of GPU memory vLLM can reserve |
| `MAX_MODEL_LENGTH` | `4096` | Maximum model context, including the prompt and reply |

If the prompt and conversation exceed the model context, start a new conversation or reduce the reply limit. For native Python runs, set variables in the shell. Docker Compose reads the local `.env` automatically.

Architecture inspiration came from [llm-deployment-demo](https://github.com/vishakhasadhwani/llm-deployment-demo). See the [vLLM Docker documentation](https://docs.vllm.ai/en/stable/deployment/docker/) for runtime requirements.
