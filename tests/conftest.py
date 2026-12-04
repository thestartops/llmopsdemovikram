import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import streamlit as st


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # tests set what they need, nothing leaks in from the shell, .env or an earlier cached status
    for name in ("MODEL_BACKEND", "MODEL_NAME", "LLM_API_URL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    st.cache_data.clear()


@pytest.fixture
def gateway():
    # a stand-in for the envoy edge: records each request, answers with what the test put in replies
    calls, replies = [], {}

    class Handler(BaseHTTPRequestHandler):
        def answer(self):
            length = int(self.headers.get("Content-Length") or 0)
            calls.append({
                "path": self.path,
                "headers": {name.lower(): value for name, value in self.headers.items()},
                "body": json.loads(self.rfile.read(length)) if length else None,
            })
            status, body, headers = replies.get(self.path, (404, {"error": "not found"}, {}))
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = answer

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", calls=calls, replies=replies)
    server.shutdown()
    server.server_close()
